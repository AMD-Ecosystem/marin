# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from levanter.checkpoint import load_checkpoint, load_checkpoint_or_initialize, save_checkpoint
from levanter.checkpoint_manifest import read_manifest
from levanter.checkpoint_s3 import (
    RemoteCheckpointArchiver,
    assign_s3_buckets,
    collect_checkpoint_files,
    copy_files_to_nfs,
    local_cache_dir_for,
    nfs_staging_dir_for,
    prune_local_cache,
    write_local_shard_metadata,
)
from levanter.testing.helpers import use_test_mesh
from levanter.tensorstore_serialization import (
    DIRECT_KVSTORE_DRIVER,
    TensorStoreReadConfig,
    TensorStoreWriteConfig,
    _ocdbt_kvstore_spec,
    tree_deserialize_leaves_tensorstore,
    tree_serialize_leaves_tensorstore,
)


def test_assign_s3_buckets_balances_bytes_deterministically():
    # Snowball-like mix: 4 large MoE expert tensors + 8 tiny norm/bias tensors across 4 buckets.
    sizes = [(f"layer/{i}/experts", 1000) for i in range(4)] + [(f"layer/{i}/norm", 10) for i in range(8)]
    buckets = ("b0", "b1", "b2", "b3")
    mapping = assign_s3_buckets(sizes, buckets)
    assert mapping == assign_s3_buckets(list(reversed(sizes)), buckets)

    loads = {b: 0 for b in buckets}
    for path, nbytes in sizes:
        loads[mapping[path]] += nbytes
    assert loads == {"b0": 1020, "b1": 1020, "b2": 1020, "b3": 1020}


def test_ocdbt_kvstore_spec_defaults_to_numbered_on_s3_and_respects_overrides():
    s3_spec = _ocdbt_kvstore_spec("s3://my-bucket/ckpt/step-1")
    assert s3_spec["config"]["manifest_kind"] == "numbered"

    local_spec = _ocdbt_kvstore_spec("/tmp/ckpt/step-1")
    assert "config" not in local_spec

    tuned = TensorStoreWriteConfig(
        ocdbt_manifest_kind="single",
        ocdbt_target_data_file_size=16 * 1024**2,
    )
    override_spec = _ocdbt_kvstore_spec("s3://my-bucket/ckpt/step-1", config=tuned)
    assert override_spec["config"]["manifest_kind"] == "single"
    assert override_spec["target_data_file_size"] == 16 * 1024**2


def test_direct_zarr3_save_and_restore_round_trip(tmp_path):
    ckpt = str(tmp_path / "step-10")
    tree = {
        "weights": jnp.arange(64, dtype=jnp.bfloat16).reshape(8, 8),
        "opt": jnp.linspace(-1.0, 1.0, 32, dtype=jnp.float32).reshape(4, 8),
        "step": jnp.array(10, dtype=jnp.int32),
    }
    write_cfg = TensorStoreWriteConfig(
        kvstore_driver=DIRECT_KVSTORE_DRIVER,
        max_chunk_bytes=64,
    )
    save_checkpoint(tree, step=10, checkpoint_path=ckpt, write_config=write_cfg)

    manifest = read_manifest(ckpt)
    assert manifest is not None
    assert manifest.kvstore_driver == DIRECT_KVSTORE_DRIVER
    assert (tmp_path / "step-10" / "weights" / "zarr.json").is_file()

    exemplar = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), tree)
    restored = load_checkpoint(exemplar, ckpt)
    for key in tree:
        np.testing.assert_array_equal(
            np.asarray(restored[key]).reshape(-1).view(np.uint8),
            np.asarray(tree[key]).reshape(-1).view(np.uint8),
        )


def test_prune_local_cache_retains_newest_completed_entries(tmp_path):
    cache_root = str(tmp_path / "nvme-cache")
    os.makedirs(cache_root)
    dirs = []
    for step in (1, 2, 3, 4):
        d = local_cache_dir_for(cache_root, f"s3://bucket/run/step-{step}")
        os.makedirs(d)
        write_local_shard_metadata(
            d,
            checkpoint_path=f"s3://bucket/run/step-{step}",
            process_index=0,
            process_count=1,
            kvstore_driver=DIRECT_KVSTORE_DRIVER,
        )
        # Stagger timestamps deterministically.
        meta_path = os.path.join(d, ".local_shard_meta.json")
        with open(meta_path) as f:
            data = json.loads(f.read())
        data["timestamp"] = float(step * 100)
        with open(meta_path, "w") as f:
            json.dump(data, f)
        dirs.append(d)

    prune_local_cache(cache_root, keep=2, preserve_dir=dirs[-1])
    assert not os.path.exists(dirs[0])
    assert not os.path.exists(dirs[1])
    assert os.path.exists(dirs[2])
    assert os.path.exists(dirs[3])


def test_path2_and_path3_tiered_save_and_three_tier_restore_with_mock_s3(tmp_path, monkeypatch):
    """End-to-end test of Path 3 (NVMe -> NFS -> S3) + Tier 1 / Tier 2 / Tier 3 restore fallback."""
    uploaded_objects: dict[tuple[str, str], bytes] = {}
    s3_mirror_root = tmp_path / "s3_mirror"

    def fake_upload_files_to_s3(
        files,
        target_s3_dir,
        *,
        array_bucket_map=None,
        concurrency=16,
        multipart_threshold=16 * 1024**2,
        part_bytes=16 * 1024**2,
        evict_page_cache=True,
    ):
        total = 0
        for rel_path, abs_path in files:
            with open(abs_path, "rb") as f:
                data = f.read()
            bucket = (array_bucket_map or {}).get(rel_path.split("/c/")[0].removesuffix("/zarr.json"), "test-bucket")
            uploaded_objects[(bucket, rel_path)] = data
            dst = s3_mirror_root / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            total += len(data)
        return total, 0.01

    monkeypatch.setattr("levanter.tensorstore_serialization.upload_files_to_s3", fake_upload_files_to_s3)
    monkeypatch.setattr("levanter.checkpoint_s3.upload_files_to_s3", fake_upload_files_to_s3)
    monkeypatch.setattr("levanter.checkpoint_s3.make_s3_client", lambda **kw: None)

    nvme_root = str(tmp_path / "nvme")
    nfs_root = str(tmp_path / "nfs")
    s3_ckpt = "s3://test-bucket/run1/step-5"

    # Build a small sharded tree with bfloat16 + float32 arrays and overflow past host budget
    # so both HostMemoryTier and _DirectZarrTier execute!
    devices = jax.devices()
    mesh = Mesh(np.array(devices), ("data",))
    sharding = NamedSharding(mesh, PartitionSpec("data", None))
    n = max(8, len(devices) * 4)
    tree = {
        "moe_w": jax.device_put(jnp.arange(n * 32, dtype=jnp.bfloat16).reshape(n, 32), sharding),
        "opt_m": jax.device_put(jnp.linspace(0.0, 1.0, n * 32, dtype=jnp.float32).reshape(n, 32), sharding),
        "bias": jnp.arange(16, dtype=jnp.float32),
    }

    s3_metadata_committed = []
    archiver = RemoteCheckpointArchiver()
    write_cfg = TensorStoreWriteConfig(
        kvstore_driver=DIRECT_KVSTORE_DRIVER,
        max_chunk_bytes=256,
        # Force overflow into _DirectZarrTier as well as HostMemoryTier!
        max_staged_host_bytes=512,
        local_cache_path=nvme_root,
        local_cache_keep=2,
        nfs_staging_path=nfs_root,
        nfs_staging_wait_for_s3=False,
        s3_data_buckets=("b0", "b1"),
    )

    tree_serialize_leaves_tensorstore(
        s3_ckpt,
        tree,
        write_config=write_cfg,
        s3_archiver=archiver,
        on_s3_archived=lambda: s3_metadata_committed.append(True),
        commit_callback=lambda: (
            (tmp_path / "nfs" / os.path.basename(nfs_staging_dir_for(nfs_root, s3_ckpt)) / "metadata.json").write_text(
                '{"step": 5, "timestamp": "2026-01-01T00:00:00", "is_temporary": false}'
            )
        ),
    )
    archiver.wait_until_finished()

    # Verify all 3 tiers received the complete checkpoint!
    local_dir = local_cache_dir_for(nvme_root, s3_ckpt)
    nfs_dir = nfs_staging_dir_for(nfs_root, s3_ckpt)
    assert os.path.isfile(os.path.join(local_dir, ".local_shard_meta.json"))
    assert os.path.isfile(os.path.join(nfs_dir, "metadata.json"))
    assert s3_metadata_committed == [True]
    # Verify multi-bucket striping spread arrays across both buckets b0 and b1.
    seen_buckets = {b for b, rel in uploaded_objects if "/c/" in rel}
    assert seen_buckets == {"b0", "b1"}

    exemplar = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), tree)

    # Restore from Tier 1 (Local NVMe cache) — bitwise exact!
    t1_cfg = TensorStoreReadConfig(local_cache_path=nvme_root, nfs_staging_path=nfs_root)
    restored_t1 = tree_deserialize_leaves_tensorstore(s3_ckpt, exemplar, read_config=t1_cfg)
    for k in tree:
        np.testing.assert_array_equal(np.asarray(restored_t1[k]).view(np.uint8), np.asarray(tree[k]).view(np.uint8))

    # Evict Tier 1 -> Restore from Tier 2 (Shared NFS) — bitwise exact!
    shutil.rmtree(local_dir)
    restored_t2 = tree_deserialize_leaves_tensorstore(s3_ckpt, exemplar, read_config=t1_cfg)
    for k in tree:
        np.testing.assert_array_equal(np.asarray(restored_t2[k]).view(np.uint8), np.asarray(tree[k]).view(np.uint8))

    # Verify S3 mirror itself restores bitwise-identically as a standard direct zarr3 checkpoint!
    restored_s3 = tree_deserialize_leaves_tensorstore(str(s3_mirror_root), exemplar)
    for k in tree:
        np.testing.assert_array_equal(np.asarray(restored_s3[k]).view(np.uint8), np.asarray(tree[k]).view(np.uint8))


def test_copy_files_to_nfs_and_collect_checkpoint_files(tmp_path):
    src = tmp_path / "src"
    (src / "arr" / "c" / "0").mkdir(parents=True)
    (src / "arr" / "zarr.json").write_text("{}")
    (src / "arr" / "c" / "0" / "0").write_bytes(b"abcd1234")
    (src / "manifest.json").write_text("{}")
    (src / "metadata.json").write_text("{}")

    rank0_files = collect_checkpoint_files(str(src), include_metadata_files=True)
    rank1_files = collect_checkpoint_files(str(src), include_metadata_files=False)
    assert [r for r, _ in rank0_files] == ["arr/c/0/0", "arr/zarr.json", "manifest.json"]
    assert [r for r, _ in rank1_files] == ["arr/c/0/0"]

    dst = tmp_path / "nfs"
    nbytes, _ = copy_files_to_nfs(rank0_files, str(dst), concurrency=4)
    assert nbytes == len(b"abcd1234") + 4
    assert (dst / "arr" / "c" / "0" / "0").read_bytes() == b"abcd1234"
    assert not (dst / "metadata.json").exists()


def test_resume_restores_from_nfs_tier_when_store_payload_is_unavailable(tmp_path):
    """Resume through discovery must honor the read tiers; it used to always read the checkpoint store."""
    run_dir = tmp_path / "run"
    ckpt = run_dir / "step-5"
    nfs_root = str(tmp_path / "nfs")
    expected = jnp.arange(32, dtype=jnp.float32)
    save_checkpoint({"weights": expected}, step=5, checkpoint_path=str(ckpt))
    shutil.copytree(ckpt, nfs_staging_dir_for(nfs_root, str(ckpt)))
    for entry in ckpt.iterdir():
        if entry.name != "metadata.json":
            shutil.rmtree(entry) if entry.is_dir() else entry.unlink()

    with use_test_mesh():
        restored = load_checkpoint_or_initialize(
            lambda: {"weights": jnp.zeros(32, dtype=jnp.float32)},
            [str(run_dir)],
            read_config=TensorStoreReadConfig(nfs_staging_path=nfs_root),
        )()

    np.testing.assert_array_equal(restored["weights"], expected)


def test_nvme_to_nfs_without_s3_saves_caches_and_restores_across_tiers(tmp_path):
    """NVMe -> NFS multi-tier save/restore works with a filesystem destination and no S3."""
    run_dir = tmp_path / "nfs_run"
    ckpt = run_dir / "step-7"
    nvme_root = str(tmp_path / "nvme_cache")
    expected = {
        "weights": jnp.arange(64, dtype=jnp.bfloat16).reshape(8, 8),
        "opt_m": jnp.linspace(-1.0, 1.0, 32, dtype=jnp.float32).reshape(4, 8),
    }

    write_cfg = TensorStoreWriteConfig(
        max_chunk_bytes=64,
        max_staged_host_bytes=64,  # Force overflow to NVMe _DirectZarrTier.
        local_cache_path=nvme_root,
        local_cache_keep=2,
        nfs_copy_concurrency=4,
    )
    save_checkpoint(expected, step=7, checkpoint_path=str(ckpt), write_config=write_cfg)

    assert (ckpt / "metadata.json").is_file()
    assert (ckpt / "manifest.json").is_file()
    local_dir = local_cache_dir_for(nvme_root, str(ckpt))
    assert os.path.isfile(os.path.join(local_dir, ".local_shard_meta.json"))

    # Tier 1: restore from local NVMe cache via trainer resume discovery.
    read_cfg = TensorStoreReadConfig(local_cache_path=nvme_root)
    with use_test_mesh():
        from_nvme = load_checkpoint_or_initialize(
            lambda: {k: jnp.zeros_like(v) for k, v in expected.items()},
            [str(run_dir)],
            read_config=read_cfg,
        )()
    for k, v in expected.items():
        np.testing.assert_array_equal(np.asarray(from_nvme[k]).view(np.uint8), np.asarray(v).view(np.uint8))

    # Tier 2: remove NVMe cache (simulating node replacement) and verify fallback to NFS.
    shutil.rmtree(nvme_root)
    with use_test_mesh():
        from_nfs = load_checkpoint_or_initialize(
            lambda: {k: jnp.zeros_like(v) for k, v in expected.items()},
            [str(run_dir)],
            read_config=read_cfg,
        )()
    for k, v in expected.items():
        np.testing.assert_array_equal(np.asarray(from_nfs[k]).view(np.uint8), np.asarray(v).view(np.uint8))
