# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end GPU benchmark comparing Baseline vs Path 1 vs Path 2 vs Path 3 for Vultr S3.

Runs on 1 node (8xMI355X) or N nodes (16-24xMI355X) under Slurm/srun with Snowball-67B-shaped
MoE model + optimizer state (bfloat16 params + float32 Adam m/v) and real GPU matmul training
steps to measure:
  - Training stall time per checkpoint save (s)
  - Tier 1 (Local NVMe) / Tier 2 (Shared NFS) / Tier 3 (Vultr S3) commit times & MiB/s
  - Step-time overlap overhead while background drain runs (ms/step)
  - Warm Tier 1 (Local NVMe), Warm Tier 2 (Shared NFS), and Cold Tier 3 (Vultr S3) restore speeds
  - Bitwise comparison of every device shard on every rank after each restore
  - Peak Host RSS (GiB)

Usage:
  source ~/.config/vultr-s3.env
  srun -N 1 --ntasks-per-node=1 --gres=gpu:8 ... python bench_s3_tiers.py --mode all --num-layers 3
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import resource
import shutil
import socket
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils
from jax.experimental.array_serialization.serialization import GlobalAsyncCheckpointManager
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from levanter.checkpoint import load_checkpoint, save_checkpoint
from levanter.checkpoint_s3 import (
    RemoteCheckpointArchiver,
    delete_s3_checkpoint_with_stripes,
    ensure_s3_fsspec_configured,
    make_s3_client,
)
from levanter.tensorstore_serialization import (
    DIRECT_KVSTORE_DRIVER,
    KVSTORE_DRIVER,
    ReplicaRestoreMode,
    TensorStoreReadConfig,
    TensorStoreWriteConfig,
)


MATMULS_PER_STEP = 500
"""Makes a step long enough (~100 ms) for its latency to be measurable against the drain."""


def _peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _init_distributed(gpus_per_node: int = 8) -> None:
    ntasks = int(os.environ.get("SLURM_NTASKS", "1"))
    if ntasks > 1:
        proc_id = int(os.environ["SLURM_PROCID"])
        coord = os.environ.get("JAX_COORDINATOR_ADDRESS") or os.environ["COORD_ADDR"]
        jax.distributed.initialize(
            coordinator_address=coord,
            num_processes=ntasks,
            process_id=proc_id,
            local_device_ids=list(range(gpus_per_node)),
        )


def _build_snowball_moe_state(mesh: Mesh, num_layers: int, include_optimizer: bool = True):
    """Build Snowball-67B-shaped MoE state (256 experts, hidden=2560, inter=1280) on GPU mesh."""
    has_rep = "replica" in mesh.axis_names
    # FSDP-shard expert axis across intra-node `data` (8 GPUs); replicate across `replica` (nodes).
    exp_spec = PartitionSpec("data", None, None)
    rep_spec = PartitionSpec(None)
    exp_sharding = NamedSharding(mesh, exp_spec)
    rep_sharding = NamedSharding(mesh, rep_spec)

    state: dict = {}
    for layer in range(num_layers):
        for name, shape in (
            ("w_gate", (256, 2560, 1280)),
            ("w_up", (256, 2560, 1280)),
            ("w_down", (256, 1280, 2560)),
        ):
            base = jax.device_put(
                jax.random.normal(jax.random.key(layer * 31 + len(name)), shape, dtype=jnp.bfloat16),
                exp_sharding,
            )
            state[f"layer_{layer:02d}_{name}_param"] = base
            if include_optimizer:
                state[f"layer_{layer:02d}_{name}_m"] = jax.device_put(base.astype(jnp.float32) * 0.1, exp_sharding)
                state[f"layer_{layer:02d}_{name}_v"] = jax.device_put(
                    jnp.abs(base.astype(jnp.float32)) + 1e-4, exp_sharding
                )
        state[f"layer_{layer:02d}_norm"] = jax.device_put(
            jnp.ones((2560,), dtype=jnp.float32) * (1.0 + 0.01 * layer),
            rep_sharding,
        )
    jax.block_until_ready(state)
    total_bytes = sum(int(x.size) * int(x.dtype.itemsize) for x in state.values())
    return state, total_bytes, has_rep


@jax.jit
def _same_bits(x, y):
    bits = {2: jnp.uint16, 4: jnp.uint32}[x.dtype.itemsize]
    return jnp.array_equal(jax.lax.bitcast_convert_type(x, bits), jax.lax.bitcast_convert_type(y, bits))


def _bitwise_equal_on_all_ranks(actual: dict, expected: dict) -> bool:
    """Compare every bit of every device shard, on every rank."""
    assert actual.keys() == expected.keys()
    results = []
    for name, want in expected.items():
        got_by_device = {shard.device: shard for shard in actual[name].addressable_shards}
        for shard in want.addressable_shards:
            got = got_by_device[shard.device]
            assert got.index == shard.index and got.data.dtype == shard.data.dtype
            results.append(_same_bits(got.data, shard.data))
    local_ok = all(bool(r) for r in results)
    return bool(np.all(multihost_utils.process_allgather(np.array(local_ok))))


def _assert_comparison_detects_corruption(state: dict) -> None:
    name = next(iter(state))
    corrupted = {name: jnp.roll(state[name], 1, axis=-1)}  # Same bytes, different order.
    if _bitwise_equal_on_all_ranks(corrupted, {name: state[name]}):
        raise AssertionError("bitwise comparison failed to detect reordered data")


def _max_over_ranks(value: float) -> float:
    return float(np.max(multihost_utils.process_allgather(np.array(value, dtype=np.float32))))


def _evict_from_page_cache(root: str) -> None:
    """Flush and evict files so the next read reaches storage (an NFS server may still cache them)."""
    for directory, _, files in os.walk(root):
        for name in files:
            fd = os.open(os.path.join(directory, name), os.O_RDONLY)
            try:
                os.fsync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def _make_training_step(mesh: Mesh):
    sharding = NamedSharding(mesh, PartitionSpec("data", None))
    a = jax.device_put(jnp.ones((2048 * mesh.shape["data"], 2048), dtype=jnp.bfloat16), sharding)
    b = jax.device_put(
        jnp.full((2048, 2048), 1 / 2048, dtype=jnp.bfloat16), NamedSharding(mesh, PartitionSpec(None, None))
    )

    @jax.jit
    def step(x, w):
        return jax.lax.fori_loop(0, MATMULS_PER_STEP, lambda _, y: y @ w, x)

    # Warm up JIT
    out = step(a, b)
    out.block_until_ready()
    return step, a, b


def _barrier(name: str) -> None:
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices(name)


def _ensure_buckets_exist(buckets: tuple[str, ...]) -> None:
    if jax.process_index() != 0 or not buckets:
        return
    client = make_s3_client()
    for b in buckets:
        try:
            client.head_bucket(Bucket=b)
        except Exception:
            client.create_bucket(Bucket=b)


def _run_mode(
    mode: str,
    state: dict,
    total_bytes: int,
    step_fn,
    step_a,
    step_b,
    *,
    bucket: str,
    stripe_buckets: tuple[str, ...],
    prefix: str,
    nvme_root: str,
    nfs_root: str,
    host_budget_gib: float,
    num_overlap_steps: int,
    cleanup: bool,
    upload_concurrency: int | None,
) -> dict:
    rank = jax.process_index()
    nprocs = jax.process_count()
    ts_val = int(multihost_utils.broadcast_one_to_all(np.array(int(time.time()), dtype=np.int64)))
    run_id = f"{mode}-n{nprocs}-{ts_val}"
    ckpt_s3 = f"s3://{bucket}/{prefix}/{run_id}/step-10"
    nvme_cache = os.path.join(nvme_root, run_id)
    nfs_stage = os.path.join(nfs_root, run_id)
    host_budget = int(host_budget_gib * 1024**3)
    used_stripes: tuple[str, ...] = ()

    # Configure write & read configs per path
    if mode == "baseline":
        # Marin defaults (with numbered manifest so Vultr S3 doesn't hang, 512 MiB chunks, 4 GiB staging, conc=128 read)
        write_cfg = TensorStoreWriteConfig(
            kvstore_driver=KVSTORE_DRIVER,
            ocdbt_manifest_kind="numbered",
            max_chunk_bytes=512 * 1024**2,
            max_staged_host_bytes=4 * 1024**3,
        )
        read_cfg_cold = TensorStoreReadConfig(request_concurrency=128, replica_mode=ReplicaRestoreMode.ONE_REPLICA)
        read_cfg_warm_nvme = None
        read_cfg_warm_nfs = None
    elif mode == "path1_ocdbt":
        # Path 1A: Optimized Memory -> S3 (OCDBT numbered + wave commits + 16 MiB chunks/data files + S3 conc=16)
        write_cfg = TensorStoreWriteConfig(
            kvstore_driver=KVSTORE_DRIVER,
            ocdbt_manifest_kind="numbered",
            ocdbt_target_data_file_size=16 * 1024**2,
            max_chunk_bytes=16 * 1024**2,
            max_staged_host_bytes=host_budget,
            s3_request_concurrency=16,
            data_copy_concurrency=16,
        )
        read_cfg_cold = TensorStoreReadConfig(
            request_concurrency=32, s3_request_concurrency=16, replica_mode=ReplicaRestoreMode.ONE_REPLICA
        )
        read_cfg_warm_nvme = None
        read_cfg_warm_nfs = None
    elif mode == "path1_direct":
        # Path 1B: Optimized Memory -> S3 (lock-free direct zarr3 + 16 MiB chunks + S3 conc=16)
        write_cfg = TensorStoreWriteConfig(
            kvstore_driver=DIRECT_KVSTORE_DRIVER,
            max_chunk_bytes=16 * 1024**2,
            max_staged_host_bytes=host_budget,
            s3_request_concurrency=16,
            data_copy_concurrency=16,
        )
        read_cfg_cold = TensorStoreReadConfig(
            request_concurrency=32, s3_request_concurrency=16, replica_mode=ReplicaRestoreMode.ONE_REPLICA
        )
        read_cfg_warm_nvme = None
        read_cfg_warm_nfs = None
    elif mode == "path1_direct_striped":
        # Path 1C: Optimized Memory -> S3 with 4-bucket LPT striping (breaks 300 MB/s per-bucket cap!)
        used_stripes = stripe_buckets
        write_cfg = TensorStoreWriteConfig(
            kvstore_driver=DIRECT_KVSTORE_DRIVER,
            max_chunk_bytes=16 * 1024**2,
            max_staged_host_bytes=host_budget,
            s3_request_concurrency=32,
            data_copy_concurrency=32,
            s3_data_buckets=used_stripes,
        )
        read_cfg_cold = TensorStoreReadConfig(
            max_in_flight_bytes=64 * 1024**3,
            request_concurrency=64,
            s3_request_concurrency=32,
            replica_mode=ReplicaRestoreMode.ONE_REPLICA,
        )
        read_cfg_warm_nvme = None
        read_cfg_warm_nfs = None
    elif mode == "path2_nvme_s3":
        # Path 2A: Memory -> Local NVMe (/scratch) -> S3 (single bucket) + Local NVMe Tier 1 read cache
        write_cfg = TensorStoreWriteConfig(
            kvstore_driver=DIRECT_KVSTORE_DRIVER,
            max_chunk_bytes=16 * 1024**2,
            max_staged_host_bytes=host_budget,
            local_cache_path=nvme_cache,
            local_cache_keep=2,
            s3_upload_concurrency=16,
            s3_multipart_threshold_bytes=16 * 1024**2,
            s3_multipart_part_bytes=16 * 1024**2,
            data_copy_concurrency=32,
        )
        read_cfg_warm_nvme = TensorStoreReadConfig(
            request_concurrency=64, local_cache_path=nvme_cache, replica_mode=ReplicaRestoreMode.ONE_REPLICA
        )
        read_cfg_warm_nfs = None
        read_cfg_cold = TensorStoreReadConfig(
            request_concurrency=32, s3_request_concurrency=16, replica_mode=ReplicaRestoreMode.ONE_REPLICA
        )
    elif mode == "path2_nvme_s3_striped":
        # Path 2B: Memory -> Local NVMe (/scratch) -> 4-bucket Striped S3 + Local NVMe Tier 1 read cache
        used_stripes = stripe_buckets
        write_cfg = TensorStoreWriteConfig(
            kvstore_driver=DIRECT_KVSTORE_DRIVER,
            max_chunk_bytes=16 * 1024**2,
            max_staged_host_bytes=host_budget,
            local_cache_path=nvme_cache,
            local_cache_keep=2,
            s3_data_buckets=used_stripes,
            s3_upload_concurrency=32,
            s3_multipart_threshold_bytes=16 * 1024**2,
            s3_multipart_part_bytes=16 * 1024**2,
            data_copy_concurrency=32,
        )
        read_cfg_warm_nvme = TensorStoreReadConfig(
            request_concurrency=64, local_cache_path=nvme_cache, replica_mode=ReplicaRestoreMode.ONE_REPLICA
        )
        read_cfg_warm_nfs = None
        read_cfg_cold = TensorStoreReadConfig(
            max_in_flight_bytes=64 * 1024**3,
            request_concurrency=64,
            s3_request_concurrency=32,
            replica_mode=ReplicaRestoreMode.ONE_REPLICA,
        )
    elif mode == "path3_nvme_nfs_s3":
        # Path 3A: Memory -> Local NVMe -> Shared NFS (/shared) -> Decoupled S3 (single bucket) + 3-tier reads
        write_cfg = TensorStoreWriteConfig(
            kvstore_driver=DIRECT_KVSTORE_DRIVER,
            max_chunk_bytes=16 * 1024**2,
            max_staged_host_bytes=host_budget,
            local_cache_path=nvme_cache,
            local_cache_keep=2,
            nfs_staging_path=nfs_stage,
            nfs_copy_concurrency=32,
            nfs_staging_wait_for_s3=False,
            s3_upload_concurrency=16,
            s3_multipart_threshold_bytes=16 * 1024**2,
            s3_multipart_part_bytes=16 * 1024**2,
            data_copy_concurrency=32,
        )
        read_cfg_warm_nvme = TensorStoreReadConfig(
            request_concurrency=64,
            local_cache_path=nvme_cache,
            nfs_staging_path=nfs_stage,
            replica_mode=ReplicaRestoreMode.ONE_REPLICA,
        )
        read_cfg_warm_nfs = TensorStoreReadConfig(
            request_concurrency=64,
            nfs_staging_path=nfs_stage,
            replica_mode=ReplicaRestoreMode.ONE_REPLICA,
        )
        read_cfg_cold = TensorStoreReadConfig(
            request_concurrency=32, s3_request_concurrency=16, replica_mode=ReplicaRestoreMode.ONE_REPLICA
        )
    elif mode == "path3_nvme_nfs_s3_striped":
        # Path 3B: Memory -> Local NVMe -> Shared NFS (/shared) -> Decoupled 4-bucket Striped S3 + 3-tier reads
        used_stripes = stripe_buckets
        write_cfg = TensorStoreWriteConfig(
            kvstore_driver=DIRECT_KVSTORE_DRIVER,
            max_chunk_bytes=16 * 1024**2,
            max_staged_host_bytes=host_budget,
            local_cache_path=nvme_cache,
            local_cache_keep=2,
            nfs_staging_path=nfs_stage,
            nfs_copy_concurrency=32,
            nfs_staging_wait_for_s3=False,
            s3_data_buckets=used_stripes,
            s3_upload_concurrency=32,
            s3_multipart_threshold_bytes=16 * 1024**2,
            s3_multipart_part_bytes=16 * 1024**2,
            data_copy_concurrency=32,
        )
        read_cfg_warm_nvme = TensorStoreReadConfig(
            request_concurrency=64,
            local_cache_path=nvme_cache,
            nfs_staging_path=nfs_stage,
            replica_mode=ReplicaRestoreMode.ONE_REPLICA,
        )
        read_cfg_warm_nfs = TensorStoreReadConfig(
            request_concurrency=64,
            nfs_staging_path=nfs_stage,
            replica_mode=ReplicaRestoreMode.ONE_REPLICA,
        )
        read_cfg_cold = TensorStoreReadConfig(
            max_in_flight_bytes=64 * 1024**3,
            request_concurrency=64,
            s3_request_concurrency=32,
            replica_mode=ReplicaRestoreMode.ONE_REPLICA,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if upload_concurrency is not None:
        write_cfg = dataclasses.replace(write_cfg, s3_upload_concurrency=upload_concurrency)

    _ensure_buckets_exist(used_stripes)
    _barrier(f"{mode}-start")

    # 1. Measure baseline GPU training step time (no checkpoint I/O)
    base_times = []
    cur = step_a
    for _ in range(num_overlap_steps):
        ts0 = time.perf_counter()
        cur = step_fn(cur, step_b)
        cur.block_until_ready()
        base_times.append((time.perf_counter() - ts0) * 1000.0)
    step_baseline_ms = float(np.median(base_times))

    manager = GlobalAsyncCheckpointManager(timeout_secs=1800)
    archiver = RemoteCheckpointArchiver() if write_cfg.nfs_staging_path is not None else None

    # 2. Save checkpoint & measure stall, overlap step latency, Tier 2 (NFS) commit, and Tier 3 (S3) commit
    _barrier(f"{mode}-save")
    t_save0 = time.perf_counter()
    save_checkpoint(
        state,
        step=10,
        checkpoint_path=ckpt_s3,
        manager=manager,
        write_config=write_cfg,
        s3_archiver=archiver,
    )
    stall_s = time.perf_counter() - t_save0
    overlap_started = time.perf_counter()

    # Run training steps concurrently with the background drain!
    overlap_times = []
    for _ in range(num_overlap_steps):
        ts0 = time.perf_counter()
        cur = step_fn(cur, step_b)
        cur.block_until_ready()
        overlap_times.append((time.perf_counter() - ts0) * 1000.0)
    overlap_window_s = time.perf_counter() - overlap_started
    step_overlap_ms = float(np.median(overlap_times))

    manager.wait_until_finished()
    tier2_or_s3_s = time.perf_counter() - t_save0

    if archiver is not None:
        tier2_nfs_s = tier2_or_s3_s
        archiver.wait_until_finished()
        _barrier(f"{mode}-s3-done")
        tier3_s3_s = time.perf_counter() - t_save0
    else:
        tier2_nfs_s = None
        tier3_s3_s = tier2_or_s3_s

    stall_s = _max_over_ranks(stall_s)
    step_overhead_pct = _max_over_ranks((np.mean(overlap_times) / np.mean(base_times) - 1) * 100)

    total_mib = total_bytes / (1024**2)
    res: dict = {
        "mode": mode,
        "nodes": nprocs,
        "total_gib": round(total_bytes / (1024**3), 3),
        "host_budget_gib": host_budget_gib,
        "buckets": len(used_stripes) if used_stripes else 1,
        "stall_s": round(stall_s, 3),
        "tier2_nfs_commit_s": round(tier2_nfs_s, 3) if tier2_nfs_s is not None else None,
        "tier2_nfs_mib_s": round(total_mib / tier2_nfs_s, 1) if tier2_nfs_s else None,
        "tier3_s3_commit_s": round(tier3_s3_s, 3),
        "tier3_s3_mib_s": round(total_mib / tier3_s3_s, 1),
        "step_baseline_ms": round(step_baseline_ms, 2),
        "step_overlap_ms": round(step_overlap_ms, 2),
        "step_overhead_pct": round(step_overhead_pct, 2),
        "overlap_window_s": round(overlap_window_s, 2),
        "s3_upload_concurrency": write_cfg.s3_upload_concurrency if write_cfg.local_cache_path else None,
        "peak_rss_gib": round(_peak_rss_gib(), 2),
    }

    exemplar = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), state)

    # 3. Warm Tier 1 (Local NVMe) Restore
    if read_cfg_warm_nvme is not None:
        _evict_from_page_cache(nvme_cache)
        _barrier(f"{mode}-read-t1")
        t0 = time.perf_counter()
        loaded = load_checkpoint(exemplar, ckpt_s3, read_config=read_cfg_warm_nvme)
        jax.block_until_ready(loaded)
        _barrier(f"{mode}-read-t1-done")
        dt = time.perf_counter() - t0
        ok = _bitwise_equal_on_all_ranks(loaded, state)
        res["read_tier1_nvme_s"] = round(dt, 3)
        res["read_tier1_nvme_mib_s"] = round(total_mib / dt, 1)
        res["read_tier1_ok"] = ok
        del loaded
        gc.collect()

    # 4. Warm Tier 2 (Shared NFS) Restore
    if read_cfg_warm_nfs is not None:
        _evict_from_page_cache(nfs_stage)
        _barrier(f"{mode}-read-t2")
        t0 = time.perf_counter()
        loaded = load_checkpoint(exemplar, ckpt_s3, read_config=read_cfg_warm_nfs)
        jax.block_until_ready(loaded)
        _barrier(f"{mode}-read-t2-done")
        dt = time.perf_counter() - t0
        ok = _bitwise_equal_on_all_ranks(loaded, state)
        res["read_tier2_nfs_s"] = round(dt, 3)
        res["read_tier2_nfs_mib_s"] = round(total_mib / dt, 1)
        res["read_tier2_ok"] = ok
        del loaded
        gc.collect()

    # 5. Cold Tier 3 (Vultr S3) Restore. Upload-concurrency sweeps only measure the write.
    if upload_concurrency is None:
        _barrier(f"{mode}-read-t3")
        t0 = time.perf_counter()
        loaded = load_checkpoint(exemplar, ckpt_s3, read_config=read_cfg_cold)
        jax.block_until_ready(loaded)
        _barrier(f"{mode}-read-t3-done")
        dt = time.perf_counter() - t0
        ok = _bitwise_equal_on_all_ranks(loaded, state)
        res["read_tier3_s3_s"] = round(dt, 3)
        res["read_tier3_s3_mib_s"] = round(total_mib / dt, 1)
        res["read_tier3_ok"] = ok
        del loaded
        gc.collect()

    if cleanup:
        _barrier(f"{mode}-cleanup")
        if os.path.isdir(nvme_cache):
            shutil.rmtree(nvme_cache, ignore_errors=True)
        if rank == 0:
            if os.path.isdir(nfs_stage):
                shutil.rmtree(nfs_stage, ignore_errors=True)
            delete_s3_checkpoint_with_stripes(ckpt_s3, used_stripes)
        _barrier(f"{mode}-cleaned")

    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modes",
        help="Comma-separated modes; append @N to a Path 2/3 mode to sweep total S3 upload workers per node",
        default="path1_ocdbt,path1_direct,path1_direct_striped,path2_nvme_s3,path2_nvme_s3_striped,path3_nvme_nfs_s3,path3_nvme_nfs_s3_striped",
    )
    parser.add_argument("--num-layers", type=int, default=3, help="3 layers ~= 14.3 GiB Snowball-67B MoE state")
    parser.add_argument("--host-budget-gib", type=float, default=32.0)
    parser.add_argument("--overlap-steps", type=int, default=150)
    parser.add_argument("--bucket", default="pratik-experiment")
    parser.add_argument(
        "--stripe-buckets",
        default="pratik-exp-b0,pratik-exp-b1,pratik-exp-b2,pratik-exp-b3",
    )
    parser.add_argument("--prefix", default="bench-s3-tiers")
    parser.add_argument("--nvme-root", default="/scratch/pratmish/bench-s3-nvme")
    parser.add_argument("--nfs-root", default="/shared/pratmish/bench-s3-nfs")
    parser.add_argument("--out-jsonl", default="")
    parser.add_argument("--no-cleanup", action="store_true")
    args = parser.parse_args()

    _init_distributed()
    ensure_s3_fsspec_configured(f"s3://{args.bucket}/")

    rank = jax.process_index()
    nprocs = jax.process_count()
    local_devs = jax.local_device_count()
    all_devs = np.array(jax.devices())
    if nprocs > 1:
        mesh = Mesh(all_devs.reshape(nprocs, local_devs), ("replica", "data"))
    else:
        mesh = Mesh(all_devs.reshape(local_devs), ("data",))

    if rank == 0:
        print(
            f"[bench_s3_tiers] nodes={nprocs} local_gpus={local_devs} mesh={mesh.shape} "
            f"layers={args.num_layers} host={socket.gethostname()}",
            flush=True,
        )

    state, total_bytes, _ = _build_snowball_moe_state(mesh, args.num_layers, include_optimizer=True)
    step_fn, step_a, step_b = _make_training_step(mesh)

    if rank == 0:
        print(f"[bench_s3_tiers] built state: {len(state)} leaves, {total_bytes / 1024**3:.2f} GiB", flush=True)

    stripe_buckets = tuple(b.strip() for b in args.stripe_buckets.split(",") if b.strip())
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    _assert_comparison_detects_corruption(state)

    for mode_spec in modes:
        mode, _, concurrency = mode_spec.partition("@")
        res = _run_mode(
            mode,
            state,
            total_bytes,
            step_fn,
            step_a,
            step_b,
            bucket=args.bucket,
            stripe_buckets=stripe_buckets,
            prefix=args.prefix,
            nvme_root=args.nvme_root,
            nfs_root=args.nfs_root,
            host_budget_gib=args.host_budget_gib,
            num_overlap_steps=args.overlap_steps,
            cleanup=not args.no_cleanup,
            upload_concurrency=int(concurrency) if concurrency else None,
        )
        if rank == 0:
            line = json.dumps(res)
            print(f"RESULT {line}", flush=True)
            if args.out_jsonl:
                os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
                with open(args.out_jsonl, "a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    main()
