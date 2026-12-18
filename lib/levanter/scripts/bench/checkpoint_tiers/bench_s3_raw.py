# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive S3 object-storage benchmark for Vultr S3 / S3-compatible endpoints.

Measures throughput (MiB/s), IOPS (ops/s), and latency across:
  1. Object sizes (64 KiB to 512 MiB) for PUT and GET.
  2. Thread / request concurrency (1 to 128).
  3. Process scaling (1, 2, 4, 8 local processes) and multi-node scaling (via SLURM_PROCID / SLURM_NTASKS).
  4. Multipart upload and parallel byte-range (multipart) download across part sizes and concurrency.
  5. Client implementations: botocore (sync threads), TensorStore native C++ s3 kvstore,
     TensorStore zarr3-on-s3, and TensorStore zarr3-on-ocdbt(numbered)-on-s3.

Credentials are read strictly from environment variables:
  AWS_ENDPOINT_URL, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import socket
import time
import urllib.parse
from dataclasses import asdict, dataclass

import botocore.config
import botocore.session
import numpy as np
import tensorstore as ts

MIB = 1024**2
GIB = 1024**3


@dataclass
class BenchResult:
    suite: str
    client: str
    op: str
    object_bytes: int
    total_bytes: int
    num_objects: int
    threads: int
    processes: int
    nodes: int
    part_bytes: int
    elapsed_s: float
    mib_per_s: float
    mb_per_s: float
    ops_per_s: float
    p50_ms: float | None = None
    p95_ms: float | None = None
    extra: dict | None = None


def _parse_s3_url(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "s3":
        raise ValueError(f"Expected s3:// URL, got {url}")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def _make_botocore_client(max_pool: int = 128):
    endpoint = os.environ["AWS_ENDPOINT_URL"]
    region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
    session = botocore.session.get_session()
    cfg = botocore.config.Config(
        max_pool_connections=max_pool,
        connect_timeout=30,
        read_timeout=180,
        retries={"max_attempts": 5, "mode": "standard"},
    )
    return session.create_client("s3", endpoint_url=endpoint, region_name=region, config=cfg)


def _ts_s3_base_spec(bucket: str, prefix: str, *, path_style: bool = False) -> dict:
    endpoint = os.environ["AWS_ENDPOINT_URL"]
    region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
    spec: dict = {
        "driver": "s3",
        "path": prefix.rstrip("/") + "/" if prefix else "",
        "aws_region": region,
        "aws_credentials": {"type": "environment"},
    }
    if path_style:
        spec["bucket"] = bucket
        spec["endpoint"] = endpoint
    else:
        scheme, _, host = endpoint.partition("://")
        spec["endpoint"] = f"{scheme}://{bucket}.{host}"
    return spec


def _delete_keys_botocore(client, bucket: str, keys: list[str]) -> None:
    for i in range(0, len(keys), 1000):
        batch = [{"Key": k} for k in keys[i : i + 1000]]
        if batch:
            client.delete_objects(Bucket=bucket, Delete={"Objects": batch, "Quiet": True})


def _delete_prefix_botocore(client, bucket: str, prefix: str) -> None:
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys = [obj["Key"] for obj in page.get("Contents", [])]
        if keys:
            _delete_keys_botocore(client, bucket, keys)


def _make_payload(nbytes: int) -> bytes:
    # Pseudo-random incompressible payload so neither network nor storage cheats with compression.
    rng = np.random.default_rng(12345)
    if nbytes <= 16 * MIB:
        return rng.bytes(nbytes)
    block = rng.bytes(4 * MIB)
    reps = (nbytes + len(block) - 1) // len(block)
    return (block * reps)[:nbytes]


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(values, p))


def _record(
    suite: str,
    client: str,
    op: str,
    object_bytes: int,
    num_objects: int,
    threads: int,
    processes: int,
    nodes: int,
    part_bytes: int,
    elapsed_s: float,
    latencies_ms: list[float] | None = None,
    extra: dict | None = None,
) -> BenchResult:
    total_bytes = object_bytes * num_objects
    mib_s = (total_bytes / MIB) / max(elapsed_s, 1e-9)
    mb_s = (total_bytes / 1e6) / max(elapsed_s, 1e-9)
    ops_s = num_objects / max(elapsed_s, 1e-9)
    return BenchResult(
        suite=suite,
        client=client,
        op=op,
        object_bytes=object_bytes,
        total_bytes=total_bytes,
        num_objects=num_objects,
        threads=threads,
        processes=processes,
        nodes=nodes,
        part_bytes=part_bytes,
        elapsed_s=round(elapsed_s, 4),
        mib_per_s=round(mib_s, 2),
        mb_per_s=round(mb_s, 2),
        ops_per_s=round(ops_s, 2),
        p50_ms=round(_percentile(latencies_ms, 50), 2) if latencies_ms else None,
        p95_ms=round(_percentile(latencies_ms, 95), 2) if latencies_ms else None,
        extra=extra,
    )


def bench_tensorstore_kvstore(
    bucket: str,
    prefix: str,
    object_bytes: int,
    num_objects: int,
    concurrency: int,
    *,
    path_style: bool = False,
    suite: str = "ts_kvstore",
    processes: int = 1,
    nodes: int = 1,
) -> list[BenchResult]:
    payload = _make_payload(object_bytes)
    ctx = ts.Context(
        {
            "s3_request_concurrency": {"limit": concurrency},
            "data_copy_concurrency": {"limit": min(concurrency, 64)},
        }
    )
    kv = ts.KvStore.open(_ts_s3_base_spec(bucket, prefix, path_style=path_style), context=ctx).result()
    keys = [f"obj_{i:06d}" for i in range(num_objects)]

    # PUT
    t0 = time.perf_counter()
    futs = [kv.write(k, payload) for k in keys]
    for f in futs:
        f.result()
    put_elapsed = time.perf_counter() - t0

    # GET
    t0 = time.perf_counter()
    rfuts = [kv.read(k) for k in keys]
    total_read = 0
    for f in rfuts:
        res = f.result()
        total_read += len(res.value)
    get_elapsed = time.perf_counter() - t0
    assert total_read == object_bytes * num_objects

    # Cleanup
    kv.delete_range(ts.KvStore.KeyRange()).result()

    client_name = "ts_s3_path" if path_style else "ts_s3_vh"
    return [
        _record(suite, client_name, "put", object_bytes, num_objects, concurrency, processes, nodes, 0, put_elapsed),
        _record(suite, client_name, "get", object_bytes, num_objects, concurrency, processes, nodes, 0, get_elapsed),
    ]


def bench_botocore_single(
    bucket: str,
    prefix: str,
    object_bytes: int,
    num_objects: int,
    threads: int,
    *,
    suite: str = "botocore",
    processes: int = 1,
    nodes: int = 1,
) -> list[BenchResult]:
    client = _make_botocore_client(max_pool=max(threads * 2, 64))
    payload = _make_payload(object_bytes)
    keys = [f"{prefix}/obj_{i:06d}" for i in range(num_objects)]

    def put_one(k: str) -> float:
        s = time.perf_counter()
        client.put_object(Bucket=bucket, Key=k, Body=payload)
        return (time.perf_counter() - s) * 1000.0

    def get_one(k: str) -> tuple[int, float]:
        s = time.perf_counter()
        body = client.get_object(Bucket=bucket, Key=k)["Body"].read()
        return len(body), (time.perf_counter() - s) * 1000.0

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        put_lats = list(ex.map(put_one, keys))
    put_elapsed = time.perf_counter() - t0

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        gets = list(ex.map(get_one, keys))
    get_elapsed = time.perf_counter() - t0
    assert sum(n for n, _ in gets) == object_bytes * num_objects
    get_lats = [lat for _, lat in gets]

    _delete_keys_botocore(client, bucket, keys)
    return [
        _record(suite, "botocore", "put", object_bytes, num_objects, threads, processes, nodes, 0, put_elapsed, put_lats),
        _record(suite, "botocore", "get", object_bytes, num_objects, threads, processes, nodes, 0, get_elapsed, get_lats),
    ]


def bench_botocore_multipart(
    bucket: str,
    prefix: str,
    object_bytes: int,
    num_objects: int,
    part_bytes: int,
    threads: int,
    *,
    suite: str = "multipart",
) -> list[BenchResult]:
    client = _make_botocore_client(max_pool=max(threads * 2, 128))
    buf = memoryview(_make_payload(object_bytes))
    keys = [f"{prefix}/mp_{i:06d}" for i in range(num_objects)]
    num_parts = (object_bytes + part_bytes - 1) // part_bytes

    def upload_object(key: str) -> None:
        mpu = client.create_multipart_upload(Bucket=bucket, Key=key)
        upload_id = mpu["UploadId"]
        try:
            def upload_part(part_idx: int) -> dict:
                start = part_idx * part_bytes
                end = min(start + part_bytes, object_bytes)
                resp = client.upload_part(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=part_idx + 1,
                    Body=bytes(buf[start:end]),
                )
                return {"PartNumber": part_idx + 1, "ETag": resp["ETag"]}

            with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
                parts = list(ex.map(upload_part, range(num_parts)))
            parts.sort(key=lambda p: p["PartNumber"])
            client.complete_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
            )
        except BaseException:
            client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
            raise

    def download_object(key: str) -> int:
        def fetch_range(part_idx: int) -> int:
            start = part_idx * part_bytes
            end = min(start + part_bytes, object_bytes) - 1
            resp = client.get_object(Bucket=bucket, Key=key, Range=f"bytes={start}-{end}")
            return len(resp["Body"].read())

        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
            sizes = list(ex.map(fetch_range, range(num_parts)))
        return sum(sizes)

    t0 = time.perf_counter()
    for k in keys:
        upload_object(k)
    put_elapsed = time.perf_counter() - t0

    t0 = time.perf_counter()
    total_read = 0
    for k in keys:
        total_read += download_object(k)
    get_elapsed = time.perf_counter() - t0
    assert total_read == object_bytes * num_objects

    _delete_keys_botocore(client, bucket, keys)
    return [
        _record(suite, "botocore_mp", "put", object_bytes, num_objects, threads, 1, 1, part_bytes, put_elapsed),
        _record(suite, "botocore_mp", "get", object_bytes, num_objects, threads, 1, 1, part_bytes, get_elapsed),
    ]


def _mp_ts_worker(rank, bucket, prefix, object_bytes, num_objects, concurrency, barrier, out_q):
    payload = _make_payload(object_bytes)
    ctx = ts.Context(
        {
            "s3_request_concurrency": {"limit": concurrency},
            "data_copy_concurrency": {"limit": min(concurrency, 64)},
        }
    )
    kv = ts.KvStore.open(_ts_s3_base_spec(bucket, f"{prefix}/p{rank}"), context=ctx).result()
    keys = [f"obj_{i:06d}" for i in range(num_objects)]

    barrier.wait()
    t0 = time.perf_counter()
    futs = [kv.write(k, payload) for k in keys]
    for f in futs:
        f.result()
    barrier.wait()
    put_elapsed = time.perf_counter() - t0

    barrier.wait()
    t0 = time.perf_counter()
    rfuts = [kv.read(k) for k in keys]
    total_read = sum(len(f.result().value) for f in rfuts)
    barrier.wait()
    get_elapsed = time.perf_counter() - t0
    assert total_read == object_bytes * num_objects

    kv.delete_range(ts.KvStore.KeyRange()).result()
    out_q.put((put_elapsed, get_elapsed))


def bench_multiprocess_ts(
    bucket: str,
    prefix: str,
    object_bytes: int,
    objects_per_proc: int,
    processes: int,
    concurrency_per_proc: int,
) -> list[BenchResult]:
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(processes)
    out_q = ctx.Queue()
    workers = [
        ctx.Process(
            target=_mp_ts_worker,
            args=(r, bucket, prefix, object_bytes, objects_per_proc, concurrency_per_proc, barrier, out_q),
        )
        for r in range(processes)
    ]
    for w in workers:
        w.start()
    results = [out_q.get() for _ in workers]
    for w in workers:
        w.join()
        assert w.exitcode == 0, f"worker exited with {w.exitcode}"
    put_elapsed = max(r[0] for r in results)
    get_elapsed = max(r[1] for r in results)
    total_objs = objects_per_proc * processes
    return [
        _record("multiprocess", "ts_s3_vh", "put", object_bytes, total_objs, concurrency_per_proc, processes, 1, 0, put_elapsed),
        _record("multiprocess", "ts_s3_vh", "get", object_bytes, total_objs, concurrency_per_proc, processes, 1, 0, get_elapsed),
    ]


def bench_tensorstore_zarr3_formats(
    bucket: str,
    prefix: str,
    total_mib: int,
    chunk_mib: int,
    concurrency: int,
    *,
    use_ocdbt: bool,
    target_data_file_mib: int = 0,
    compression: str | None = None,
) -> list[BenchResult]:
    """Compare direct zarr3-on-s3 vs zarr3-on-ocdbt(numbered)-on-s3 with realistic float32 arrays."""
    num_chunks = max(1, total_mib // chunk_mib)
    chunk_elems = (chunk_mib * MIB) // 4
    arr_shape = [num_chunks, chunk_elems]
    chunk_shape = [1, chunk_elems]
    # Random float32 tensor (incompressible, matches model/optimizer weights)
    rng = np.random.default_rng(7)
    slab = rng.standard_normal(chunk_elems, dtype=np.float32)
    data = np.broadcast_to(slab, arr_shape)

    ctx = ts.Context(
        {
            "s3_request_concurrency": {"limit": concurrency},
            "data_copy_concurrency": {"limit": min(concurrency, 64)},
            "cache_pool": {"total_bytes_limit": 2 * GIB},
        }
    )
    base = _ts_s3_base_spec(bucket, prefix)
    if use_ocdbt:
        kv_spec: dict = {
            "driver": "ocdbt",
            "base": base,
            "path": "arr/",
            "config": {"manifest_kind": "numbered"},
        }
        if target_data_file_mib > 0:
            kv_spec["target_data_file_size"] = target_data_file_mib * MIB
        if compression == "none":
            kv_spec["config"]["compression"] = None
        elif compression == "zstd":
            kv_spec["config"]["compression"] = {"id": "zstd"}
        label = f"ocdbt_numbered_tdf{target_data_file_mib}m_{compression or 'default'}"
    else:
        kv_spec = {**base, "path": base["path"] + "arr/"}
        label = f"zarr3_direct_{compression or 'default'}"

    metadata: dict = {
        "shape": arr_shape,
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape}},
    }
    if not use_ocdbt and compression == "none":
        metadata["codecs"] = [{"name": "bytes", "configuration": {"endian": "little"}}]
    elif not use_ocdbt and compression == "zstd":
        metadata["codecs"] = [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 1}},
        ]

    spec = {"driver": "zarr3", "kvstore": kv_spec, "metadata": metadata}

    t0 = time.perf_counter()
    if use_ocdbt:
        txn = ts.Transaction(atomic=True)
        store = ts.open(spec, create=True, open=True, context=ctx).result().with_transaction(txn)
        store[...].write(data).commit.result()
        txn.commit_sync()
    else:
        store = ts.open(spec, create=True, open=True, context=ctx).result()
        store[...].write(data).commit.result()
    put_elapsed = time.perf_counter() - t0

    # Read back with fresh context so nothing comes from cache
    read_ctx = ts.Context(
        {
            "s3_request_concurrency": {"limit": concurrency},
            "data_copy_concurrency": {"limit": min(concurrency, 64)},
        }
    )
    read_kv = {"driver": "ocdbt", "base": base, "path": "arr/"} if use_ocdbt else kv_spec
    t0 = time.perf_counter()
    rstore = ts.open({"driver": "zarr3", "kvstore": read_kv}, open=True, context=read_ctx).result()
    out = rstore[...].read().result()
    get_elapsed = time.perf_counter() - t0
    assert out.shape == tuple(arr_shape) and out[0, 0] == slab[0]

    # Cleanup
    client = _make_botocore_client()
    _delete_prefix_botocore(client, bucket, prefix)

    total_bytes = num_chunks * chunk_mib * MIB
    return [
        _record("zarr3_format", label, "put", chunk_mib * MIB, num_chunks, concurrency, 1, 1, 0, put_elapsed, extra={"total_mib": total_bytes // MIB}),
        _record("zarr3_format", label, "get", chunk_mib * MIB, num_chunks, concurrency, 1, 1, 0, get_elapsed, extra={"total_mib": total_bytes // MIB}),
    ]


def bench_multinode_ts(
    bucket: str,
    prefix: str,
    object_bytes: int,
    objects_per_node: int,
    concurrency: int,
    out_path: str | None,
) -> list[BenchResult]:
    """Run synchronized multi-node S3 load using Slurm rank env vars + S3 barrier objects."""
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    world = int(os.environ.get("SLURM_NTASKS", "1"))
    client = _make_botocore_client(max_pool=max(concurrency * 2, 128))

    def s3_barrier(tag: str) -> None:
        if world <= 1:
            return
        bprefix = f"{prefix}/_barrier/{tag}"
        client.put_object(Bucket=bucket, Key=f"{bprefix}/rank_{rank}", Body=b"1")
        while True:
            resp = client.list_objects_v2(Bucket=bucket, Prefix=f"{bprefix}/")
            if resp.get("KeyCount", 0) >= world:
                break
            time.sleep(0.05)

    payload = _make_payload(object_bytes)
    ctx = ts.Context(
        {
            "s3_request_concurrency": {"limit": concurrency},
            "data_copy_concurrency": {"limit": min(concurrency, 64)},
        }
    )
    kv = ts.KvStore.open(_ts_s3_base_spec(bucket, f"{prefix}/n{rank}"), context=ctx).result()
    keys = [f"obj_{i:06d}" for i in range(objects_per_node)]

    s3_barrier("start_put")
    t0 = time.perf_counter()
    futs = [kv.write(k, payload) for k in keys]
    for f in futs:
        f.result()
    local_put_s = time.perf_counter() - t0
    s3_barrier("end_put")
    wall_put_s = time.perf_counter() - t0

    s3_barrier("start_get")
    t0 = time.perf_counter()
    rfuts = [kv.read(k) for k in keys]
    total_read = sum(len(f.result().value) for f in rfuts)
    local_get_s = time.perf_counter() - t0
    s3_barrier("end_get")
    wall_get_s = time.perf_counter() - t0
    assert total_read == object_bytes * objects_per_node

    s3_barrier("cleanup")
    kv.delete_range(ts.KvStore.KeyRange()).result()
    s3_barrier("done")
    if rank == 0:
        _delete_prefix_botocore(client, bucket, f"{prefix}/_barrier")

    res = []
    if rank == 0:
        total_objs = objects_per_node * world
        res.append(
            _record(
                "multinode",
                "ts_s3_vh",
                "put",
                object_bytes,
                total_objs,
                concurrency,
                world,
                world,
                0,
                wall_put_s,
                extra={"rank0_local_s": round(local_put_s, 3), "host": socket.gethostname()},
            )
        )
        res.append(
            _record(
                "multinode",
                "ts_s3_vh",
                "get",
                object_bytes,
                total_objs,
                concurrency,
                world,
                world,
                0,
                wall_get_s,
                extra={"rank0_local_s": round(local_get_s, 3), "host": socket.gethostname()},
            )
        )
    return res


def emit(results: list[BenchResult], out_path: str | None) -> None:
    for r in results:
        line = json.dumps(asdict(r))
        print(
            f"[{r.suite:12s}] {r.client:28s} {r.op:3s} obj={r.object_bytes/MIB:6.2f}MiB "
            f"n={r.num_objects:4d} thr={r.threads:3d} proc={r.processes:2d} nodes={r.nodes} "
            f"part={r.part_bytes/MIB:5.1f}MiB | {r.elapsed_s:6.2f}s | {r.mib_per_s:7.1f} MiB/s ({r.mb_per_s:7.1f} MB/s) | {r.ops_per_s:7.1f} ops/s",
            flush=True,
        )
        if out_path:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "a") as f:
                f.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s3-prefix", required=True, help="s3://bucket/prefix for scratch benchmark data")
    parser.add_argument("--out", help="JSONL file to append results to")
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["sizes", "threads", "multipart", "multiprocess", "zarr3"],
        choices=["sizes", "threads", "multipart", "multiprocess", "zarr3", "multinode"],
    )
    parser.add_argument("--mn-obj-mib", type=int, default=16)
    parser.add_argument("--mn-objs-per-node", type=int, default=64)
    parser.add_argument("--mn-concurrency", type=int, default=32)
    args = parser.parse_args()

    bucket, base_prefix = _parse_s3_url(args.s3_prefix)
    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    root = f"{base_prefix}/{run_id}" if base_prefix else run_id

    if "sizes" in args.suites:
        # Object size sweep: 64 KiB up to 256 MiB with TensorStore C++ s3 (concurrency=32) and botocore (threads=32)
        size_plan = [
            (64 * 1024, 512),     # 32 MiB total (IOPS test)
            (256 * 1024, 256),    # 64 MiB total
            (1 * MIB, 128),       # 128 MiB total
            (4 * MIB, 64),        # 256 MiB total
            (16 * MIB, 48),       # 768 MiB total
            (64 * MIB, 16),       # 1024 MiB total
            (128 * MIB, 8),       # 1024 MiB total
            (256 * MIB, 4),       # 1024 MiB total
        ]
        for obj_bytes, n_objs in size_plan:
            emit(
                bench_tensorstore_kvstore(bucket, f"{root}/sz_ts_{obj_bytes}", obj_bytes, n_objs, concurrency=32, suite="sizes"),
                args.out,
            )
            if obj_bytes <= 64 * MIB:
                emit(
                    bench_botocore_single(bucket, f"{root}/sz_bc_{obj_bytes}", obj_bytes, min(n_objs, 64), threads=32, suite="sizes"),
                    args.out,
                )
        # Also compare path-style vs virtual-hosted at 16 MiB
        emit(
            bench_tensorstore_kvstore(bucket, f"{root}/sz_ts_path", 16 * MIB, 48, concurrency=32, path_style=True, suite="sizes"),
            args.out,
        )

    if "threads" in args.suites:
        for conc in [1, 4, 8, 16, 32, 64, 128]:
            emit(
                bench_tensorstore_kvstore(bucket, f"{root}/thr_ts_{conc}", 16 * MIB, 64, concurrency=conc, suite="threads"),
                args.out,
            )
        for thr in [1, 4, 8, 16, 32, 64]:
            emit(
                bench_botocore_single(bucket, f"{root}/thr_bc_{thr}", 16 * MIB, 48, threads=thr, suite="threads"),
                args.out,
            )

    if "multipart" in args.suites:
        # Multipart upload + parallel byte-range download of 512 MiB objects
        for part_mib in [8, 16, 32, 64]:
            for thr in [8, 16, 32]:
                emit(
                    bench_botocore_multipart(
                        bucket, f"{root}/mp_{part_mib}m_t{thr}", 512 * MIB, 2, part_mib * MIB, thr, suite="multipart"
                    ),
                    args.out,
                )

    if "multiprocess" in args.suites:
        for procs in [1, 2, 4, 8]:
            objs_per_proc = max(16, 128 // procs)
            emit(
                bench_multiprocess_ts(bucket, f"{root}/mp_p{procs}", 16 * MIB, objs_per_proc, procs, concurrency_per_proc=8),
                args.out,
            )

    if "zarr3" in args.suites:
        total_mib = 1024
        for chunk_mib in [8, 16, 32, 64, 128]:
            emit(
                bench_tensorstore_zarr3_formats(
                    bucket, f"{root}/z3_direct_{chunk_mib}m_c16", total_mib, chunk_mib, concurrency=16, use_ocdbt=False, compression="none"
                ),
                args.out,
            )
        for chunk_mib, tdf_mib in [(16, 16), (16, 32), (16, 64), (32, 32), (64, 64), (64, 128)]:
            emit(
                bench_tensorstore_zarr3_formats(
                    bucket,
                    f"{root}/z3_ocdbt_{chunk_mib}m_tdf{tdf_mib}m_c16",
                    total_mib,
                    chunk_mib,
                    concurrency=16,
                    use_ocdbt=True,
                    target_data_file_mib=tdf_mib,
                    compression="none",
                ),
                args.out,
            )
        # Also test zstd compression vs raw on OCDBT
        emit(
            bench_tensorstore_zarr3_formats(
                bucket, f"{root}/z3_ocdbt_16m_tdf16m_zstd", total_mib, 16, concurrency=16, use_ocdbt=True, target_data_file_mib=16, compression="zstd"
            ),
            args.out,
        )

    if "multinode" in args.suites:
        emit(
            bench_multinode_ts(
                bucket,
                f"{base_prefix}/mn_{args.mn_obj_mib}m_c{args.mn_concurrency}",
                args.mn_obj_mib * MIB,
                args.mn_objs_per_node,
                args.mn_concurrency,
                args.out,
            ),
            args.out,
        )


if __name__ == "__main__":
    main()
