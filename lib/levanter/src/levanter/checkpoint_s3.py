# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""S3 transport, local NVMe checkpoint caching, and decoupled remote archival for multi-tier checkpointing.

Supports three production write paths to S3-compatible object stores (including Vultr Ceph RGW,
AWS S3, Cloudflare R2, and CoreWeave):
  - Path 1 (Memory -> S3): TensorStore writes directly from pinned host memory with S3-tuned chunking,
    concurrency, numbered OCDBT manifests or lock-free direct zarr3, and optional multi-bucket striping.
  - Path 2 (Memory -> Local NVMe -> S3): writes a node-local zarr3 checkpoint shard to NVMe, marks the
    local cache hot for fast restarts, and streams the already-encoded chunk files to S3 in parallel.
  - Path 3 (Memory -> Local NVMe -> Shared NFS -> S3): stages on NVMe, commits cluster-wide durable
    checkpoints to Shared NFS with zero lock contention, and asynchronously archives to S3 in a
    decoupled background thread pool across all nodes.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import pathlib
import queue
import shutil
import socket
import threading
import time
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import botocore.config
import botocore.session
import jax
import numpy as np
from jax.experimental import multihost_utils

from rigging.filesystem.s3_compat import configure_fsspec_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

logger = logging.getLogger(__name__)

LOCAL_SHARD_META_FILENAME = ".local_shard_meta.json"
_RANK_DONE_DIR = ".s3_archive_ranks"
_DEFAULT_MULTIPART_THRESHOLD_BYTES = 16 * 1024**2
_DEFAULT_MULTIPART_PART_BYTES = 16 * 1024**2
_DEFAULT_UPLOAD_CONCURRENCY = 16
_FADV_DONTNEED = 4


def is_s3_uri(path: str) -> bool:
    return urllib.parse.urlparse(path).scheme in ("s3", "s3a")


def parse_s3_uri(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("s3", "s3a"):
        raise ValueError(f"Expected s3:// URI, got {url!r}")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def ensure_s3_fsspec_configured(url: str) -> None:
    """Ensure fsspec/s3fs picks up AWS_ENDPOINT_URL for custom S3 endpoints without clobbering region."""
    if not is_s3_uri(url):
        return
    endpoint = os.environ.get("AWS_ENDPOINT_URL")
    if not endpoint:
        return
    configure_fsspec_s3(endpoint)


def drop_page_cache(path: str) -> None:
    """Advise the Linux kernel to evict ``path`` from the page cache after streaming it out."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, _FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def checkpoint_cache_key(checkpoint_path: str) -> str:
    """Stable filesystem-safe subdirectory name derived from a checkpoint's canonical path."""
    normalized = checkpoint_path.rstrip("/")
    digest = hashlib.sha256(normalized.encode()).hexdigest()[:16]
    leaf = normalized.rsplit("/", 1)[-1] or "ckpt"
    safe_leaf = "".join(c if c.isalnum() or c in "-_." else "_" for c in leaf)
    return f"{safe_leaf}-{digest}"


def local_cache_dir_for(cache_root: str, checkpoint_path: str) -> str:
    return os.path.join(cache_root, checkpoint_cache_key(checkpoint_path))


def nfs_staging_dir_for(nfs_root: str, checkpoint_path: str) -> str:
    return os.path.join(nfs_root, checkpoint_cache_key(checkpoint_path))


def assign_s3_buckets(
    array_sizes: Sequence[tuple[str, int]],
    data_buckets: Sequence[str],
) -> dict[str, str]:
    """Deterministically balance arrays across ``data_buckets`` by total byte size (LPT greedy)."""
    if not data_buckets:
        return {}
    buckets = list(data_buckets)
    loads = [0 for _ in buckets]
    # Sort descending by size, breaking ties by path so every process computes the exact same map.
    ordered = sorted(array_sizes, key=lambda item: (-item[1], item[0]))
    mapping: dict[str, str] = {}
    for path, nbytes in ordered:
        best = min(range(len(buckets)), key=lambda i: (loads[i], i))
        mapping[path] = buckets[best]
        loads[best] += nbytes
    return mapping


def write_local_shard_metadata(
    local_dir: str,
    *,
    checkpoint_path: str,
    process_index: int,
    process_count: int,
    kvstore_driver: str,
    write_plan_config: dict[str, int] | None = None,
) -> None:
    payload = {
        "checkpoint_path": checkpoint_path.rstrip("/"),
        "process_index": process_index,
        "process_count": process_count,
        "host": socket.gethostname(),
        "kvstore_driver": kvstore_driver,
        "write_plan_config": write_plan_config or {},
        "timestamp": time.time(),
    }
    meta_path = os.path.join(local_dir, LOCAL_SHARD_META_FILENAME)
    tmp_path = f"{meta_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
    os.replace(tmp_path, meta_path)


def read_local_shard_metadata(local_dir: str) -> dict | None:
    meta_path = os.path.join(local_dir, LOCAL_SHARD_META_FILENAME)
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def local_cache_ready_on_all_ranks(local_cache_root: str | None, checkpoint_path: str) -> str | None:
    """Return this process's local NVMe cache dir if EVERY rank has a valid matching cache for ``checkpoint_path``."""
    local_ok = False
    local_dir = ""
    if local_cache_root is not None:
        local_dir = local_cache_dir_for(local_cache_root, checkpoint_path)
        meta = read_local_shard_metadata(local_dir)
        if (
            meta is not None
            and meta.get("checkpoint_path") == checkpoint_path.rstrip("/")
            and meta.get("process_index") == jax.process_index()
            and meta.get("process_count") == jax.process_count()
        ):
            local_ok = True
    if jax.process_count() == 1:
        return local_dir if local_ok else None
    flags = multihost_utils.process_allgather(np.array([1 if local_ok else 0], dtype=np.int32))
    return local_dir if bool(np.all(flags == 1)) else None


def prune_local_cache(cache_root: str, keep: int, *, preserve_dir: str | None = None) -> None:
    """Keep only the newest ``keep`` completed local cache directories under ``cache_root``."""
    if keep < 0 or not os.path.isdir(cache_root):
        return
    preserve_abs = os.path.abspath(preserve_dir) if preserve_dir else None
    completed: list[tuple[float, str]] = []
    for entry in os.scandir(cache_root):
        if not entry.is_dir(follow_symlinks=False):
            continue
        if preserve_abs and os.path.abspath(entry.path) == preserve_abs:
            continue
        meta = read_local_shard_metadata(entry.path)
        if meta is None:
            continue
        completed.append((float(meta.get("timestamp", 0.0)), entry.path))
    completed.sort(key=lambda item: item[0], reverse=True)
    slots_remaining = max(0, keep - (1 if preserve_abs else 0))
    for _, path in completed[slots_remaining:]:
        shutil.rmtree(path, ignore_errors=True)


def make_s3_client(*, max_pool_connections: int = 64, virtual_hosted: bool = True):
    """Build a botocore S3 client configured from standard AWS_* environment variables."""
    endpoint = os.environ.get("AWS_ENDPOINT_URL")
    region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
    session = botocore.session.get_session()
    cfg = botocore.config.Config(
        max_pool_connections=max_pool_connections,
        connect_timeout=30,
        read_timeout=180,
        retries={"max_attempts": 5, "mode": "standard"},
        # Virtual-hosted addressing gives each bucket its own DNS host / TLS connection pool
        # and avoids per-host path-style throttling on multi-bucket Ceph RGW / Vultr S3.
        s3={"addressing_style": "virtual"} if virtual_hosted else {},
        # Prevent botocore >=1.36 from sending `Content-Encoding: aws-chunked`, which Ceph RGW
        # echoes back on GET and causes TensorStore's libcurl client to fail with CURL error 61.
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    )
    kwargs: dict = {"region_name": region, "config": cfg}
    if endpoint:
        kwargs["endpoint_url"] = endpoint
    return session.create_client("s3", **kwargs)


def _upload_file_to_s3(
    client,
    local_path: str,
    bucket: str,
    key: str,
    *,
    multipart_threshold: int,
    part_bytes: int,
    part_executor: concurrent.futures.ThreadPoolExecutor | None,
    evict_page_cache: bool,
) -> int:
    size = os.path.getsize(local_path)
    try:
        if size <= multipart_threshold:
            with open(local_path, "rb") as f:
                data = f.read()
            client.put_object(Bucket=bucket, Key=key, Body=data)
            return size

        mpu = client.create_multipart_upload(Bucket=bucket, Key=key)
        upload_id = mpu["UploadId"]
        try:
            num_parts = (size + part_bytes - 1) // part_bytes

            def upload_part(part_idx: int) -> dict:
                offset = part_idx * part_bytes
                length = min(part_bytes, size - offset)
                with open(local_path, "rb") as f:
                    f.seek(offset)
                    chunk = f.read(length)
                resp = client.upload_part(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=part_idx + 1,
                    Body=chunk,
                )
                return {"PartNumber": part_idx + 1, "ETag": resp["ETag"]}

            if part_executor is not None and num_parts > 1:
                parts = list(part_executor.map(upload_part, range(num_parts)))
            else:
                parts = [upload_part(i) for i in range(num_parts)]
            parts.sort(key=lambda p: p["PartNumber"])
            client.complete_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
            )
            return size
        except BaseException:
            try:
                client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
            except Exception:
                logger.exception("Failed to abort multipart upload %s for s3://%s/%s", upload_id, bucket, key)
            raise
    finally:
        if evict_page_cache:
            drop_page_cache(local_path)


def collect_checkpoint_files(
    root_dir: str,
    *,
    include_metadata_files: bool,
    exclude_names: frozenset[str] = frozenset({"metadata.json", LOCAL_SHARD_META_FILENAME}),
) -> list[tuple[str, str]]:
    """Return sorted ``(rel_path, abs_path)`` pairs under ``root_dir``.

    When ``include_metadata_files`` is False, omits ``zarr.json`` and ``manifest.json`` so non-zero
    processes only upload their disjoint chunk files.
    """
    files: list[tuple[str, str]] = []
    root = pathlib.Path(root_dir)
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name in exclude_names or name.startswith(".") or name.endswith(".__lock"):
                continue
            if not include_metadata_files and name in ("zarr.json", "manifest.json"):
                continue
            abs_path = os.path.join(dirpath, name)
            rel_path = os.path.relpath(abs_path, root).replace(os.sep, "/")
            files.append((rel_path, abs_path))
    files.sort(key=lambda item: item[0])
    return files


def _bucket_for_rel_path(
    rel_path: str,
    primary_bucket: str,
    array_bucket_map: dict[str, str] | None,
) -> str:
    if not array_bucket_map:
        return primary_bucket
    # Chunk/metadata path format: "<array_path>/c/..." or "<array_path>/zarr.json"
    if "/c/" in rel_path:
        array_path = rel_path.split("/c/", 1)[0]
        return array_bucket_map.get(array_path, primary_bucket)
    if rel_path.endswith("/zarr.json"):
        array_path = rel_path[: -len("/zarr.json")]
        return array_bucket_map.get(array_path, primary_bucket)
    return primary_bucket


def upload_files_to_s3(
    files: Sequence[tuple[str, str]],
    target_s3_dir: str,
    *,
    array_bucket_map: dict[str, str] | None = None,
    concurrency: int = _DEFAULT_UPLOAD_CONCURRENCY,
    multipart_threshold: int = _DEFAULT_MULTIPART_THRESHOLD_BYTES,
    part_bytes: int = _DEFAULT_MULTIPART_PART_BYTES,
    evict_page_cache: bool = True,
) -> tuple[int, float]:
    """Upload ``(rel_path, abs_path)`` pairs to ``target_s3_dir`` in parallel.

    When arrays are striped across multiple S3 buckets, each bucket runs with its own dedicated
    virtual-hosted client and worker pool concurrently so all buckets saturate simultaneously.

    Returns ``(total_bytes_uploaded, elapsed_seconds)``.
    """
    primary_bucket, prefix = parse_s3_uri(target_s3_dir)
    if not files:
        return 0, 0.0
    started = time.perf_counter()

    by_bucket: dict[str, list[tuple[str, str]]] = {}
    for rel_path, abs_path in files:
        bucket = _bucket_for_rel_path(rel_path, primary_bucket, array_bucket_map)
        by_bucket.setdefault(bucket, []).append((rel_path, abs_path))

    num_buckets = len(by_bucket)
    workers_per_bucket = max(4, min(16, (concurrency + num_buckets - 1) // num_buckets))

    def upload_bucket(bucket: str, bucket_files: list[tuple[str, str]]) -> int:
        # Largest-first within each bucket minimizes tail stragglers.
        ordered = sorted(bucket_files, key=lambda item: os.path.getsize(item[1]), reverse=True)
        client = make_s3_client(max_pool_connections=max(workers_per_bucket * 2, 32), virtual_hosted=True)
        has_large = any(os.path.getsize(p) > multipart_threshold for _, p in ordered)
        part_workers = min(8, workers_per_bucket) if has_large else 0

        def upload_one(item: tuple[str, str]) -> int:
            rel_path, abs_path = item
            key = f"{prefix}/{rel_path}" if prefix else rel_path
            part_ex = concurrent.futures.ThreadPoolExecutor(max_workers=part_workers) if part_workers > 1 else None
            try:
                return _upload_file_to_s3(
                    client,
                    abs_path,
                    bucket,
                    key,
                    multipart_threshold=multipart_threshold,
                    part_bytes=part_bytes,
                    part_executor=part_ex,
                    evict_page_cache=evict_page_cache,
                )
            finally:
                if part_ex is not None:
                    part_ex.shutdown(wait=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers_per_bucket) as ex:
            return sum(ex.map(upload_one, ordered))

    if num_buckets == 1:
        only_bucket, only_files = next(iter(by_bucket.items()))
        total_bytes = upload_bucket(only_bucket, only_files)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_buckets) as bucket_ex:
            futures = [bucket_ex.submit(upload_bucket, b, bfiles) for b, bfiles in by_bucket.items()]
            total_bytes = sum(f.result() for f in futures)

    elapsed = time.perf_counter() - started
    return total_bytes, elapsed


def copy_files_to_nfs(
    files: Sequence[tuple[str, str]],
    target_nfs_dir: str,
    *,
    concurrency: int = 32,
    evict_source_cache: bool = False,
) -> tuple[int, float]:
    """Copy ``(rel_path, abs_path)`` pairs from local NVMe into a shared NFS directory in parallel.

    Uses kernel zero-copy ``shutil.copyfile`` (``copy_file_range``/``sendfile`` on Linux) and
    writes directly to disjoint chunk destinations (readers only discover the checkpoint after
    ``metadata.json`` is atomically renamed into place last).
    """
    if not files:
        return 0, 0.0
    started = time.perf_counter()
    os.makedirs(target_nfs_dir, exist_ok=True)
    # Pre-create parent directories once to avoid redundant stat/mkdir RPCs across threads.
    parents = {os.path.dirname(os.path.join(target_nfs_dir, rel)) for rel, _ in files}
    for parent in sorted(parents):
        os.makedirs(parent, exist_ok=True)

    # Copy largest files first to minimize tail stragglers across NFS worker threads.
    ordered = sorted(files, key=lambda item: os.path.getsize(item[1]), reverse=True)

    def copy_one(item: tuple[str, str]) -> int:
        rel_path, src_path = item
        dst_path = os.path.join(target_nfs_dir, rel_path)
        size = os.path.getsize(src_path)
        shutil.copyfile(src_path, dst_path)
        if evict_source_cache:
            drop_page_cache(src_path)
        return size

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        sizes = list(ex.map(copy_one, ordered))
    return sum(sizes), time.perf_counter() - started


def delete_s3_checkpoint_with_stripes(checkpoint_url: str, data_buckets: Sequence[str] = ()) -> None:
    """Delete a checkpoint prefix from its primary S3 bucket and any striped data buckets."""
    primary_bucket, prefix = parse_s3_uri(checkpoint_url)
    buckets = list(dict.fromkeys([primary_bucket, *data_buckets]))
    client = make_s3_client(max_pool_connections=64)
    paginator = client.get_paginator("list_objects_v2")
    for bucket in buckets:
        try:
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
                keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
                if keys:
                    for i in range(0, len(keys), 1000):
                        client.delete_objects(Bucket=bucket, Delete={"Objects": keys[i : i + 1000], "Quiet": True})
        except Exception:
            logger.exception("Failed deleting S3 prefix s3://%s/%s", bucket, prefix)


@dataclass(frozen=True)
class _ArchiveTask:
    source_dir: str
    target_s3_dir: str
    files: list[tuple[str, str]]
    array_bucket_map: dict[str, str] | None
    concurrency: int
    multipart_threshold: int
    part_bytes: int
    process_index: int
    process_count: int
    on_all_ranks_uploaded: Callable[[], None] | None
    evict_page_cache: bool


class RemoteCheckpointArchiver:
    """Decoupled background worker that promotes completed local/NFS checkpoints to S3.

    Each process runs one archiver thread. After uploading its disjoint files to S3, each process
    writes a small rank-done marker object; process 0 waits for all ranks' markers, invokes
    ``on_all_ranks_uploaded`` (typically writing ``metadata.json`` to S3), and cleans up the
    markers. Training and Tier 2 (NFS) saves never block on S3 unless ``wait_until_finished()``
    is called explicitly.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[_ArchiveTask] = queue.Queue()
        self._lock = threading.Lock()
        self._in_flight = 0
        self._idle = threading.Event()
        self._idle.set()
        self._error: BaseException | None = None
        self._last_elapsed: float = 0.0
        self._last_bytes: int = 0
        self._thread = threading.Thread(target=self._run, name="levanter-s3-archiver", daemon=True)
        self._thread.start()

    @property
    def last_elapsed(self) -> float:
        return self._last_elapsed

    @property
    def last_bytes(self) -> int:
        return self._last_bytes

    def submit(
        self,
        *,
        source_dir: str,
        target_s3_dir: str,
        files: list[tuple[str, str]],
        array_bucket_map: dict[str, str] | None = None,
        concurrency: int = _DEFAULT_UPLOAD_CONCURRENCY,
        multipart_threshold: int = _DEFAULT_MULTIPART_THRESHOLD_BYTES,
        part_bytes: int = _DEFAULT_MULTIPART_PART_BYTES,
        process_index: int | None = None,
        process_count: int | None = None,
        on_all_ranks_uploaded: Callable[[], None] | None = None,
        evict_page_cache: bool = True,
    ) -> None:
        with self._lock:
            self._in_flight += 1
            self._idle.clear()
        self._queue.put(
            _ArchiveTask(
                source_dir=source_dir,
                target_s3_dir=target_s3_dir,
                files=files,
                array_bucket_map=array_bucket_map,
                concurrency=concurrency,
                multipart_threshold=multipart_threshold,
                part_bytes=part_bytes,
                process_index=jax.process_index() if process_index is None else process_index,
                process_count=jax.process_count() if process_count is None else process_count,
                on_all_ranks_uploaded=on_all_ranks_uploaded,
                evict_page_cache=evict_page_cache,
            )
        )

    def wait_until_finished(self) -> None:
        self._idle.wait()
        with self._lock:
            error, self._error = self._error, None
        if error is not None:
            raise error

    def _run(self) -> None:
        while True:
            task = self._queue.get()
            try:
                self._execute(task)
            except BaseException as exc:
                logger.exception("S3 archive promotion failed for %s", task.target_s3_dir)
                with self._lock:
                    if self._error is None:
                        self._error = exc
            finally:
                with self._lock:
                    self._in_flight -= 1
                    if self._in_flight == 0:
                        self._idle.set()

    def _execute(self, task: _ArchiveTask) -> None:
        started = time.perf_counter()
        uploaded_bytes, upload_s = upload_files_to_s3(
            task.files,
            task.target_s3_dir,
            array_bucket_map=task.array_bucket_map,
            concurrency=task.concurrency,
            multipart_threshold=task.multipart_threshold,
            part_bytes=task.part_bytes,
            evict_page_cache=task.evict_page_cache,
        )
        primary_bucket, prefix = parse_s3_uri(task.target_s3_dir)
        client = make_s3_client(max_pool_connections=16)

        if task.process_count > 1:
            marker_prefix = f"{prefix}/{_RANK_DONE_DIR}" if prefix else _RANK_DONE_DIR
            client.put_object(
                Bucket=primary_bucket,
                Key=f"{marker_prefix}/rank-{task.process_index}.done",
                Body=b"ok",
            )
            if task.process_index == 0:
                deadline = time.monotonic() + 3600.0
                while True:
                    resp = client.list_objects_v2(Bucket=primary_bucket, Prefix=f"{marker_prefix}/")
                    if resp.get("KeyCount", 0) >= task.process_count:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting for all {task.process_count} ranks to archive {task.target_s3_dir}"
                        )
                    time.sleep(0.1)

        if task.process_index == 0:
            if task.on_all_ranks_uploaded is not None:
                task.on_all_ranks_uploaded()
            if task.process_count > 1:
                marker_prefix = f"{prefix}/{_RANK_DONE_DIR}" if prefix else _RANK_DONE_DIR
                keys = [{"Key": f"{marker_prefix}/rank-{r}.done"} for r in range(task.process_count)]
                client.delete_objects(Bucket=primary_bucket, Delete={"Objects": keys, "Quiet": True})

        total_elapsed = time.perf_counter() - started
        self._last_elapsed = total_elapsed
        self._last_bytes = uploaded_bytes
        logger.info(
            "Archived checkpoint to %s: rank %d/%d uploaded %.2f GiB in %.2fs (%.1f MiB/s), total %.2fs",
            task.target_s3_dir,
            task.process_index,
            task.process_count,
            uploaded_bytes / 1024**3,
            upload_s,
            (uploaded_bytes / 1024**2) / max(upload_s, 1e-9),
            total_elapsed,
        )


def nfs_checkpoint_ready_on_all_ranks(nfs_staging_root: str | None, checkpoint_path: str) -> str | None:
    """Return the NFS staging directory for ``checkpoint_path`` if it has a complete ``metadata.json``."""
    if nfs_staging_root is None:
        return None
    nfs_dir = nfs_staging_dir_for(nfs_staging_root, checkpoint_path)
    ready = False
    if jax.process_index() == 0:
        ready = os.path.isfile(os.path.join(nfs_dir, "metadata.json"))
    if jax.process_count() > 1:
        flags = multihost_utils.process_allgather(np.array([1 if ready else 0], dtype=np.int32))
        ready = bool(flags[0] == 1)
    return nfs_dir if ready else None


def resolve_s3_archive_metadata_writer(
    checkpoint_path: str,
    metadata_json: str,
) -> Callable[[], None]:
    """Return a callback that atomically publishes ``metadata.json`` to S3 once archival finishes."""
    ensure_s3_fsspec_configured(checkpoint_path)

    def write_meta() -> None:
        StoragePath(prefix_join(checkpoint_path, "metadata.json")).write_text(metadata_json)
        logger.info("Archived metadata.json to %s", checkpoint_path)

    return write_meta
