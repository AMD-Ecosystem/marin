# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Tiers a checkpoint save parks its snapshot in before the checkpoint store has it.

A save must copy its share off the device before training resumes, because the next step donates
those buffers. Where that copy lands decides how long training stalls: host memory costs only the
device-to-host transfer (on GPU, one DMA into pinned host memory), a node-local disk adds its write
time, and the checkpoint store (NFS, an object store) adds its own. A save fills the tiers in order,
so as much of the share as fits stays in host memory and only the overflow goes to the next tier.
Each tier then drains into the checkpoint store in the background while training continues.

The drain hands TensorStore zero-copy views (of pinned buffers, or of the spill files' page cache)
rather than fresh NumPy copies. Faulting in fresh host memory runs at a few GiB/s per process, and
far slower while the GPUs are busy, so a copy there would make the drain, not the store, the
bottleneck.
"""

import asyncio
import logging
import math
import os
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol

import jax
import numpy as np

from levanter.utils.byte_budget import HostByteBudget

logger = logging.getLogger(__name__)

_SPILL_DIRECTORY_PREFIX = "levanter-checkpoint-"
_ABANDONED_SPILL_IDLE = 600.0


HostData = np.ndarray | jax.Array
"""A host copy of one write: NumPy, or a JAX array in pinned host memory whose DMA may be in flight."""


class Snapshot(Protocol):
    """One write's copy in a tier, handed from the save that puts it to the drain that takes it."""

    def put(self, data: HostData) -> None:
        """Park ``data``. Returns once it no longer depends on the device buffer it came from."""
        ...

    def fail(self, error: BaseException) -> None:
        """Wake a waiting ``take`` with ``error`` when ``put`` will never run."""
        ...

    def take(self) -> np.ndarray:
        """Block until ``put`` runs, then hand over the data. The tier keeps no reference to it.

        The result may be a read-only view whose backing memory is freed when it is dropped.
        """
        ...


class SnapshotTier(Protocol):
    """Somewhere a save can park part of its share until the checkpoint store has it."""

    name: str
    holds_host_memory: bool
    """Whether a parked snapshot keeps host memory, rather than freeing it once ``put`` returns."""

    def capacity_bytes(self) -> int: ...

    def snapshot(self, index: int) -> Snapshot: ...

    def close(self) -> None:
        """Release whatever the drain has not taken. Called once, after the drain finishes."""
        ...


class _OneShot:
    def __init__(self):
        self._ready = threading.Event()
        self._failure: BaseException | None = None

    def fail(self, error: BaseException) -> None:
        if not self._ready.is_set():
            self._failure = error
            self._ready.set()

    def _wait(self) -> None:
        self._ready.wait()
        if self._failure is not None:
            raise self._failure


class _PinnedBytes:
    """Lends a host-memory JAX array's bytes to NumPy. Every view keeps this, and so the array, alive."""

    def __init__(self, array: jax.Array):
        self._array = array
        self.__array_interface__ = {
            "version": 3,
            "shape": array.shape,
            "typestr": f"|V{array.dtype.itemsize}",
            "data": (array.unsafe_buffer_pointer(), True),
        }


def _host_view(data: HostData) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return data
    if data.size == 0:
        return np.empty(data.shape, dtype=data.dtype)
    # The raw pointer does not wait for the device-to-host DMA the way a NumPy conversion does.
    data.block_until_ready()
    # NumPy's DLPack import rejects bfloat16 and float8, so describe the raw bytes and reinterpret them.
    return np.asarray(_PinnedBytes(data)).view(data.dtype)


class HostMemorySnapshot(_OneShot):
    def __init__(self):
        super().__init__()
        self._data: HostData | None = None

    def put(self, data: HostData) -> None:
        if isinstance(data, jax.Array):
            # Returning means the save may let training donate the device buffer this copies.
            data.block_until_ready()
        self._data = data
        self._ready.set()

    def take(self) -> np.ndarray:
        self._wait()
        data, self._data = self._data, None
        if data is None:
            raise RuntimeError("host memory snapshot was already taken")
        return _host_view(data)


_DISK_WRITE_CHUNK_BYTES = 16 * 1024**2


def _write_host_array_to_file(host: np.ndarray, path: str) -> None:
    """Write ``host`` in C order while releasing the GIL for contiguous non-scalar buffers."""
    if host.size == 0 or host.ndim == 0 or not host.flags.c_contiguous:
        # tofile writes C order whatever the layout; ascontiguousarray would also turn a scalar into shape (1,).
        host.tofile(path)
        return
    # Reinterpret raw bytes via uint8 so custom dtypes (bfloat16, fp8) support zero-copy memoryviews.
    raw = memoryview(host.reshape(-1).view(np.uint8))
    total = len(raw)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        offset = 0
        while offset < total:
            end = min(offset + _DISK_WRITE_CHUNK_BYTES, total)
            written = os.write(fd, raw[offset:end])
            if written <= 0:
                raise OSError(f"short write to {path} at offset {offset}")
            offset += written
    finally:
        os.close(fd)


class LocalDiskSnapshot(_OneShot):
    def __init__(self, path: str):
        super().__init__()
        self.path = path
        self._shape: tuple[int, ...] = ()
        self._dtype: np.dtype | None = None

    def put(self, data: HostData) -> None:
        host = _host_view(data)
        _write_host_array_to_file(host, self.path)
        self._shape, self._dtype = host.shape, host.dtype
        self._ready.set()

    def take(self) -> np.ndarray:
        self._wait()
        if math.prod(self._shape) == 0:
            # NumPy cannot map an empty file.
            data = np.empty(self._shape, dtype=self._dtype)
        else:
            data = np.memmap(self.path, dtype=self._dtype, mode="r", shape=self._shape)
        # Free the disk as the drain goes, so a slow drain never needs room for two saves. The
        # mapping keeps the file's pages until the drain drops it.
        os.unlink(self.path)
        return data


class HostMemoryTier:
    """Keeps snapshots in this process's memory, up to ``capacity`` bytes."""

    name = "host memory"
    holds_host_memory = True

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError(f"host memory tier capacity must be positive, got {capacity}")
        self._capacity = capacity

    def capacity_bytes(self) -> int:
        return self._capacity

    def snapshot(self, index: int) -> Snapshot:
        return HostMemorySnapshot()

    def close(self) -> None:
        pass


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_abandoned_spill_directories(root: str) -> None:
    """Remove the spill directories that processes on this host left in ``root`` when they died mid-save.

    A directory counts as abandoned once its owner's pid is gone and it has been idle for
    ``_ABANDONED_SPILL_IDLE``: containers sharing a hostname may not see each other's pids, but a
    live save keeps touching its directory as it creates and drains files.
    """
    owner_prefix = f"{_SPILL_DIRECTORY_PREFIX}{socket.gethostname()}-"
    for entry in os.scandir(root):
        if not entry.name.startswith(owner_prefix) or not entry.is_dir(follow_symlinks=False):
            continue
        pid = entry.name[len(owner_prefix) :].split("-", 1)[0]
        if not pid.isdigit() or _process_alive(int(pid)):
            continue
        if time.time() - entry.stat(follow_symlinks=False).st_mtime < _ABANDONED_SPILL_IDLE:
            continue
        logger.info("Removing checkpoint spill directory %s abandoned by process %s", entry.path, pid)
        shutil.rmtree(entry.path, ignore_errors=True)


class LocalDiskTier:
    """Writes snapshots to a fresh directory under ``root``, such as an NVMe scratch disk.

    The directory is created on construction and removed by ``close``. Its capacity is the free
    space on that filesystem when the save asks. Construction first removes directories that dead
    processes on this host abandoned there, so saves interrupted by a kill do not fill the disk.
    """

    holds_host_memory = False

    def __init__(self, root: str):
        if "://" in root:
            raise ValueError(f"local disk tier needs a local directory, got {root}")
        os.makedirs(root, exist_ok=True)
        _remove_abandoned_spill_directories(root)
        owner = f"{_SPILL_DIRECTORY_PREFIX}{socket.gethostname()}-{os.getpid()}-"
        self.directory = tempfile.mkdtemp(prefix=owner, dir=root)
        self.name = f"local disk {self.directory}"

    def capacity_bytes(self) -> int:
        return shutil.disk_usage(self.directory).free

    def snapshot(self, index: int) -> Snapshot:
        return LocalDiskSnapshot(os.path.join(self.directory, f"{index}.bin"))

    def close(self) -> None:
        try:
            shutil.rmtree(self.directory)
        except OSError:
            logger.exception("Could not remove checkpoint spill directory %s", self.directory)


def assign_tiers(sizes: Sequence[int], capacities: Sequence[int]) -> list[int]:
    """Give each write, in order, the first tier that still has room for it.

    Raises:
        ValueError: when a write fits in no tier.
    """
    remaining = list(capacities)
    assignment: list[int] = []
    for index, size in enumerate(sizes):
        for tier, room in enumerate(remaining):
            if size <= room:
                remaining[tier] -= size
                assignment.append(tier)
                break
        else:
            raise ValueError(
                f"checkpoint write {index} of {size} bytes fits in no tier; remaining capacities {remaining}"
            )
    return assignment


def snapshot_into_tiers(
    stages: Sequence[Callable[[], Awaitable[HostData]]],
    sizes: Sequence[int],
    snapshots: Sequence[Snapshot],
    assignment: Sequence[int],
    tiers: Sequence[SnapshotTier],
    max_staged_host_bytes: int,
) -> int:
    """Copy every write off the device and put it in its tier's snapshot. Returns once all are put.

    The deepest tier fills first, through ``max_staged_host_bytes`` of staging memory, so the
    snapshots that stay in host memory are taken last and never compete with that staging.

    Returns:
        The peak host bytes this held: staging in flight, or the parked host-memory snapshots.
    """
    gate = HostByteBudget(max_staged_host_bytes)
    parked_host_bytes = 0

    async def copy(index: int) -> None:
        async with gate.reserve(sizes[index]):
            data = await stages[index]()
            await asyncio.to_thread(snapshots[index].put, data)

    async def copy_all() -> None:
        nonlocal parked_host_bytes
        for tier_index in reversed(range(len(tiers))):
            members = [index for index, tier in enumerate(assignment) if tier == tier_index]
            await asyncio.gather(*(copy(index) for index in members))
            if tiers[tier_index].holds_host_memory:
                parked_host_bytes += sum(sizes[index] for index in members)

    try:
        asyncio.run(copy_all())
    except BaseException as error:
        # The drain is waiting on these. Failing them ends it promptly.
        for snapshot in snapshots:
            snapshot.fail(error)
        raise
    return max(gate.peak_bytes, parked_host_bytes)
