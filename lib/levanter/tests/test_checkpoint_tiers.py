# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import gc
import math
import os
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from levanter.checkpoint_tiers import HostMemoryTier, LocalDiskTier, assign_tiers, snapshot_into_tiers


def test_writes_fill_host_memory_first_and_the_overflow_goes_to_the_next_tier():
    assert assign_tiers([4, 4, 4, 4], [8, 100]) == [0, 0, 1, 1]


def test_a_write_too_large_for_host_memory_goes_deeper_while_later_writes_still_fit():
    assert assign_tiers([10, 2, 6], [8, 100]) == [1, 0, 0]


def test_a_write_that_fits_no_tier_raises():
    with pytest.raises(ValueError, match="fits in no tier"):
        assign_tiers([4, 200], [8, 100])


def _stage(value: np.ndarray, order: list[int], index: int):
    async def stage():
        order.append(index)
        return value

    return stage


def test_snapshots_round_trip_through_both_tiers_and_free_the_disk(tmp_path):
    values = [np.arange(16, dtype=np.float32) + i for i in range(4)]
    sizes = [value.nbytes for value in values]
    tiers = [HostMemoryTier(2 * sizes[0]), LocalDiskTier(str(tmp_path))]
    assignment = assign_tiers(sizes, [tier.capacity_bytes() for tier in tiers])
    snapshots = [tiers[tier].snapshot(index) for index, tier in enumerate(assignment)]
    order: list[int] = []

    peak = snapshot_into_tiers(
        [_stage(value, order, index) for index, value in enumerate(values)],
        sizes,
        snapshots,
        assignment,
        tiers,
        max_staged_host_bytes=sizes[0],
    )

    assert assignment == [0, 0, 1, 1]
    # The disk fills first, so the parked host snapshots never compete with spill staging.
    assert order == [2, 3, 0, 1]
    assert peak == 2 * sizes[0]
    for snapshot, value in zip(snapshots, values):
        np.testing.assert_array_equal(snapshot.take(), value)
    disk_tier = tiers[1]
    assert isinstance(disk_tier, LocalDiskTier)
    assert list((tmp_path / disk_tier.directory).iterdir()) == []
    disk_tier.close()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("dtype", "shape"),
    [(jnp.bfloat16, (33, 7)), (jnp.float8_e4m3fn, (5,)), (jnp.float32, ()), (jnp.bfloat16, (0, 4))],
)
def test_host_jax_arrays_of_any_dtype_outlive_their_owner_in_both_tiers(tmp_path, dtype, shape):
    values = (jnp.arange(math.prod(shape)) % 7).reshape(shape).astype(dtype)
    expected = np.array(values)
    disk_tier = LocalDiskTier(str(tmp_path))
    snapshots = [HostMemoryTier(1 << 20).snapshot(0), disk_tier.snapshot(1)]
    for snapshot in snapshots:
        snapshot.put(values)
    del values
    taken = [snapshot.take() for snapshot in snapshots]
    gc.collect()

    for data in taken:
        assert data.dtype == expected.dtype
        assert data.shape == expected.shape
        np.testing.assert_array_equal(data, expected)
    disk_tier.close()


def test_snapshots_of_an_array_still_being_computed_hold_its_final_values(tmp_path):
    @jax.jit
    def slow(x):
        return jax.lax.fori_loop(0, 40, lambda _, y: jnp.tanh(y @ y.T) + 1.0, x)

    x = jnp.full((800, 800), 1e-3, dtype=jnp.float32)
    expected = np.asarray(slow(x))
    disk_tier = LocalDiskTier(str(tmp_path))
    snapshots = [HostMemoryTier(1 << 30).snapshot(0), disk_tier.snapshot(1)]
    for snapshot in snapshots:
        # Dispatched asynchronously, like a device-to-host copy still in flight.
        snapshot.put(slow(x))

    for snapshot in snapshots:
        np.testing.assert_array_equal(snapshot.take(), expected)
    disk_tier.close()


def test_a_failed_stage_wakes_every_waiting_drain(tmp_path):
    tiers = [HostMemoryTier(64), LocalDiskTier(str(tmp_path))]
    sizes = [64, 64]
    assignment = assign_tiers(sizes, [tier.capacity_bytes() for tier in tiers])
    snapshots = [tiers[tier].snapshot(index) for index, tier in enumerate(assignment)]

    async def broken():
        raise OSError("device lost")

    async def fine():
        return np.zeros(16, dtype=np.float32)

    with pytest.raises(OSError, match="device lost"):
        snapshot_into_tiers([fine, broken], sizes, snapshots, assignment, tiers, max_staged_host_bytes=64)

    with pytest.raises(OSError, match="device lost"):
        snapshots[1].take()
    tiers[1].close()


def _spill_directory_of_a_killed_save(root) -> str:
    script = (
        "import os, sys\n"
        "from levanter.checkpoint_tiers import LocalDiskTier\n"
        "tier = LocalDiskTier(sys.argv[1])\n"
        "open(os.path.join(tier.directory, '0.bin'), 'wb').write(b'partial')\n"
        "print(tier.directory, flush=True)\n"
        "os._exit(9)\n"
    )
    result = subprocess.run([sys.executable, "-c", script, str(root)], capture_output=True, text=True)
    assert result.returncode == 9, result.stderr
    return result.stdout.strip()


def _age(directory: str) -> None:
    long_ago = time.time() - 3600
    os.utime(directory, (long_ago, long_ago))


def test_a_new_disk_tier_removes_only_idle_spill_directories_of_dead_processes(tmp_path):
    abandoned = _spill_directory_of_a_killed_save(tmp_path)
    recently_abandoned = _spill_directory_of_a_killed_save(tmp_path)
    live = LocalDiskTier(str(tmp_path))
    _age(abandoned)
    _age(live.directory)

    fresh = LocalDiskTier(str(tmp_path))

    assert not os.path.exists(abandoned)
    assert os.path.isdir(recently_abandoned)
    assert os.path.isdir(live.directory)
    live.close()
    fresh.close()
