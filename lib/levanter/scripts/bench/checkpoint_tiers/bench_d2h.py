# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Device-to-host copy methods for a sharded state on one node's GPUs, in GiB/s."""

import argparse
import asyncio
import concurrent.futures
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, SingleDeviceSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint_tiers import HostMemorySnapshot
from levanter.tensorstore_serialization import _transfer_shard_to_pageable_host

GIB = 1024**3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size-gib", type=float, default=32)
    parser.add_argument("--arrays", type=int, default=16)
    args = parser.parse_args()
    devices = jax.devices()
    mesh = Mesh(np.array(devices), ("data",))
    sharding = NamedSharding(mesh, P("data", None))
    cols = 8192
    rows = int(args.size_gib * GIB) // (args.arrays * len(devices) * cols * 4) * len(devices)
    shape = (rows, cols)

    @partial(jax.jit, out_shardings=sharding)
    def make(i):
        return jax.lax.broadcasted_iota(jnp.float32, shape, 0) + i

    state = [make(jnp.float32(i)) for i in range(args.arrays)]
    jax.block_until_ready(state)
    shards = [shard for array in state for shard in array.addressable_shards]
    total = sum(s.data.nbytes for s in shards) / GIB
    print(f"{total:.1f} GiB in {len(shards)} shards on {len(devices)} devices", flush=True)

    def timed(name, fn):
        fn()  # warm
        started = time.perf_counter()
        out = fn()
        elapsed = time.perf_counter() - started
        print(f"{name:42s} {elapsed:7.2f}s {total / elapsed:7.2f} GiB/s", flush=True)
        del out

    def current():
        async def run():
            return await asyncio.gather(*(_transfer_shard_to_pageable_host(s) for s in shards))

        return asyncio.run(run())

    def current_threads():
        def one(s):
            return asyncio.run(_transfer_shard_to_pageable_host(s))

        with concurrent.futures.ThreadPoolExecutor(len(devices)) as pool:
            return list(pool.map(one, shards))

    cpu = jax.local_devices(backend="cpu")[0]

    def pageable_put_then_copy():
        staged = [jax.device_put(s.data, SingleDeviceSharding(cpu, memory_kind="unpinned_host")) for s in shards]
        return [np.array(x, copy=True) for x in staged]

    def pinned_host_put():
        staged = [jax.device_put(s.data, SingleDeviceSharding(s.device, memory_kind="pinned_host")) for s in shards]
        jax.block_until_ready(staged)
        return staged

    def pinned_host_put_numpy():
        staged = pinned_host_put()
        return [np.array(x, copy=True) for x in staged]

    def pinned_host_snapshot_view():
        views = []
        for x in pinned_host_put():
            snapshot = HostMemorySnapshot()
            snapshot.put(x)
            views.append(snapshot.take())
        return views

    def copy_to_host_async_then_asarray():
        for s in shards:
            s.data.copy_to_host_async()
        return [np.asarray(s.data) for s in shards]

    def device_get_all():
        return jax.device_get([s.data for s in shards])

    def device_copy_in_hbm():
        out = [jnp.copy(a) for a in state]
        jax.block_until_ready(out)
        return out

    for name, fn in [
        ("current _transfer_shard_to_pageable_host", current),
        ("current, one thread per device", current_threads),
        ("device_put unpinned_host + np.array", pageable_put_then_copy),
        ("device_put pinned_host (DMA only)", pinned_host_put),
        ("device_put pinned_host + np.array", pinned_host_put_numpy),
        ("device_put pinned_host + snapshot view", pinned_host_snapshot_view),
        ("copy_to_host_async + np.asarray", copy_to_host_async_then_asarray),
        ("jax.device_get", device_get_all),
        ("HBM copy (jnp.copy)", device_copy_in_hbm),
    ]:
        try:
            timed(name, fn)
        except Exception as error:
            print(f"{name:42s} FAILED {type(error).__name__}: {str(error)[:200]}", flush=True)


if __name__ == "__main__":
    main()
