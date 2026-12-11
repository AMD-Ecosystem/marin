# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Which part of a checkpoint drain slows concurrent GPU training steps, or is slowed by them?

Runs a training-like step on all local GPUs in the main thread while one drain activity runs in a
background thread, and reports how long the activity took and the median step time against the
step alone. Two step variants: ``static`` (fori_loop with a compile-time trip count, like a scan
over layers) and ``dynamic`` (trip count passed at runtime, so XLA's while loop fetches its
predicate to the host every iteration, which makes it far more sensitive to host load).

Suites:
  conversion  pinned-host buffers to NumPy: np.array, DLPack plus copy, deletion, a TensorStore write
  faults      copies into fresh versus prefaulted memory, and TensorStore writes from copies versus views
  controls    an idle thread and a GIL-bound loop, beside the main candidates, at a longer step
"""

import argparse
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import tensorstore as ts
from jax.sharding import Mesh, NamedSharding, SingleDeviceSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint_tiers import HostMemorySnapshot

GIB = 1024**3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size-gib", type=float, default=16)
    parser.add_argument("--matmuls", type=int, default=100)
    parser.add_argument("--scratch", required=True, help="node-local directory for TensorStore writes")
    parser.add_argument("--suite", choices=("conversion", "faults", "controls"), required=True)
    args = parser.parse_args()

    devices = jax.devices()
    mesh = Mesh(np.array(devices), ("data",))
    sharding = NamedSharding(mesh, P("data", None))
    cols, arrays = 8192, 16
    rows = int(args.size_gib * GIB) // (arrays * len(devices) * cols * 4) * len(devices)
    shape = (rows, cols)

    @partial(jax.jit, out_shardings=sharding)
    def make(i):
        return jax.lax.broadcasted_iota(jnp.float32, shape, 0) + i

    state = [make(jnp.float32(i)) for i in range(arrays)]
    jax.block_until_ready(state)
    shards = [s for a in state for s in a.addressable_shards]
    total = sum(s.data.nbytes for s in shards) / GIB

    x = jax.device_put(jnp.ones((8192 * len(devices), 8192), jnp.bfloat16) * 0.01, sharding)
    w = jax.device_put(jnp.eye(8192, dtype=jnp.bfloat16) * 0.5, NamedSharding(mesh, P()))

    @jax.jit
    def step_static(x, w):
        return jnp.mean(jax.lax.fori_loop(0, args.matmuls, lambda _, y: jnp.tanh(y @ w), x).astype(jnp.float32))

    @jax.jit
    def step_dynamic(x, w, n):
        return jnp.mean(jax.lax.fori_loop(0, n, lambda _, y: jnp.tanh(y @ w), x).astype(jnp.float32))

    n = jnp.int32(args.matmuls)
    variants = {"static": lambda: step_static(x, w), "dynamic": lambda: step_dynamic(x, w, n)}
    for fn in variants.values():
        fn().block_until_ready()

    def step_times(fn, stop):
        out = []
        while not stop():
            t = time.perf_counter()
            fn().block_until_ready()
            out.append(time.perf_counter() - t)
        return out

    base = {}
    for name, fn in variants.items():
        end = time.perf_counter() + 4
        base[name] = float(np.median(step_times(fn, lambda: time.perf_counter() > end)))
    print(
        f"{total:.1f} GiB in {len(shards)} shards; step alone: static {base['static']:.3f}s dynamic {base['dynamic']:.3f}s",
        flush=True,
    )

    def to_pinned():
        out = [jax.device_put(s.data, SingleDeviceSharding(s.data.device, memory_kind="pinned_host")) for s in shards]
        jax.block_until_ready(out)
        return out

    probe = to_pinned()[:1]
    try:
        print("pinned dlpack device:", probe[0].__dlpack_device__(), flush=True)
        view = np.from_dlpack(probe[0])
        print(
            "np.from_dlpack ok:",
            view.shape,
            view.dtype,
            "matches",
            bool(np.array_equal(view[:4], np.asarray(shards[0].data[:4]))),
            flush=True,
        )
        del view
    except Exception as error:
        print("np.from_dlpack FAILED:", type(error).__name__, str(error)[:300], flush=True)
    del probe

    def pinned_alloc(_):
        to_pinned()

    def np_array_copy(bufs):
        for b in bufs:
            np.array(b, copy=True)

    def np_array_copy_threads(bufs):
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda b: np.array(b, copy=True), bufs))

    def dlpack_copy(bufs):
        for b in bufs:
            np.array(np.from_dlpack(b), copy=True)

    def dlpack_copy_threads(bufs):
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda b: np.array(np.from_dlpack(b), copy=True), bufs))

    def delete_pinned(bufs):
        for b in bufs:
            b.delete()

    host = [np.ones(s.data.shape, np.float32) for s in shards]

    def cpu_memcpy_threads(_):
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda a: a.copy(), host))

    def ts_write(_):
        path = os.path.join(args.scratch, "ts")
        shutil.rmtree(path, ignore_errors=True)
        context = ts.Context({"data_copy_concurrency": {"limit": 16}, "file_io_concurrency": {"limit": 64}})
        store = ts.open(
            {
                "driver": "zarr3",
                "kvstore": {"driver": "ocdbt", "base": f"file://{path}"},
                "metadata": {
                    "shape": [len(host), *host[0].shape],
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, *host[0].shape]}},
                    "data_type": "float32",
                },
                "create": True,
                "delete_existing": True,
            },
            context=context,
        ).result()
        futures = [store[i].write(a) for i, a in enumerate(host)]
        for f in futures:
            f.result()
        shutil.rmtree(path, ignore_errors=True)

    def memcpy_fresh(threads):
        def run(_):
            with ThreadPoolExecutor(threads) as pool:
                list(pool.map(lambda a: a.copy(), host))

        return run

    prefaulted = [np.empty_like(a) for a in host]
    for a in prefaulted:
        a.fill(0)

    def memcpy_prefaulted(_):
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda pair: np.copyto(pair[0], pair[1]), zip(prefaulted, host)))

    def ts_write_from(sources_of, copy_limit):
        def run(bufs):
            path = os.path.join(args.scratch, "ts")
            shutil.rmtree(path, ignore_errors=True)
            sources = sources_of(bufs)
            context = ts.Context(
                {"data_copy_concurrency": {"limit": copy_limit}, "file_io_concurrency": {"limit": 64}}
            )
            store = ts.open(
                {
                    "driver": "zarr3",
                    "kvstore": {"driver": "ocdbt", "base": f"file://{path}"},
                    "metadata": {
                        "shape": [len(sources), *sources[0].shape],
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, *sources[0].shape]}},
                        "data_type": "float32",
                    },
                    "create": True,
                    "delete_existing": True,
                },
                context=context,
            ).result()
            futures = [store[i].write(a) for i, a in enumerate(sources)]
            for f in futures:
                f.result()
            shutil.rmtree(path, ignore_errors=True)

        return run

    def levanter_views(bufs):
        views = []
        for buf in bufs:
            snapshot = HostMemorySnapshot()
            snapshot.put(buf)
            views.append(snapshot.take())
        return views

    def copies(bufs):
        return [np.array(b, copy=True) for b in bufs]

    def sleeping_thread(_):
        time.sleep(8)

    def python_busy_loop(_):
        end = time.perf_counter() + 8
        while time.perf_counter() < end:
            sum(range(1000))

    with (
        open("/sys/kernel/mm/transparent_hugepage/enabled") as f,
        open("/sys/kernel/mm/transparent_hugepage/defrag") as g,
    ):
        print("THP enabled:", f.read().strip(), "| defrag:", g.read().strip(), flush=True)

    # (label, activity, needs pinned buffers, NumPy madvise(MADV_HUGEPAGE) on its own allocations)
    if args.suite == "conversion":
        activities = [
            ("pinned alloc (device_put)", pinned_alloc, False, True),
            ("np.array(pinned) serial", np_array_copy, True, True),
            ("np.array(pinned) 16 threads", np_array_copy_threads, True, True),
            ("from_dlpack+copy serial", dlpack_copy, True, True),
            ("from_dlpack+copy 16 threads", dlpack_copy_threads, True, True),
            ("delete pinned", delete_pinned, True, True),
            ("cpu memcpy 16 threads", cpu_memcpy_threads, False, True),
            ("tensorstore write", ts_write, False, True),
        ]
    elif args.suite == "faults":
        activities = []
        for hugepages in (True, False):
            activities += [
                ("memcpy fresh 1 thread", memcpy_fresh(1), False, hugepages),
                ("memcpy fresh 16 threads", memcpy_fresh(16), False, hugepages),
                ("memcpy prefaulted 16 threads", memcpy_prefaulted, False, hugepages),
                ("ts write from np.array(pinned)", ts_write_from(copies, 16), True, hugepages),
                ("ts write from levanter view", ts_write_from(levanter_views, 16), True, hugepages),
            ]
    else:
        activities = [
            ("idle sleeping thread", sleeping_thread, False, True),
            ("python GIL busy loop", python_busy_loop, False, True),
            ("ts write from np.array(pinned)", ts_write_from(copies, 16), True, True),
            ("ts write from levanter view", ts_write_from(levanter_views, 16), True, True),
        ]
    if args.suite != "conversion":
        variants.pop("dynamic")
    # "alone" times the activity with the GPUs idle.
    variants = {"alone": None, **variants}
    for label, fn, needs_pinned, hugepages in activities:
        np._core.multiarray._set_madvise_hugepage(hugepages)
        label = f"{label} [{'THP' if hugepages else 'noTHP'}]"
        for variant, step in variants.items():
            bufs = to_pinned() if needs_pinned else None
            done = threading.Event()
            result = {}

            def run():
                t = time.perf_counter()
                try:
                    fn(bufs)
                except Exception as error:
                    result["error"] = f"{type(error).__name__}: {str(error)[:200]}"
                result["t"] = time.perf_counter() - t
                done.set()

            th = threading.Thread(target=run)
            th.start()
            during = [] if step is None else step_times(step, done.is_set)
            th.join()
            del bufs
            if "error" in result:
                print(f"{label:40s} {variant:7s} FAILED {result['error']}", flush=True)
                continue
            line = f"{label:40s} {variant:7s} took {result['t']:6.2f}s ({total / result['t']:6.1f} GiB/s)"
            if step is not None:
                med = float(np.median(during)) if during else float("nan")
                line += f" | step median {med:.3f}s = {med / base[variant]:.2f}x over {len(during)} steps"
            print(line, flush=True)


if __name__ == "__main__":
    main()
