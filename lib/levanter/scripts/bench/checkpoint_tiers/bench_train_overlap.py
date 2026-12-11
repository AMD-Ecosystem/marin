# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Training-loop benchmark: how much of a checkpoint save's I/O do the snapshot tiers hide?

Every mode runs the same synthetic training loop on every GPU: a bf16 matmul chain standing in for
the forward and backward pass, then an elementwise update of a float32 state that the step donates,
as an optimizer step does. Every ``--interval`` steps the loop saves that state with
``tree_serialize_leaves_tensorstore`` and keeps training while the save drains. The last interval
has no save, so every drain overlaps training inside the timed wall.

Modes (``share`` is this node's part of the state):
  none       no checkpoint; the step-time and wall-time baseline
  direct     host budget ``--budget-gib``, no local disk: the save blocks until all but the budget is stored
  disk       host budget ``--budget-gib`` plus local disk: the overflow goes to NVMe, then drains
  host_disk  host budget share/2 plus local disk
  host       host budget above the share: the save only copies to host memory

Reported per mode, as the max across processes:
  step_idle   median step with no save draining; step_drain  median step while one drains
  stall       time a save blocks training; ``waits`` is the part spent on the previous save's drain
  drain       time from the save returning until this process's commits finish
  overhead    wall time, including the final drain, minus the first ``none`` run's wall time
  masked      1 - overhead / sum(stall + drain): the share of checkpoint I/O hidden behind training
  peak_rss    peak resident set of the process, sampled every 50 ms, and its rise during the mode
Modes may repeat in ``--modes``; each run gets its own directory and result. The last checkpoint
of every run is restored and compared to the saved state with exact uint32 checksums. On several
nodes the step's all-reduce makes every node wait for the slowest one's save, so step times there
include stall skew across nodes; the wall overhead does not depend on it.
"""

import argparse
import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from functools import partial

import jax
import jax.experimental.array_serialization.serialization as array_ser
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.tensorstore_serialization import (
    TensorStoreWriteConfig,
    tree_deserialize_leaves_tensorstore,
    tree_serialize_leaves_tensorstore,
)
from levanter.utils import jax_utils

GIB = 1024**3
ARRAYS = 16
COLS = 8192
HIDDEN = 8192
ROWS_PER_DEVICE_BATCH = 8192
COMMIT_TIMEOUT = 60 * 30
MODES = ("none", "direct", "disk", "host_disk", "host")


def git_revision() -> str:
    directory = os.path.dirname(os.path.abspath(__file__))
    return subprocess.check_output(["git", "-C", directory, "rev-parse", "--short", "HEAD"], text=True).strip()


def gather_max(value: float) -> float:
    """The max across processes, ignoring the NaNs of processes that have no value."""
    values = multihost_utils.process_allgather(np.array([value], dtype=np.float64))
    return float("nan") if np.all(np.isnan(values)) else float(np.nanmax(values))


def gather_list_max(values: list[float]) -> list[float]:
    if not values:
        return []
    return [float(v) for v in np.max(multihost_utils.process_allgather(np.array(values, dtype=np.float64)), axis=0)]


def rss_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("no VmRSS in /proc/self/status")


class PeakRss:
    """Samples this process's resident set every 50 ms; ``peak`` is the max since ``reset``."""

    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def reset(self) -> int:
        self.peak = rss_bytes()
        return self.peak

    def _run(self):
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, rss_bytes())

    def close(self):
        self._stop.set()
        self._thread.join()


class Drains:
    """Counts saves still draining, so a step knows whether it overlapped one."""

    def __init__(self):
        self._lock = threading.Lock()
        self._outstanding = 0
        self._idle = threading.Condition(self._lock)

    def start(self):
        with self._lock:
            self._outstanding += 1

    def finish(self):
        with self._lock:
            self._outstanding -= 1
            self._idle.notify_all()

    def active(self) -> bool:
        with self._lock:
            return self._outstanding > 0

    def wait_idle(self):
        with self._lock:
            self._idle.wait_for(lambda: self._outstanding == 0)


class SaveLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.placed: list[str] = []
        self.placed_at: list[float] = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("Checkpoint snapshot placed"):
            self.placed.append(message)
            self.placed_at.append(time.perf_counter())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="shared checkpoint root (NFS)")
    parser.add_argument("--spill-dir", required=True, help="node-local directory for the disk tier")
    parser.add_argument("--size-gib", type=float, required=True, help="total state size across all nodes")
    parser.add_argument("--budget-gib", type=float, default=8)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--interval", type=int, default=40)
    parser.add_argument("--step-seconds", type=float, default=1.0, help="target compute time per step")
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    # JAX's Slurm detection binds one GPU per process; this runs one process per node.
    jax.distributed.initialize(local_device_ids=list(range(args.gpus_per_node)))
    logging.basicConfig(level=logging.WARNING)
    save_log = SaveLog()
    serialization_logger = logging.getLogger("levanter.tensorstore_serialization")
    serialization_logger.addHandler(save_log)
    serialization_logger.setLevel(logging.INFO)

    devices = jax.devices()
    mesh = Mesh(np.array(devices), ("data",))
    state_sharding = NamedSharding(mesh, P("data", None))
    batch_sharding = NamedSharding(mesh, P("data", None))
    replicated = NamedSharding(mesh, P())
    rows = int(args.size_gib * GIB) // (ARRAYS * len(devices) * COLS * 4) // 256 * 256
    shape = (rows * len(devices), COLS)
    total_bytes = ARRAYS * shape[0] * COLS * 4
    share_bytes = total_bytes // jax.process_count()
    is_main = jax.process_index() == 0

    @partial(jax.jit, out_shardings=state_sharding)
    def init_array(i):
        row = jax.lax.broadcasted_iota(jnp.float32, shape, 0)
        col = jax.lax.broadcasted_iota(jnp.float32, shape, 1)
        return row * 1e-3 + col * 1e-6 + i

    # A compile-time trip count, like a scan over layers: XLA runs the loop without host round trips.
    @partial(jax.jit, donate_argnums=(0,), static_argnums=(3,))
    def train_step(state, x, w, n):
        y = jax.lax.fori_loop(0, n, lambda _, y: jnp.tanh(y @ w), x)
        signal = jnp.mean(y.astype(jnp.float32))
        new_state = {k: v * 0.999 + signal * 1e-6 for k, v in state.items()}
        return new_state, signal

    # Wrapping uint32 sums are exact in any reduction order, so the check is bitwise across nodes.
    # The position-weighted sum also catches rows or shards written to the wrong place.
    @jax.jit
    def checksums(state):
        row = jax.lax.broadcasted_iota(jnp.uint32, shape, 0)
        col = jax.lax.broadcasted_iota(jnp.uint32, shape, 1)
        weights = (row * jnp.uint32(COLS) + col) * jnp.uint32(2) + jnp.uint32(1)
        bits = {k: jax.lax.bitcast_convert_type(state[k], jnp.uint32) for k in sorted(state)}
        return jnp.stack(
            [jnp.sum(b, dtype=jnp.uint32) for b in bits.values()]
            + [jnp.sum(b * weights, dtype=jnp.uint32) for b in bits.values()]
        )

    x = jax.device_put(jnp.ones((ROWS_PER_DEVICE_BATCH * len(devices), HIDDEN), jnp.bfloat16) * 0.01, batch_sharding)
    w = jax.device_put(jnp.eye(HIDDEN, dtype=jnp.bfloat16) * 0.5, replicated)

    def fresh_state():
        state = {f"w{i}": init_array(jnp.float32(i)) for i in range(ARRAYS)}
        jax.block_until_ready(state)
        return state

    # Calibrate the matmul count to the target step time.
    state = fresh_state()
    probe = 50
    state, s = train_step(state, x, w, probe)
    s.block_until_ready()
    started = time.perf_counter()
    state, s = train_step(state, x, w, probe)
    s.block_until_ready()
    per_matmul = (time.perf_counter() - started) / probe
    matmuls = int(gather_max(max(1, round(args.step_seconds / per_matmul))))
    del state

    env = {
        "host": socket.gethostname(),
        "processes": jax.process_count(),
        "devices": len(devices),
        "platform": devices[0].platform,
        "size_gib": total_bytes / GIB,
        "share_gib": share_bytes / GIB,
        "budget_gib": args.budget_gib,
        "interval": args.interval,
        "steps": args.steps,
        "matmuls_per_step": matmuls,
        "git": git_revision(),
    }
    if is_main:
        print("ENV", json.dumps(env), flush=True)

    os.makedirs(args.spill_dir, exist_ok=True)
    manager = array_ser.GlobalAsyncCheckpointManager(timeout_secs=COMMIT_TIMEOUT)
    budget = int(args.budget_gib * GIB)
    configs = {
        "direct": TensorStoreWriteConfig(file_io_locking="lockfile", max_staged_host_bytes=budget),
        "disk": TensorStoreWriteConfig(
            file_io_locking="lockfile", max_staged_host_bytes=budget, local_spill_path=args.spill_dir
        ),
        "host_disk": TensorStoreWriteConfig(
            file_io_locking="lockfile", max_staged_host_bytes=share_bytes // 2, local_spill_path=args.spill_dir
        ),
        "host": TensorStoreWriteConfig(file_io_locking="lockfile", max_staged_host_bytes=share_bytes + GIB),
    }
    n = matmuls
    results = {}
    baseline = None
    peak_rss = PeakRss()

    for index, mode in enumerate(args.modes):
        label = f"{index:02d}-{mode}"
        state = fresh_state()
        # Compile and warm the step and the checksum outside the timed loop.
        state, s = train_step(state, x, w, n)
        s.block_until_ready()
        checksums(state).block_until_ready()
        checksum_seconds = 0.0
        mode_root = os.path.join(args.root, label)
        save_log.placed.clear()
        active_drains = Drains()
        step_times, step_draining, stalls, drains, waits, after_placement = [], [], [], [], [], []
        drained_at_step: list[int] = []
        save_log.placed_at.clear()
        saved_sums = None
        last_path = None
        jax_utils.barrier_sync()
        rss_at_start = peak_rss.reset()
        wall_started = time.perf_counter()
        for step in range(1, args.steps + 1):
            draining = active_drains.active()
            started = time.perf_counter()
            state, s = train_step(state, x, w, n)
            s.block_until_ready()
            step_times.append(time.perf_counter() - started)
            step_draining.append(draining or active_drains.active())
            # No save in the last interval, so every drain overlaps training inside the timed wall.
            if mode != "none" and step % args.interval == 0 and step + args.interval <= args.steps:
                last_path = os.path.join(mode_root, f"step-{step}")
                started = time.perf_counter()
                saved_sums = np.asarray(checksums(state))
                checksum_seconds += time.perf_counter() - started
                returned_at: list[float | None] = [None]

                def finished(_status, returned_at=returned_at):
                    # A drain that finishes before the save returns took no time after it.
                    drains.append(0.0 if returned_at[0] is None else time.perf_counter() - returned_at[0])
                    drained_at_step.append(len(step_times))
                    active_drains.finish()

                started = time.perf_counter()
                # The save waits for the previous one anyway; timing it here splits the stall.
                manager.wait_until_finished()
                waits.append(time.perf_counter() - started)
                active_drains.start()
                placed_before = len(save_log.placed_at)
                with jax.set_mesh(mesh):
                    tree_serialize_leaves_tensorstore(
                        last_path, state, manager, write_config=configs[mode], on_local_commit=finished
                    )
                returned_at[0] = time.perf_counter()
                stalls.append(returned_at[0] - started)
                if len(save_log.placed_at) > placed_before:
                    after_placement.append(returned_at[0] - save_log.placed_at[-1])
        loop_ended = time.perf_counter()
        manager.wait_until_finished()
        active_drains.wait_idle()
        final_wait = time.perf_counter() - loop_ended
        # The verification checksum is the benchmark's work, not the checkpoint's.
        wall = time.perf_counter() - wall_started - checksum_seconds
        rss_peak_delta = peak_rss.peak - rss_at_start

        verified = None
        if last_path is not None:
            template = {k: jax.ShapeDtypeStruct(shape, jnp.float32, sharding=state_sharding) for k in state}
            del state
            with jax.set_mesh(mesh):
                restored = tree_deserialize_leaves_tensorstore(last_path, template)
            restored_sums = np.asarray(checksums(restored))
            verified = bool(np.array_equal(restored_sums, saved_sums))
            if not verified:
                names = sorted(restored) * 2
                bad = [names[i] for i in np.flatnonzero(restored_sums != saved_sums)]
                print(f"VERIFY FAILED process {jax.process_index()} {mode}: mismatched {bad}", flush=True)
            del restored
            verified = gather_max(0.0 if verified else 1.0) == 0.0
        else:
            del state

        idle = [t for t, d in zip(step_times, step_draining) if not d]
        busy = [t for t, d in zip(step_times, step_draining) if d]
        record = {
            "mode": mode,
            "run": index,
            **env,
            "wall": gather_max(wall),
            "step_total": gather_max(sum(step_times)),
            # Steps over twice the median, as (1-based step, seconds), on this process.
            "slow_steps": [
                (i + 1, round(t, 3)) for i, t in enumerate(step_times) if t > 2 * float(np.median(step_times))
            ],
            "drained_at_step": drained_at_step,
            "final_wait": gather_max(final_wait),
            "checksum_seconds": gather_max(checksum_seconds),
            "step_idle_median": gather_max(float(np.median(idle)) if idle else float("nan")),
            "step_drain_median": gather_max(float(np.median(busy)) if busy else float("nan")),
            "steps_while_draining": int(gather_max(len(busy))),
            "stalls": gather_list_max(stalls),
            "drains": gather_list_max(drains),
            "waits": gather_list_max(waits),
            "after_placement": gather_list_max(after_placement),
            "placement_seconds": [float(m.rsplit(" in ", 1)[1].rstrip("s")) for m in save_log.placed],
            "peak_rss_gib": gather_max(peak_rss.peak / GIB),
            "peak_rss_delta_gib": gather_max(rss_peak_delta / GIB),
            "verified": verified,
            "placed": save_log.placed[-1] if save_log.placed else None,
        }
        if baseline is not None:
            io = sum(record["stalls"]) + sum(record["drains"])
            record["overhead"] = record["wall"] - baseline["wall"]
            record["masked"] = 1 - record["overhead"] / io if io else None
        record = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in record.items()}
        results[label] = record
        if mode == "none" and baseline is None:
            baseline = record
        jax_utils.barrier_sync()
        if is_main:
            print("RESULT", json.dumps(record), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(record) + "\n")
            shutil.rmtree(mode_root, ignore_errors=True)
        jax_utils.barrier_sync()

    if is_main and baseline is not None:
        base = baseline["wall"]
        print(f"\nshare {share_bytes / GIB:.1f} GiB/node, {jax.process_count()} nodes, interval {args.interval} steps")
        print(
            f"{'run':13} {'step idle':>9} {'step drain':>10} {'stall med':>9} {'drain med':>9} "
            f"{'overhead':>9} {'masked':>7} {'rss+GiB':>7} ok   (wait med, place med)"
        )
        for label, r in results.items():
            io = sum(r["stalls"]) + sum(r["drains"])
            overhead = r["wall"] - base
            masked = 1 - overhead / io if io else float("nan")
            print(
                f"{label:13} {r['step_idle_median'] or float('nan'):9.3f} "
                f"{(r['step_drain_median'] or float('nan')):10.3f} "
                f"{(np.median(r['stalls']) if r['stalls'] else 0):9.1f} "
                f"{(np.median(r['drains']) if r['drains'] else 0):9.1f} "
                f"{overhead:9.1f} {masked:7.1%} {r['peak_rss_delta_gib']:7.1f} {r['verified']}"
                f"   ({np.median(r['waits']) if r['waits'] else 0:.1f}, "
                f"{np.median(r['placement_seconds']) if r['placement_seconds'] else 0:.1f})"
            )
    jax_utils.barrier_sync()
    # Shutting down together keeps process 0's coordination service up until every process is done with
    # it. The GPU plugin still polls that service for dead peers until the process exits, so each process
    # then logs a cancelled and a refused WatchTasks call; both are harmless.
    jax.distributed.shutdown()


if __name__ == "__main__":
    main()
