# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-stage cost capture for the datakit smoke driver.

Three JSONL files under ``<out>/metrics/``, appended by every attempt (each line carries the attempt id):

- ``steps.jsonl``: one line per step the runner executed (``marin.execution.step_runner.run_step`` is wrapped): wall
  time, CPU seconds of the job's cgroup (driver threads and every child), the driver's own CPU and peak RSS for the
  step (``VmHWM`` is reset at step start), cgroup memory, node-local scratch use, status, and after the step the
  output's parquet rows and uncompressed bytes (footers), its size on disk and the counters of its ``.artifact.json``.
- ``tasks.jsonl``: one line per shard subprocess (``task_probe``): step, stage, shard, wall, CPU, peak RSS.
- ``samples.jsonl``: every ``sample_s`` seconds: cgroup CPU and memory, driver RSS, scratch and /dev/shm use, load.

Steps run one at a time (``max_concurrent`` 1), so cgroup deltas belong to one step.
"""

import contextlib
import functools
import json
import logging
import os
import shutil
import signal
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from marin.execution import step_runner
from marin.execution.step_spec import StepSpec
from zephyr import context as zephyr_context
from zephyr.runners import SubprocessRunner

from experiments.amd.datakit_smoke.core_pinning import EMBED_CPUS_PER_SHARD, PinnedSubprocessRunner
from experiments.datakit.cluster.quality.fast_transformer import score as quality_score
from experiments.datakit.embeddings.luxical import pipeline as embed_pipeline

logger = logging.getLogger(__name__)

PROBE_MODULE = "experiments.amd.datakit_smoke.task_probe"
_SHARD_MODULE = "zephyr.shard_subprocess"


def _cgroup_dir() -> Path | None:
    with contextlib.suppress(OSError):
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                d = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                if (d / "cpu.stat").exists():
                    return d
    return None


def _read_int(path: Path) -> int | None:
    with contextlib.suppress(OSError, ValueError):
        return int(path.read_text().split()[0])
    return None


def _status_kb(field: str) -> int | None:
    with contextlib.suppress(OSError):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(f"{field}:"):
                return int(line.split()[1])
    return None


def _used_bytes(path: str) -> int | None:
    with contextlib.suppress(OSError):
        u = shutil.disk_usage(path)
        return u.used
    return None


def _du_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, f)).st_blocks * 512
    return total


def parquet_totals(path: str) -> dict[str, int]:
    """Rows, uncompressed bytes and files of every parquet file under ``path`` (footers only)."""
    rows = nbytes = files = 0
    for root, _dirs, names in os.walk(path):
        for name in names:
            if not name.endswith(".parquet"):
                continue
            with contextlib.suppress(Exception):
                md = pq.ParquetFile(os.path.join(root, name)).metadata
                rows += md.num_rows
                nbytes += sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
                files += 1
    return {"rows": rows, "bytes": nbytes, "files": files}


def _counters(obj: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "counters" and isinstance(v, dict):
                yield from ((ck, cv) for ck, cv in v.items() if isinstance(cv, int | float))
            else:
                yield from _counters(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _counters(v)


def artifact_counters(output_path: str) -> dict[str, float]:
    """Every ``counters`` mapping in the step's ``.artifact.json``, merged (first value of a name wins)."""
    record = Path(output_path) / ".artifact.json"
    if not record.exists():
        return {}
    out: dict[str, float] = {}
    for k, v in _counters(json.loads(record.read_text())):
        out.setdefault(k, v)
    return out


class Recorder:
    """Writes the three metrics files of one attempt and keeps the name of the step that is running."""

    def __init__(self, metrics_dir: str, attempt: str, scratch: str, sample_s: float, step_wall_cap_s: float):
        self.dir = Path(metrics_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.attempt = attempt
        self.scratch = scratch
        self.sample_s = sample_s
        self.step_wall_cap_s = step_wall_cap_s
        self.cgroup = _cgroup_dir()
        self.current_step = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sampler: threading.Thread | None = None
        self.task_log = str(self.dir / "tasks.jsonl")

    def write(self, name: str, record: dict) -> None:
        line = json.dumps({"attempt": self.attempt, **record}, default=str)
        with self._lock, open(self.dir / name, "a") as fh:
            fh.write(line + "\n")

    def snapshot(self) -> dict[str, Any]:
        usage = os.times()
        snap: dict[str, Any] = {
            "t": time.time(),
            "driver_cpu": usage.user + usage.system,
            "children_cpu": usage.children_user + usage.children_system,
            "driver_rss_kb": _status_kb("VmRSS"),
            "driver_hwm_kb": _status_kb("VmHWM"),
            "scratch_used": _used_bytes(self.scratch),
            "shm_used": _used_bytes("/dev/shm"),
            "load1": os.getloadavg()[0],
        }
        if self.cgroup is not None:
            for line in (self.cgroup / "cpu.stat").read_text().splitlines():
                if line.startswith("usage_usec "):
                    snap["cgroup_cpu"] = int(line.split()[1]) / 1e6
            snap["cgroup_mem"] = _read_int(self.cgroup / "memory.current")
            snap["cgroup_mem_peak"] = _read_int(self.cgroup / "memory.peak")
        return snap

    def start_sampler(self) -> None:
        def loop() -> None:
            while not self._stop.wait(self.sample_s):
                self.write("samples.jsonl", {"event": "sample", "step": self.current_step, **self.snapshot()})

        self._sampler = threading.Thread(target=loop, name="smoke-sampler", daemon=True)
        self._sampler.start()

    def stop_sampler(self) -> None:
        self._stop.set()

    def wrap_run_step(self, original: Callable[[StepSpec], None]) -> Callable[[StepSpec], None]:
        """``run_step`` that records each executed step; a step over the wall cap ends the whole run."""

        def run_step(step: StepSpec) -> None:
            if step.read_only:
                return original(step)
            name = step.name_with_hash
            self.current_step = name
            with contextlib.suppress(OSError):
                Path("/proc/self/clear_refs").write_text("5")  # reset VmHWM: the step's own driver peak
            before = self.snapshot()
            peak_scratch = before["scratch_used"]
            timer = threading.Timer(self.step_wall_cap_s, self._over_cap, args=(name,))
            timer.daemon = True
            timer.start()
            status, error = "ok", None
            try:
                original(step)
            except BaseException as e:
                status, error = "failed", f"{type(e).__name__}: {e}"[:2000]
                raise
            finally:
                timer.cancel()
                after = self.snapshot()
                rec: dict[str, Any] = {
                    "event": "step",
                    "step": name,
                    "name": step.name,
                    "output_path": step.output_path,
                    "status": status,
                    "error": error,
                    "start": before["t"],
                    "wall": after["t"] - before["t"],
                    "driver_cpu": after["driver_cpu"] - before["driver_cpu"],
                    "children_cpu": after["children_cpu"] - before["children_cpu"],
                    "driver_hwm_kb": after["driver_hwm_kb"],
                    "scratch_before": before["scratch_used"],
                    "scratch_after": after["scratch_used"],
                    "scratch_peak_sampled": max(peak_scratch or 0, after["scratch_used"] or 0),
                    "load1_end": after["load1"],
                }
                if "cgroup_cpu" in before and "cgroup_cpu" in after:
                    rec["cgroup_cpu"] = after["cgroup_cpu"] - before["cgroup_cpu"]
                    rec["cgroup_mem_end"] = after.get("cgroup_mem")
                    rec["cgroup_mem_peak_job"] = after.get("cgroup_mem_peak")
                if status == "ok":
                    t = time.time()
                    rec["output"] = parquet_totals(step.output_path)
                    rec["output"]["du_bytes"] = _du_bytes(step.output_path)
                    rec["counters"] = artifact_counters(step.output_path)
                    rec["inspect_s"] = time.time() - t
                self.write("steps.jsonl", rec)
                self.current_step = ""

        return run_step

    def _over_cap(self, name: str) -> None:
        self.write("steps.jsonl", {"event": "wall_cap", "step": name, "cap_s": self.step_wall_cap_s, "t": time.time()})
        logger.error("step %s ran over the %.0f s wall cap; stopping the run", name, self.step_wall_cap_s)
        os.killpg(os.getpgid(0), signal.SIGTERM)


def patch_step_runner(recorder: Recorder) -> None:
    step_runner.run_step = recorder.wrap_run_step(step_runner.run_step)


def patch_default_runner_to_subprocess() -> None:
    """Stages that leave the runner unset get ``SubprocessRunner`` instead of ``LocalClient``'s ``InlineRunner``.

    Explicit ``InlineRunner`` stages (assign, centroid sample) keep their per-process model caches.
    """
    zephyr_context._default_stage_runner_factory_for = lambda client: SubprocessRunner


def patch_quality_runner_to_pinned() -> None:
    """The quality step scores each shard in its own CPU-pinned process, not in the driver (:mod:`.core_pinning`)."""
    quality_score.InlineRunner = PinnedSubprocessRunner


def patch_embed_runner_to_pinned() -> None:
    """The embed step embeds each shard in its own process pinned to one L3 domain (:mod:`.core_pinning`)."""
    embed_pipeline.InlineRunner = functools.partial(PinnedSubprocessRunner, cpus=EMBED_CPUS_PER_SHARD)


def patch_subprocess_runner(recorder: Recorder) -> None:
    """Shard children run through ``task_probe`` and get ``RAYON_NUM_THREADS`` from the task's CPU request.

    A runner that set ``RAYON_NUM_THREADS`` itself (a pinned one) keeps its value.
    """
    original_execute = SubprocessRunner.execute
    original_child = SubprocessRunner._child_returncode

    def execute(self, task, chunk_prefix, execution_id):
        self._smoke_task = task
        return original_execute(self, task, chunk_prefix, execution_id)

    def child_returncode(self, command, child_env, execution_id, stage_name):
        task = getattr(self, "_smoke_task", None)
        threads = max(1, round(task.cost.cpu)) if task is not None and task.cost.cpu else 1
        threads = int(child_env.get("RAYON_NUM_THREADS", threads))
        child_env = {
            **child_env,
            "RAYON_NUM_THREADS": str(threads),
            "TOKENIZERS_PARALLELISM": "true" if threads > 1 else "false",
            "SMOKE_TASK_LOG": recorder.task_log,
            "SMOKE_STEP": recorder.current_step,
            "SMOKE_STAGE": stage_name,
            "SMOKE_SHARD": str(task.shard_idx if task is not None else -1),
        }
        command = [PROBE_MODULE if c == _SHARD_MODULE else c for c in command]
        return original_child(self, command, child_env, execution_id, stage_name)

    SubprocessRunner.execute = execute
    SubprocessRunner._child_returncode = child_returncode


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            out.append(json.loads(line))
    return out
