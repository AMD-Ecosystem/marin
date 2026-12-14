# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""C1: where the reference quality step's CPU goes on a CPU node.

R0 (Vultr job 58899) spent 21.9k of 51k CPU-s in the quality step; sc2-stackoverflow scored 31 docs/CPU-s on 64
busy cores, against upstream's ~1,170 (score.py docstring, laptop CPU, separate 2-CPU workers). Under ``LocalClient``
zephyr workers are threads of the driver, so R0 scored every shard of a source in one process with concurrent JAX CPU
calls. This module measures, on the same tokenize + normalize shards and model dir:

- ``stage``: the step's own pipeline (``score.py`` functions) under the default ``LocalClient``; ``--runner inline`` is
  how R0 ran it, ``--runner subprocess`` scores each shard in its own process, ``pinned1``/``pinned2`` also pin it
  to 1 or 2 CPUs of one L3 domain (:mod:`.core_pinning`). ``XLA_FLAGS`` from the environment reaches the children.
- ``forward``: one process scoring preloaded bme windows with ``PooledScorer.score_windows``; vary ``--batch`` and
  restrict cores with ``taskset`` to get the per-core rate. ``--docs`` and ``--skip`` take a slice so several
  processes can split the shards.

Every mode prints one JSON line: docs, windows, real and padded tokens, wall and process CPU seconds (all threads),
rates. Times are in seconds.

    python -m experiments.amd.datakit_smoke.quality_bench stage --tok DIR --norm DIR --model DIR --out DIR
    taskset -c 0 python -m experiments.amd.datakit_smoke.quality_bench forward --tok DIR --norm DIR --model DIR
"""

import argparse
import functools
import glob
import json
import os
import resource
import time

import numpy as np
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.runners import InlineRunner, SubprocessRunner

from experiments.amd.datakit_smoke.core_pinning import PinnedSubprocessRunner
from experiments.datakit.cluster.quality.fast_transformer.artifact import MODEL_CALIB
from experiments.datakit.cluster.quality.fast_transformer.score import (
    BATCH_SIZE,
    WORKER_RESOURCES,
    _load_documents,
    _make_scored_writer,
    _predict_batch,
)
from experiments.datakit.cluster.quality.fast_transformer.scorer import load_pooled_scorer

MAX_TOKENS = 512
SOURCE = "sc2-stackoverflow"
RUNNERS = {
    "inline": InlineRunner,
    "subprocess": SubprocessRunner,
    "pinned1": functools.partial(PinnedSubprocessRunner, cpus=1),
    "pinned2": functools.partial(PinnedSubprocessRunner, cpus=2),
}


def cpu_time() -> float:
    """CPU seconds of this process (all threads) and its reaped children."""
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def shard_paths(tok_dir: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(tok_dir, "train", "*.parquet")))
    if not files:
        raise SystemExit(f"no tokenize shards under {tok_dir}/train")
    return files


def report(
    mode: str, args: argparse.Namespace, docs: int, windows: list[np.ndarray] | None, wall: float, cpu: float, **extra
) -> None:
    out = {"mode": mode, "docs": docs, "wall": round(wall, 2), "cpu": round(cpu, 2), "cores": round(cpu / wall, 1)}
    if windows is not None:
        real = int(sum(len(w) for w in windows))
        out.update(
            windows=len(windows),
            real_tokens=real,
            pad_share=round(1 - real / (len(windows) * MAX_TOKENS), 3),
            windows_per_cpu=round(len(windows) / cpu, 1),
        )
    out.update(docs_per_cpu=round(docs / cpu, 1), docs_per_wall=round(docs / wall, 1))
    out.update({k: v for k, v in vars(args).items() if k != "func"})
    out.update(extra)
    print(json.dumps(out), flush=True)


def run_stage(args: argparse.Namespace) -> None:
    """The quality step's pipeline as score_normalized builds it: InlineRunner under the default client."""
    files = shard_paths(args.tok)
    start_wall, start_cpu = time.perf_counter(), cpu_time()
    pipeline = (
        Dataset.from_list(files)
        .flat_map(functools.partial(_load_documents, text_dir=args.norm, max_tokens=MAX_TOKENS))
        .window(BATCH_SIZE)
        .flat_map(functools.partial(_predict_batch, source=SOURCE, model_dir=args.model, calib_file=MODEL_CALIB))
        .map_shard(_make_scored_writer(args.out))
    )
    ctx = ZephyrContext(
        name="ft-quality-bench",
        resources=WORKER_RESOURCES,
        max_workers=args.max_workers,
        stage_runner_factory=RUNNERS[args.runner],
    )
    counters = dict(ctx.execute(pipeline).counters)
    wall, cpu = time.perf_counter() - start_wall, cpu_time() - start_cpu
    docs = int(sum(v for k, v in counters.items() if "ft_quality/scored" in str(k)))
    report("stage", args, docs, None, wall, cpu, files=len(files))


def load_windows(args: argparse.Namespace) -> tuple[int, list[np.ndarray]]:
    """bme windows of documents ``skip .. skip+docs`` across the shards, in shard order."""
    docs, skipped, windows = 0, 0, []
    for path in shard_paths(args.tok):
        for record in _load_documents(path, text_dir=args.norm, max_tokens=MAX_TOKENS):
            if skipped < args.skip:
                skipped += 1
                continue
            windows.extend(record["windows"])
            docs += 1
            if args.docs and docs >= args.docs:
                return docs, windows
    return docs, windows


def run_forward(args: argparse.Namespace) -> None:
    """Score preloaded windows in this process: the forward pass alone, no I/O."""
    docs, windows = load_windows(args)
    scorer = load_pooled_scorer(args.model)
    scorer.score_windows(windows[: args.batch], batch_size=args.batch)  # compile outside the timing
    start_wall, start_cpu = time.perf_counter(), cpu_time()
    scores = scorer.score_windows(windows, batch_size=args.batch)
    wall, cpu = time.perf_counter() - start_wall, cpu_time() - start_cpu
    report(
        "forward", args, docs, windows, wall, cpu, score_sum=float(np.sum(scores)), affinity=len(os.sched_getaffinity(0))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    for name, func in (("stage", run_stage), ("forward", run_forward)):
        mode = sub.add_parser(name)
        mode.set_defaults(func=func)
        mode.add_argument("--tok", required=True, help="tokenize step dir (holds train/*.parquet)")
        mode.add_argument("--norm", required=True, help="normalize step outputs/main dir")
        mode.add_argument("--model", required=True, help="quality model dir")
        mode.add_argument("--tag", default="")
    sub.choices["stage"].add_argument("--out", required=True)
    sub.choices["stage"].add_argument("--max-workers", type=int, default=240)
    sub.choices["stage"].add_argument("--runner", choices=sorted(RUNNERS), default="inline")
    forward = sub.choices["forward"]
    forward.add_argument("--batch", type=int, default=64)
    forward.add_argument("--docs", type=int, default=0, help="0 = all")
    forward.add_argument("--skip", type=int, default=0)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
