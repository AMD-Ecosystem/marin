# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""C4: where the Luxical embed step's CPU goes on a CPU node.

R0 (Vultr job 58899) spent 4.8k CPU-s in embed; sc2-stackoverflow embedded 241 docs/CPU-s on 49 busy cores. The
embedder (``luxical.embedder.Embedder``) runs three thread pools per call: the Rust tokenizer (rayon,
``RAYON_NUM_THREADS``), a ``multiprocessing.pool.ThreadPool(cpu_count())`` for the n-gram bag of words, and numba
``parallel=True`` kernels (``NUMBA_NUM_THREADS``) for TF-IDF and the sparse first layer; the dense layers are numpy
matmuls (OpenBLAS). Under ``LocalClient`` the step embeds every shard of a source in the driver process
(``InlineRunner``). This module measures, on R0's normalize shards and the pinned Luxical weights:

- ``stage``: the step's own pipeline (``pipeline.py`` functions) under the default ``LocalClient``; ``--runner inline``
  is how R0 ran it, ``subprocess`` embeds each shard in its own process, ``pinned1`` .. ``pinned8`` also pin
  it to that many CPUs of one L3 domain (:mod:`.core_pinning`). Thread env vars from the environment reach the
  children.
- ``forward``: one process embedding preloaded documents in ``--batch`` windows, timing each embedder phase; restrict
  cores with ``taskset`` to get the per-core rate.
- ``compare``: ids and int8 embeddings of two ``stage`` output directories.

Every mode prints one JSON line; times are in seconds.

    python -m experiments.amd.datakit_smoke.embed_bench stage --norm DIR --weights NPZ --out DIR --runner inline
    taskset -c 0,1 python -m experiments.amd.datakit_smoke.embed_bench forward --norm DIR --weights NPZ
    python -m experiments.amd.datakit_smoke.embed_bench compare DIR DIR
"""

import argparse
import functools
import glob
import json
import os
import resource
import time

import numpy as np
import pyarrow.parquet as pq
from luxical.embedder import Embedder
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.input_file import InputFileSpec
from zephyr.runners import InlineRunner, SubprocessRunner

from experiments.amd.datakit_smoke.core_pinning import PinnedSubprocessRunner
from experiments.datakit.embeddings.luxical.pipeline import (
    _EMBEDDING_SCHEMA,
    _LUXICAL_SHARED_KEY,
    DEFAULT_BATCH_SIZE,
    _embed_shard,
    _load_records_bounded,
)
from experiments.ferries.datakit_ferry import TIER1_SCALE

RUNNERS = {
    "inline": InlineRunner,
    "subprocess": SubprocessRunner,
    "pinned1": functools.partial(PinnedSubprocessRunner, cpus=1),
    "pinned2": functools.partial(PinnedSubprocessRunner, cpus=2),
    "pinned4": functools.partial(PinnedSubprocessRunner, cpus=4),
    "pinned8": functools.partial(PinnedSubprocessRunner, cpus=8),
}
THREAD_ENV = ("NUMBA_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")


def cpu_time() -> float:
    """CPU seconds of this process (all threads) and its reaped children."""
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def shard_paths(norm_dir: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(norm_dir, "**", "*.parquet"), recursive=True))
    if not files:
        raise SystemExit(f"no normalize shards under {norm_dir}")
    return files


def report(mode: str, args: argparse.Namespace, docs: int, wall: float, cpu: float, **extra) -> None:
    out = {"mode": mode, "docs": docs, "wall": round(wall, 2), "cpu": round(cpu, 2), "cores": round(cpu / wall, 1)}
    out.update(docs_per_cpu=round(docs / cpu, 1), docs_per_wall=round(docs / wall, 1))
    out.update({k: v for k, v in vars(args).items() if k != "func"})
    out.update(affinity=len(os.sched_getaffinity(0)), env={k: os.environ[k] for k in THREAD_ENV if k in os.environ})
    out.update(extra)
    print(json.dumps(out), flush=True)


def run_stage(args: argparse.Namespace) -> None:
    """The embed step's pipeline as ``embed_source`` builds it, with the weights path broadcast instead of a GCS URL."""
    files = shard_paths(args.norm)
    out_dir = args.out.rstrip("/")
    names = [os.path.basename(p) for p in files]
    start_wall, start_cpu = time.perf_counter(), cpu_time()
    pipeline = (
        Dataset.from_list([InputFileSpec(path=p, columns=["id", "text"]) for p in files])
        .flat_map(_load_records_bounded)
        .window(args.batch)
        .map_shard(_embed_shard)
        .write_parquet(lambda shard, _total: f"{out_dir}/{names[shard]}", schema=_EMBEDDING_SCHEMA)
    )
    ctx = ZephyrContext(
        name="embed-bench",
        resources=TIER1_SCALE.pool.worker,
        max_workers=min(args.max_workers, len(files)),
        stage_runner_factory=RUNNERS[args.runner],
    )
    ctx.put(_LUXICAL_SHARED_KEY, args.weights)
    counters = dict(ctx.execute(pipeline).counters)
    wall, cpu = time.perf_counter() - start_wall, cpu_time() - start_cpu
    docs = int(sum(v for k, v in counters.items() if "embed/docs_in" in str(k)))
    report("stage", args, docs, wall, cpu, files=len(files))


def load_texts(args: argparse.Namespace) -> list[str]:
    """Truncated texts of documents ``skip .. skip+docs`` across the shards, in shard order."""
    texts: list[str] = []
    for path in shard_paths(args.norm):
        texts.extend(r["text"] for r in _load_records_bounded(InputFileSpec(path=path, columns=["id", "text"])))
        if args.docs and len(texts) >= args.skip + args.docs:
            break
    return texts[args.skip : args.skip + args.docs] if args.docs else texts[args.skip :]


class PhaseClock:
    """Wall and process CPU seconds accumulated per named phase."""

    def __init__(self):
        self.totals: dict[str, list[float]] = {}

    def time(self, name: str, fn, *fn_args):
        wall, cpu = time.perf_counter(), cpu_time()
        result = fn(*fn_args)
        spent = self.totals.setdefault(name, [0.0, 0.0])
        spent[0] += time.perf_counter() - wall
        spent[1] += cpu_time() - cpu
        return result

    def rounded(self) -> dict[str, dict[str, float]]:
        return {k: {"wall": round(w, 2), "cpu": round(c, 2)} for k, (w, c) in self.totals.items()}


def embed_batch(embedder: Embedder, texts: list[str], clock: PhaseClock) -> np.ndarray:
    """``Embedder.__call__`` for one window, phase by phase."""
    tokens = clock.time("tokenize", embedder.tokenize, texts)
    bow = clock.time("bow", embedder.bow_from_tokens, tokens)
    tfidf = clock.time("tfidf", embedder.tfidf_from_bow, bow)
    return clock.time("dense", embedder.bow_to_dense_embedder, tfidf)


def run_forward(args: argparse.Namespace) -> None:
    """Embed preloaded texts in this process: the embedder alone, no I/O."""
    texts = load_texts(args)
    embedder = Embedder.load(args.weights)
    embed_batch(embedder, texts[: args.batch], PhaseClock())  # numba compiles outside the timing
    clock = PhaseClock()
    start_wall, start_cpu = time.perf_counter(), cpu_time()
    total = 0.0
    for start in range(0, len(texts), args.batch):
        total += float(np.abs(embed_batch(embedder, texts[start : start + args.batch], clock)).sum())
    wall, cpu = time.perf_counter() - start_wall, cpu_time() - start_cpu
    report("forward", args, len(texts), wall, cpu, phases=clock.rounded(), abs_sum=total)


def read_embeddings(out_dir: str) -> tuple[list[str], np.ndarray]:
    table = pq.read_table(sorted(glob.glob(os.path.join(out_dir, "*.parquet"))))
    vectors = np.asarray(table.column("embedding").combine_chunks().flatten()).reshape(table.num_rows, -1)
    return table.column("id").to_pylist(), vectors.astype(np.int16)


def run_compare(args: argparse.Namespace) -> None:
    ids_a, vec_a = read_embeddings(args.a)
    ids_b, vec_b = read_embeddings(args.b)
    assert ids_a == ids_b, "outputs hold different ids or a different order"
    diff = np.abs(vec_a - vec_b)
    out = {
        "mode": "compare",
        "docs": len(ids_a),
        "identical_rows": int(np.sum(diff.max(axis=1) == 0)),
        "max_abs_diff_int8": int(diff.max()),
        "values_differing": int(np.count_nonzero(diff)),
        "a": args.a,
        "b": args.b,
    }
    print(json.dumps(out), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    for name, func in (("stage", run_stage), ("forward", run_forward)):
        mode = sub.add_parser(name)
        mode.set_defaults(func=func)
        mode.add_argument("--norm", required=True, help="normalize step outputs/main dir")
        mode.add_argument("--weights", required=True, help="luxical .npz")
        mode.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE)
        mode.add_argument("--tag", default="")
    stage = sub.choices["stage"]
    stage.add_argument("--out", required=True)
    stage.add_argument("--max-workers", type=int, default=TIER1_SCALE.pool.n_workers)
    stage.add_argument("--runner", choices=sorted(RUNNERS), default="inline")
    forward = sub.choices["forward"]
    forward.add_argument("--docs", type=int, default=0, help="0 = all")
    forward.add_argument("--skip", type=int, default=0)
    compare = sub.add_parser("compare")
    compare.set_defaults(func=run_compare)
    compare.add_argument("a")
    compare.add_argument("b")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
