# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The upstream datakit reference DAG on one Slurm CPU node (Vultr), with per-stage cost capture. Fork overlay only.

Runs ``reference_datakit_steps`` (normalize ... clustered store, one report per stage) on local raw parquet under
``LocalClient`` and records wall time, CPU, peak RSS, docs and bytes per stage (:mod:`.metrics`). Four subcommands,
the CLI of spurix's ``marin_data`` adapter::

    python -m experiments.amd.datakit_smoke.vultr_datakit plan --raw-root R --manifest R/manifest.json \\
        --tokenizer TOKDIR --out O --assets A --hf-home H [--sources a,b] [--max-files-per-source 1] [--controls]
    python -m experiments.amd.datakit_smoke.vultr_datakit build --plan O/plan.json --workers N
    python -m experiments.amd.datakit_smoke.vultr_datakit finalize --plan O/plan.json
    python -m experiments.amd.datakit_smoke.vultr_datakit check --plan O/plan.json

``plan`` links the first ``--max-files-per-source`` files of each source (manifest order, sorted path) into
``O/slice/<source>/`` and, with ``--controls``, writes the R0 dedup controls (:func:`write_controls`). ``build``
replaces the download steps with read-only steps on those slices, serializes Stack v3 with upstream's ``transform``
in a step of its own, normalizes every source, then runs the reference DAG serially (``max_concurrent`` 1) on the
tier-1 ferry's scale with ``--workers`` pool workers, all outputs under ``O/steps``. ``finalize`` records the disk
use of every step. ``check`` writes ``O/metrics/summary.json`` and ``summary.org`` and fails unless every step
succeeded and the controls behaved.

Deviations from upstream, all explicit here: stages that leave the Zephyr runner unset run each shard in a
subprocess instead of a driver thread; quality and embed shards run in subprocesses pinned to CPUs of one L3 domain
(:mod:`.core_pinning`); shard children get ``RAYON_NUM_THREADS`` from the task's CPU request, pinned ones from their
CPU count; the quality model and decontamination corpus are the stand-ins ``--quality-model`` (STUB-T,
:mod:`.stub_quality`) and STUB-D (:mod:`.stub_decon`) from ``--assets``.
"""

import argparse
import dataclasses
import getpass
import json
import logging
import os
import random
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from huggingface_hub import __version__ as hf_hub_version
from huggingface_hub import constants as hf_constants
from marin.datakit.download import stack_v3
from marin.datakit.normalize import NormalizedData, generate_id, normalize_step
from marin.datakit.source_key import datakit_source_key
from marin.execution.artifact import read_artifact, read_record
from marin.execution.step_runner import step_is_built
from marin.execution.step_spec import StepSpec
from marin.processing.classification.deduplication.cluster_verify import ClusterVerifiedFuzzyDupsAttrData
from rigging.log_setup import configure_logging

from experiments.amd.datakit_smoke import metrics, stub_decon
from experiments.amd.datakit_smoke.stub_quality import STUB_T_VERSION
from experiments.datakit import reference_pipeline
from experiments.datakit.global_exact_dedup import GlobalExactDedupData
from experiments.datakit.reference_pipeline import (
    TOKENIZER,
    TOKENIZER_REVISION,
    DatakitSteps,
    reference_datakit_steps,
    run_reference_steps,
    shared_zephyr_context,
)
from experiments.ferries.datakit_ferry import TIER1_SCALE

logger = logging.getLogger(__name__)

PLAN_VERSION = 1
STEP_PREFIX = "datakit-smoke"
STACK_V3 = "stack-v3"
# Sources whose text column is not ``text``.
TEXT_FIELDS = {"sc2-stackoverflow": "content", "sc2-arxiv": "content", "sc2-wikipedia": "content"}
CANARY = "zz-canary-dup"
NEAR_DUP = "zz-near-dup"
BOILERPLATE = "zz-boilerplate"
# Word-edit rates of the near-dup control: at 2% of words MinHash (26 bands x 11 rows, 5-grams) should catch nearly
# every copy (5-gram Jaccard ~0.8); at 10% (Jaccard ~0.4) it should catch almost none.
NEAR_DUP_RATES = (0.02, 0.10)
# MinHash 26 bands x 11 rows: Jaccard ~0.8 (2% edits) is caught ~95%, ~0.4 (10% edits) almost never.
NEAR_DUP_MIN_CAUGHT = 0.8
NEAR_DUP_MAX_CAUGHT = 0.2
NORMALIZE_RESOURCES = ResourceConfig(cpu=2, ram="16g", disk="20g")
STACK_V3_NORMALIZE_RESOURCES = ResourceConfig(cpu=2, ram="64g", disk="10g")


@dataclass(frozen=True)
class SourcePlan:
    name: str
    kind: str  # raw | stack-v3 | control
    input_dir: str
    text_field: str
    files: list[str]
    rows: int
    bytes: int


@dataclass(frozen=True)
class Plan:
    version: int
    out: str
    raw_root: str
    manifest: str
    tokenizer: str
    assets: str
    hf_home: str
    quality_model: str
    quality_model_version: str
    run_tag: str
    sources: list[SourcePlan]
    controls: dict

    @property
    def steps_prefix(self) -> str:
        return f"{self.out}/steps"

    @property
    def metrics_dir(self) -> str:
        return f"{self.out}/metrics"

    @classmethod
    def load(cls, path: str) -> "Plan":
        d = json.loads(Path(path).read_text())
        return cls(**{**d, "sources": [SourcePlan(**s) for s in d["sources"]]})

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1, sort_keys=True)


# ---- plan -----------------------------------------------------------------------------------------------------


def _footer_totals(paths: list[str]) -> tuple[int, int]:
    rows = nbytes = 0
    for p in paths:
        md = pq.ParquetFile(p).metadata
        rows += md.num_rows
        nbytes += sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
    return rows, nbytes


def _link_slice(raw_root: str, source: dict, n_files: int, slice_dir: Path) -> list[str]:
    """Symlink the first ``n_files`` (sorted path) of a manifest source under ``slice_dir``, keeping relative paths."""
    paths = sorted(f["path"] for f in source["files"])[:n_files]
    linked = []
    for rel in paths:
        target = Path(raw_root) / source["name"] / rel
        if not target.exists():
            raise FileNotFoundError(f"{source['name']}: {target} is in the manifest but not on disk")
        link = slice_dir / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(target)
        linked.append(str(link))
    return linked


def _edit_words(text: str, rate: float, rng: random.Random) -> str:
    words = text.split(" ")
    for i in range(len(words)):
        if rng.random() < rate:
            words[i] = f"x{rng.getrandbits(32):08x}"
    return " ".join(words)


def boilerplate_doc(i: int) -> str:
    """One of many near-identical boilerplate pages: only the order number and the name differ."""
    body = (
        "Thank you for your order. This message confirms that we have received your request and that our team "
        "will review it within two business days. If you have any questions about shipping, returns, warranty "
        "coverage, or billing, please visit the help center or reply to this message. Please keep this email "
        "for your records, because you will need the order number below when you contact customer support. "
        "Our standard terms and conditions apply to every purchase, including the limitation of liability, the "
        "privacy notice, and the dispute resolution policy that are published on our website. "
    )
    return f"Order {i:09d} for customer number {i * 7919 % 1_000_003:07d}.\n\n" + body * 3


def write_controls(finemath_file: str, root: Path, near_dup_docs: int, boilerplate_docs: int, seed: int) -> dict:
    """Write the R0 dedup controls; return their expected behaviour.

    - ``zz-canary-dup``: a symlink to the finemath file. Every record id repeats a finemath id, and exact dedup keeps
      the first source by sorted name, so it should mark the canary's rows (after normalize's in-shard dedup).
    - ``zz-near-dup``: the first ``near_dup_docs`` finemath documents with words replaced at each rate of
      :data:`NEAR_DUP_RATES` (half each); ``orig_id`` is the original's normalized id.
    - ``zz-boilerplate``: ``boilerplate_docs`` near-identical pages, one fuzzy cluster that the large-cluster
      step should list once it reaches its minimum size (100,000 members). Verification does not mark these:
      past 256 members it probes only n-grams with postings of at most 512, and only the unique header qualifies.
    """
    canary = root / CANARY / Path(finemath_file).name
    canary.parent.mkdir(parents=True, exist_ok=True)
    if not canary.is_symlink():
        canary.symlink_to(os.path.realpath(finemath_file))

    rng = random.Random(seed)
    texts: list[str] = []
    for batch in pq.ParquetFile(finemath_file).iter_batches(batch_size=4096, columns=["text"]):
        texts.extend(batch.column("text").to_pylist())
        if len(texts) >= near_dup_docs:
            break
    texts = texts[:near_dup_docs]
    half = len(texts) // 2
    rates = [NEAR_DUP_RATES[0]] * half + [NEAR_DUP_RATES[1]] * (len(texts) - half)
    edited = [_edit_words(t, r, rng) for t, r in zip(texts, rates, strict=True)]
    near = root / NEAR_DUP / "near-dup.parquet"
    near.parent.mkdir(parents=True, exist_ok=True)
    orig_ids = [generate_id(t) for t in texts]
    pq.write_table(pa.table({"text": edited, "edit_rate": rates, "orig_id": orig_ids}), near)

    boiler = root / BOILERPLATE / "boilerplate.parquet"
    boiler.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": [boilerplate_doc(i) for i in range(boilerplate_docs)]}), boiler)
    return {
        "canary_of": str(finemath_file),
        "near_dup_docs": len(texts),
        "near_dup_rates": list(NEAR_DUP_RATES),
        "boilerplate_docs": boilerplate_docs,
        "seed": seed,
    }


def cmd_plan(args: argparse.Namespace) -> None:
    out = Path(args.out)
    manifest = json.loads(Path(args.manifest).read_text())
    by_name = {s["name"]: s for s in manifest["sources"]}
    names = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else list(by_name)
    unknown = sorted(set(names) - by_name.keys())
    if unknown:
        raise SystemExit(f"sources not in {args.manifest}: {unknown}")
    sources: list[SourcePlan] = []
    for name in names:
        slice_dir = out / "slice" / name
        files = _link_slice(args.raw_root, by_name[name], args.max_files_per_source, slice_dir)
        rows, nbytes = _footer_totals(files)
        kind = STACK_V3 if name == STACK_V3 else "raw"
        sources.append(SourcePlan(name, kind, str(slice_dir), TEXT_FIELDS.get(name, "text"), files, rows, nbytes))
    controls: dict = {}
    if args.controls:
        finemath = next((s for s in sources if s.name == "finemath-4plus"), None)
        if finemath is None:
            raise SystemExit("--controls copies finemath-4plus: add it to --sources")
        controls = write_controls(finemath.files[0], out / "slice", args.near_dup_docs, args.boilerplate_docs, 0)
        for name in (CANARY, NEAR_DUP, BOILERPLATE):
            d = out / "slice" / name
            files = sorted(str(p) for p in d.iterdir())
            rows, nbytes = _footer_totals(files)
            sources.append(SourcePlan(name, "control", str(d), "text", files, rows, nbytes))
    plan = Plan(
        version=PLAN_VERSION,
        out=str(out),
        raw_root=args.raw_root,
        manifest=args.manifest,
        tokenizer=args.tokenizer,
        assets=args.assets,
        hf_home=args.hf_home,
        quality_model=args.quality_model or f"{args.assets}/datakit/models/quality/stub_t",
        quality_model_version=args.quality_model_version,
        run_tag=args.run_tag,
        sources=sources,
        controls=controls,
    )
    path = out / "plan.json"
    if path.exists() and path.read_text() != plan.to_json():
        raise SystemExit(f"{path} holds another plan; use a new --out (or --run-tag) or delete it")
    path.write_text(plan.to_json())
    logger.info("plan: %d sources, %d raw rows -> %s", len(sources), sum(s.rows for s in sources), path)


# ---- build ----------------------------------------------------------------------------------------------------


def smoke_scale(workers: int) -> reference_pipeline.PipelineScale:
    """The tier-1 ferry's scale with ``workers`` shared-pool workers."""
    return replace(TIER1_SCALE, pool=replace(TIER1_SCALE.pool, n_workers=workers))


def source_steps(plan: Plan, workers: int) -> dict[str, StepSpec]:
    """``{name: normalize step}``: read-only slices, Stack v3's own transform step, one normalize step per source."""
    out: dict[str, StepSpec] = {}
    for s in plan.sources:
        raw = StepSpec(
            name=f"{STEP_PREFIX}/raw/{s.name}",
            override_output_path=s.input_dir,
            read_only=True,
            hash_attrs={"files": [os.path.basename(f) for f in s.files], "run_tag": plan.run_tag},
        )
        if s.kind == STACK_V3:
            transformed = StepSpec(
                name=f"{STEP_PREFIX}/transform/{s.name}",
                output_path_prefix=plan.steps_prefix,
                deps=[raw],
                fn=lambda output_path, src=raw.output_path: stack_v3.transform(input_path=src, output_path=output_path),
                hash_attrs={
                    "serialization_format": stack_v3.SERIALIZATION_FORMAT,
                    "repository_header": stack_v3.REPOSITORY_HEADER,
                    "file_header": stack_v3.FILE_HEADER,
                    "unknown_file_path": stack_v3.UNKNOWN_FILE_PATH,
                    "output_schema": str(stack_v3.OUTPUT_SCHEMA),
                },
            )
            out[s.name] = normalize_step(
                name=f"{STEP_PREFIX}/normalize/{s.name}",
                download=transformed,
                id_field="repo_id",
                worker_resources=STACK_V3_NORMALIZE_RESOURCES,
                max_workers=workers,
                output_schema=stack_v3.NORMALIZED_OUTPUT_SCHEMA,
                output_path_prefix=plan.steps_prefix,
            )
            continue
        out[s.name] = normalize_step(
            name=f"{STEP_PREFIX}/normalize/{s.name}",
            download=raw,
            text_field=s.text_field,
            worker_resources=NORMALIZE_RESOURCES,
            max_workers=workers,
            output_path_prefix=plan.steps_prefix,
        )
    return out


def set_environment(plan: Plan, workers: int, scratch: str) -> None:
    """Prefixes, scratch, offline HF and CPU JAX for the driver and every child it starts."""
    os.makedirs(scratch, exist_ok=True)
    os.environ.update(
        MARIN_PREFIX=plan.assets,
        MARIN_TEMP_PREFIX=f"{scratch}/marin-temp",
        TMPDIR=scratch,
        HF_HOME=plan.hf_home,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        JAX_PLATFORMS="cpu",
        ZEPHYR_MAX_WORKERS=str(workers),
    )
    # The driver's in-process tokenizers keep every core; shard children get theirs from the task (metrics.py).
    for k in (
        "RAYON_NUM_THREADS",
        "TOKENIZERS_PARALLELISM",
        "IRIS_TASK_ID",
        "FERRY_STATUS_PATH",
        "FERRY_TEST_MAX_FILES",
        "MARIN_I_WILL_PAY_FOR_ALL_FEES",
    ):
        os.environ.pop(k, None)
    tempfile.tempdir = None
    # huggingface_hub reads these at import; the driver imported it before the plan was known.
    hf_constants.HF_HOME = plan.hf_home
    hf_constants.HF_HUB_CACHE = os.path.join(plan.hf_home, "hub")
    hf_constants.HF_ASSETS_CACHE = os.path.join(plan.hf_home, "assets")
    hf_constants.HF_HUB_OFFLINE = True


def stage_tokenizer(hf_home: str) -> str:
    """Copy the pinned marin-tokenizer snapshot from the HF cache to levanter's per-host staging directory.

    ``load_tokenizer`` looks there first, so no worker reaches for the storage mirror or the Hub.
    """
    snapshot = Path(hf_home) / "hub" / f"models--{TOKENIZER.replace('/', '--')}" / "snapshots" / TOKENIZER_REVISION
    if not (snapshot / "tokenizer.json").exists():
        raise SystemExit(f"{TOKENIZER}@{TOKENIZER_REVISION} is not in the HF cache {hf_home}")
    dest = Path(tempfile.gettempdir()) / "levanter_tokenizers" / TOKENIZER / f"hf-hub-{hf_hub_version}"
    dest.mkdir(parents=True, exist_ok=True)
    for f in snapshot.iterdir():
        if f.is_file():
            shutil.copyfile(f, dest / f.name)
    return str(dest)


def datakit_steps(plan: Plan, workers: int) -> tuple[DatakitSteps, object]:
    stub_decon.apply()
    scale = smoke_scale(workers)
    ctx = shared_zephyr_context(scale, name="datakit-smoke")
    steps = reference_datakit_steps(
        source_steps(plan, workers),
        quality_model=plan.quality_model,
        quality_model_version=plan.quality_model_version,
        scale=scale,
        zephyr_context=ctx,
        output_prefix=plan.steps_prefix,
    )
    return steps, ctx


def attempt_id() -> str:
    return os.environ.get("SLURM_JOB_ID") or f"local-{int(time.time())}"


def cmd_build(args: argparse.Namespace) -> None:
    if args.num_nodes != 1:
        raise SystemExit("the datakit smoke runs on one node (LocalClient has no cross-node workers)")
    plan = Plan.load(args.plan)
    scratch = args.scratch or f"/tmp/{getpass.getuser()}-datakit-{attempt_id()}"
    set_environment(plan, args.workers, scratch)
    recorder = metrics.Recorder(plan.metrics_dir, attempt_id(), scratch, args.sample_s, args.step_wall_cap)
    recorder.write(
        "steps.jsonl",
        {
            "event": "start",
            "t": time.time(),
            "host": os.uname().nodename,
            "cpus": os.cpu_count(),
            "workers": args.workers,
            "scratch": scratch,
            "scratch_free": shutil.disk_usage(scratch).free,
            "shm_free": shutil.disk_usage("/dev/shm").free,
            "argv": sys.argv,
        },
    )
    try:
        stage_tokenizer(plan.hf_home)
        metrics.patch_default_runner_to_subprocess()
        metrics.patch_quality_runner_to_pinned()
        metrics.patch_embed_runner_to_pinned()
        metrics.patch_subprocess_runner(recorder)
        metrics.patch_step_runner(recorder)
        steps, ctx = datakit_steps(plan, args.workers)
        recorder.start_sampler()
        t0 = time.time()
        run_reference_steps(steps, ctx, max_concurrent=args.max_concurrent)
        recorder.write("steps.jsonl", {"event": "end", "t": time.time(), "wall": time.time() - t0, "status": "ok"})
    finally:
        recorder.stop_sampler()
        if not args.keep_scratch:
            shutil.rmtree(scratch, ignore_errors=True)


# ---- finalize and check ---------------------------------------------------------------------------------------


def cmd_finalize(args: argparse.Namespace) -> None:
    plan = Plan.load(args.plan)
    sizes = {}
    for d in sorted(Path(plan.steps_prefix).glob("**/.executor_status")):
        sizes[str(d.parent.relative_to(plan.steps_prefix))] = metrics._du_bytes(str(d.parent))
    Path(plan.metrics_dir).mkdir(parents=True, exist_ok=True)
    (Path(plan.metrics_dir) / "du.json").write_text(json.dumps(sizes, indent=1, sort_keys=True))
    logger.info("finalize: %d step dirs, %.1f GB", len(sizes), sum(sizes.values()) / 1e9)


def stage_family(name: str) -> str:
    """``datakit/tokenize/finemath-4plus`` -> ``tokenize``; ``datakit-smoke/normalize/x`` -> ``normalize``."""
    parts = name.split("/")
    if parts[0] == STEP_PREFIX:
        return parts[1]
    if parts[1] in ("report", "cluster"):
        return f"{parts[1]}/{parts[2]}"
    return parts[1]


def step_source(name: str, sources: list[str]) -> str:
    tail = name.rsplit("/", 1)[-1]
    return tail if tail in sources else "-"


def _dup_rows(attr_dir: str) -> int:
    n = 0
    for p in Path(attr_dir).glob("*.parquet"):
        t = pq.read_table(p, columns=["dup_doc"])
        n += sum(1 for v in t.column("dup_doc").to_pylist() if v)
    return n


def dup_counts(artifact_path: str, schema, normalize: dict[str, StepSpec]) -> dict[str, int]:
    """Rows marked ``dup_doc`` per source in a global exact or verified fuzzy dedup artifact."""
    data = read_artifact(artifact_path, schema)
    out = {}
    for name, step in normalize.items():
        key = datakit_source_key(read_artifact(step.output_path, NormalizedData).main_output_dir)
        entry = data.sources.get(key)
        out[name] = _dup_rows(entry.attr_dir) if entry is not None else 0
    return out


def near_dup_caught(verify_path: str, normalize: dict[str, StepSpec]) -> dict[str, dict]:
    """Per near-dup edit rate, the share of copies that verify put in one cluster with their original.

    Verify lists only the removed member of each pair, never the representative, so a pair counts as caught
    when both ids map to the same ``dup_cluster_id`` (a representative maps through ``dup_representative_id``).
    Copies whose edits left the text unchanged are reported apart: they are exact duplicates.
    """
    data = read_artifact(verify_path, ClusterVerifiedFuzzyDupsAttrData)
    cluster_of: dict[str, str] = {}
    for entry in data.sources.values():
        for p in Path(entry.attr_dir).glob("*.parquet"):
            cols = pq.read_table(p, columns=["id", "dup_doc", "dup_cluster_id", "dup_representative_id"])
            for r in cols.to_pylist():
                if r["dup_doc"]:
                    cluster_of[r["id"]] = r["dup_cluster_id"]
                    cluster_of[r["dup_representative_id"]] = r["dup_cluster_id"]
    norm = read_artifact(normalize[NEAR_DUP].output_path, NormalizedData)
    by_rate: dict[str, dict] = {}
    for p in sorted(Path(norm.main_output_dir).glob("*.parquet")):
        for r in pq.read_table(p, columns=["id", "edit_rate", "orig_id"]).to_pylist():
            c = by_rate.setdefault(f"{r['edit_rate']:.2f}", {"copies": 0, "unchanged": 0, "caught": 0})
            if r["id"] == r["orig_id"]:
                c["unchanged"] += 1
                continue
            c["copies"] += 1
            cid = cluster_of.get(r["id"])
            c["caught"] += cid is not None and cid == cluster_of.get(r["orig_id"])
    for c in by_rate.values():
        c["share"] = round(c["caught"] / c["copies"], 3) if c["copies"] else None
    return dict(sorted(by_rate.items()))


def large_cluster_sizes(large_path: str) -> list[int]:
    """Member counts of the clusters the large-cluster step listed, largest first."""
    table = pq.read_table(Path(large_path) / "large_clusters.parquet", columns=["size"])
    return sorted(table.column("size").to_pylist(), reverse=True)


def summarize(plan: Plan, workers: int) -> dict:
    """Per-step metrics (last record of each step), per-family totals and the control checks."""
    mdir = Path(plan.metrics_dir)
    steps_log = metrics.read_jsonl(mdir / "steps.jsonl")
    tasks = metrics.read_jsonl(mdir / "tasks.jsonl")
    names = [s.name for s in plan.sources]
    last: dict[str, dict] = {}
    for r in steps_log:
        if r.get("event") == "step":
            last[r["step"]] = r
    task_by_step: dict[str, list[dict]] = {}
    for t in tasks:
        task_by_step.setdefault(t["step"], []).append(t)
    rows = []
    for name, r in last.items():
        ts = (
            task_by_step.get(name, [])
            if r.get("attempt") is None
            else [t for t in task_by_step.get(name, []) if t.get("attempt", r["attempt"]) == r["attempt"]]
        )
        rows.append(
            {
                "step": name,
                "family": stage_family(r["name"]),
                "source": step_source(r["name"], names),
                "attempt": r["attempt"],
                "status": r["status"],
                "wall_s": round(r["wall"], 1),
                "cpu_s": round(r.get("cgroup_cpu", r["driver_cpu"] + r["children_cpu"]), 1),
                "busy_cores": round(r.get("cgroup_cpu", 0) / r["wall"], 1) if r["wall"] else 0,
                "driver_hwm_gb": round((r.get("driver_hwm_kb") or 0) / 2**20, 2),
                "tasks": len(ts),
                "task_max_rss_gb": round(max((t["maxrss_kb"] for t in ts), default=0) / 2**20, 2),
                "task_cpu_s": round(sum(t["cpu"] for t in ts), 1),
                "out_rows": (r.get("output") or {}).get("rows"),
                "out_gb": round((r.get("output") or {}).get("du_bytes", 0) / 1e9, 3),
                "scratch_delta_gb": round(((r.get("scratch_after") or 0) - (r.get("scratch_before") or 0)) / 1e9, 2),
                "counters": r.get("counters", {}),
            }
        )
    expected = None
    controls: dict = {}
    failed = [r["step"] for r in rows if r["status"] != "ok"]
    try:
        stub_decon.apply()
        steps, _ = datakit_steps(plan, workers)
        expected = [s.name_with_hash for s in steps.all_steps] + [s.name_with_hash for s in steps.sources.values()]
        normalize = steps.sources
        missing = [s for s in steps.all_steps if not step_is_built(s)]
        controls["steps_total"] = len(steps.all_steps) + len(normalize)
        controls["steps_not_built"] = [s.name_with_hash for s in missing]
        raw_rows = {s.name: s.rows for s in plan.sources}
        norm_rows = {
            n: metrics.parquet_totals(read_artifact(s.output_path, NormalizedData).main_output_dir)["rows"]
            for n, s in normalize.items()
            if step_is_built(s)
        }
        controls["normalize_rows"] = {
            n: {
                "raw": raw_rows[n],
                "normalized": v,
                "drop_pct": round(100 * (1 - v / raw_rows[n]), 2) if raw_rows[n] else None,
            }
            for n, v in norm_rows.items()
        }
        exact = next(s for s in steps.all_steps if s.name == "datakit/global_exact_dedup")
        verify = next(s for s in steps.all_steps if s.name == "datakit/verify_fuzzy_clusters")
        if step_is_built(exact):
            ex = dup_counts(exact.output_path, GlobalExactDedupData, normalize)
            controls["exact_dup_rows"] = {
                n: {"dups": v, "pct": round(100 * v / norm_rows[n], 2) if norm_rows.get(n) else None}
                for n, v in ex.items()
            }
            if CANARY in ex:
                controls["canary_caught"] = ex[CANARY] == norm_rows.get(CANARY)
        if step_is_built(verify):
            fz = dup_counts(verify.output_path, ClusterVerifiedFuzzyDupsAttrData, normalize)
            controls["fuzzy_dup_rows"] = {
                n: {"dups": v, "pct": round(100 * v / norm_rows[n], 2) if norm_rows.get(n) else None}
                for n, v in fz.items()
            }
            if NEAR_DUP in normalize:
                caught = near_dup_caught(verify.output_path, normalize)
                controls["near_dup_caught_share"] = caught
                low, high = (f"{r:.2f}" for r in NEAR_DUP_RATES)
                share = {rate: c["share"] for rate, c in caught.items()}
                controls["near_dup_ok"] = (share.get(low) or 0) >= NEAR_DUP_MIN_CAUGHT and (
                    share.get(high) or 0
                ) <= NEAR_DUP_MAX_CAUGHT
        large = next(s for s in steps.all_steps if s.name == "datakit/large_fuzzy_clusters")
        if step_is_built(large):
            sizes = large_cluster_sizes(large.output_path)
            minimum = read_record(large.output_path).result["params"]["minimum_size"]
            controls["large_clusters"] = {"minimum_size": minimum, "count": len(sizes), "largest": sizes[:5]}
            n = norm_rows.get(BOILERPLATE, 0)
            if n >= minimum:
                controls["boilerplate_ok"] = bool(sizes) and sizes[0] >= 0.99 * n
            elif BOILERPLATE in norm_rows:
                controls["boilerplate_ok"] = f"n/a: {n} docs < minimum_size {minimum}"
    except Exception as e:  # the summary must still be written when the DAG is incomplete
        controls["error"] = f"{type(e).__name__}: {e}"
    families: dict[str, dict] = {}
    for r in rows:
        f = families.setdefault(
            r["family"], {"steps": 0, "wall_s": 0.0, "cpu_s": 0.0, "task_max_rss_gb": 0.0, "driver_hwm_gb": 0.0}
        )
        f["steps"] += 1
        f["wall_s"] = round(f["wall_s"] + r["wall_s"], 1)
        f["cpu_s"] = round(f["cpu_s"] + r["cpu_s"], 1)
        f["task_max_rss_gb"] = max(f["task_max_rss_gb"], r["task_max_rss_gb"])
        f["driver_hwm_gb"] = max(f["driver_hwm_gb"], r["driver_hwm_gb"])
    ends = [r for r in steps_log if r.get("event") == "end"]
    return {
        "plan": {
            "out": plan.out,
            "run_tag": plan.run_tag,
            "sources": {s.name: {"rows": s.rows, "bytes": s.bytes} for s in plan.sources},
        },
        "attempts": sorted({r["attempt"] for r in steps_log if "attempt" in r}),
        "run_wall_s": round(ends[-1]["wall"], 1) if ends else None,
        "steps": rows,
        "families": families,
        "failed_steps": failed,
        "expected_steps": expected,
        "controls": controls,
        "wall_cap_hits": [r for r in steps_log if r.get("event") == "wall_cap"],
    }


def org_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|-" + "-+-".join("-" * len(h) for h in header) + "-|"]
    lines += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def cmd_check(args: argparse.Namespace) -> None:
    if args.imports_only:
        return
    plan = Plan.load(args.plan)
    set_environment(plan, args.workers, tempfile.mkdtemp(prefix="datakit-check-"))
    s = summarize(plan, args.workers)
    mdir = Path(plan.metrics_dir)
    (mdir / "summary.json").write_text(json.dumps(s, indent=1, sort_keys=True, default=str))
    fam = org_table(
        ["family", "steps", "wall s", "CPU s", "task max RSS GB", "driver HWM GB"],
        [
            [k, v["steps"], v["wall_s"], v["cpu_s"], v["task_max_rss_gb"], v["driver_hwm_gb"]]
            for k, v in sorted(s["families"].items(), key=lambda kv: -kv[1]["wall_s"])
        ],
    )
    per = org_table(
        [
            "step",
            "source",
            "status",
            "wall s",
            "CPU s",
            "cores",
            "tasks",
            "task RSS GB",
            "driver GB",
            "out rows",
            "out GB",
        ],
        [
            [
                r["family"],
                r["source"],
                r["status"],
                r["wall_s"],
                r["cpu_s"],
                r["busy_cores"],
                r["tasks"],
                r["task_max_rss_gb"],
                r["driver_hwm_gb"],
                r["out_rows"],
                r["out_gb"],
            ]
            for r in sorted(s["steps"], key=lambda r: r["step"])
        ],
    )
    (mdir / "summary.org").write_text(
        f"#+TITLE: datakit smoke {plan.out}\n\nattempts {s['attempts']}, run wall {s['run_wall_s']} s\n\n"
        f"* Families\n{fam}\n\n* Steps\n{per}\n\n* Controls\n#+begin_src json\n"
        f"{json.dumps(s['controls'], indent=1, default=str)}\n#+end_src\n"
    )
    c = s["controls"]
    problems = list(s["failed_steps"]) + [f"not built: {n}" for n in c.get("steps_not_built", [])]
    if "error" in c:
        problems.append(c["error"])
    for key in ("canary_caught", "near_dup_ok", "boilerplate_ok"):
        if plan.controls and c.get(key) is not True and not str(c.get(key)).startswith("n/a"):
            problems.append(f"control {key} = {c.get(key)}")
    print((mdir / "summary.org").read_text())
    if problems:
        raise SystemExit("check failed:\n  " + "\n  ".join(map(str, problems)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--raw-root", required=True)
    pl.add_argument("--manifest", required=True)
    pl.add_argument("--tokenizer", required=True, help="recorded only; the DAG loads the pinned hub tokenizer")
    pl.add_argument("--out", required=True)
    pl.add_argument("--assets", required=True, help="MARIN_PREFIX holding STUB-T and the STUB-D corpus")
    pl.add_argument("--hf-home", required=True, help="HF cache with the pinned tokenizer and Luxical weights")
    pl.add_argument("--sources", default="")
    pl.add_argument("--max-files-per-source", type=int, default=1)
    pl.add_argument("--controls", action="store_true", help="add the R0 dedup controls (needs finemath-4plus)")
    pl.add_argument("--near-dup-docs", type=int, default=50_000)
    pl.add_argument("--boilerplate-docs", type=int, default=120_000)
    pl.add_argument("--quality-model", default="", help="default: <assets>/datakit/models/quality/stub_t")
    pl.add_argument("--quality-model-version", default=STUB_T_VERSION)
    pl.add_argument("--run-tag", default="", help="hashed into every step: a new tag recomputes every stage")
    b = sub.add_parser("build")
    b.add_argument("--plan", required=True)
    b.add_argument("--workers", type=int, required=True)
    b.add_argument("--node-index", type=int, default=0)
    b.add_argument("--num-nodes", type=int, default=1)
    b.add_argument("--max-concurrent", type=int, default=1)
    b.add_argument("--step-wall-cap", type=float, default=7200.0, help="seconds; a longer step ends the run")
    b.add_argument("--sample-s", type=float, default=5.0)
    b.add_argument("--scratch", default="", help="node-local scratch (TMPDIR); default /tmp/<user>-datakit-<job>")
    b.add_argument("--keep-scratch", action="store_true")
    f = sub.add_parser("finalize")
    f.add_argument("--plan", required=True)
    c = sub.add_parser("check")
    c.add_argument("--plan", required=True)
    c.add_argument("--workers", type=int, default=240, help="the build's --workers (step identities)")
    c.add_argument("--imports-only", action="store_true")
    args = p.parse_args()
    configure_logging(logging.INFO)
    {"plan": cmd_plan, "build": cmd_build, "finalize": cmd_finalize, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
