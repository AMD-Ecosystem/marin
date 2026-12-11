# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""STUB-D: a reduced decontamination eval corpus from ungated sources only, and the patch that makes decon accept it.

The reference bloom step refuses any corpus that does not hold every mandatory benchmark (``decon.py``
``_validate_required_eval_manifest``). Vultr has no HF token for the gated sets and no access to Marin's private
bucket, so this module removes those entries from the lists both sides read, under its own corpus versions so a
reduced corpus never claims the upstream version:

- AA suite: without ``Humanity's Last Exam`` (cais/hle) and ``GPQA Diamond`` (Idavidrein/gpqa), both gated.
- Uncheatable suite: unchanged (public GitHub dumps).
- Atlas references: without ``long-loop-holdouts`` (private S3 bucket).
- lm-eval suite: :data:`LMH_TASKS`, seven ungated single-dataset tasks instead of the ~340 configured ones, read
  straight from their Hub parquet with ``datasets`` (no ``lm_eval``): every string field of a row (choices
  flattened), passage fields dropped as upstream drops them; one leaf task each.

:func:`apply` patches ``prepare_eval_corpus``, ``pinned_references`` and ``reference_pipeline``; call it before
building decontamination steps. Prepare the corpus (needs internet, no HF token)::

    MARIN_PREFIX=<assets prefix> python -m experiments.amd.datakit_smoke.stub_decon

Decon cost is representative only for the bloom's fixed capacity; hit counts are lower than upstream's.
"""

import logging
from collections.abc import Iterator
from typing import Any

import pyarrow.parquet as pq
from datasets import load_dataset
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.datakit import reference_pipeline
from experiments.datakit.decontam import pinned_references, prepare_eval_corpus

logger = logging.getLogger(__name__)

GATED_AA_BENCHMARKS = ("Humanity's Last Exam", "GPQA Diamond")
PRIVATE_REFERENCES = ("long-loop-holdouts",)
# Ungated lm-eval tasks whose datasets are plain parquet on the Hub: (dataset, config, split) of the split lm-eval
# would index (test, else validation).
LMH_DATASETS: dict[str, tuple[str, str | None, str]] = {
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test"),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test"),
    "boolq": ("google/boolq", None, "validation"),
    "commonsense_qa": ("tau/commonsense_qa", None, "validation"),
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "openbookqa": ("allenai/openbookqa", "main", "test"),
    "sciq": ("allenai/sciq", None, "test"),
}
LMH_TASKS = tuple(sorted(LMH_DATASETS))
EVAL_CORPUS_VERSION = f"stubd1-{prepare_eval_corpus.EVAL_CORPUS_VERSION}"
COVERAGE_VERSION = f"stubd1-{pinned_references.COVERAGE_VERSION}"

_ORIGINAL_REFERENCE_CATALOG = pinned_references.reference_catalog
_ORIGINAL_LMH_LEAF_TASK_COUNTS = dict(prepare_eval_corpus.LMH_LEAF_TASK_COUNTS)
_ORIGINAL_AA_EVALS = prepare_eval_corpus.AA_EVALS
_ORIGINAL_LMH_TASK_NAMES = prepare_eval_corpus._lmh_task_names


def reference_catalog() -> tuple[pinned_references.ReferenceSource, ...]:
    """The Atlas reference pins without the private ones."""
    return tuple(s for s in _ORIGINAL_REFERENCE_CATALOG() if s.name not in PRIVATE_REFERENCES)


def _lmh_task_names() -> list[str]:
    return sorted(LMH_TASKS)


def apply() -> None:
    """Point the eval-corpus preparation and the reference DAG's decontamination steps at the STUB-D lists.

    Idempotent: every list is derived from the upstream originals captured at import.
    """
    evals_relative = f"datakit/decontam/evals/{EVAL_CORPUS_VERSION}"
    aa_evals = tuple(cfg for cfg in _ORIGINAL_AA_EVALS if cfg.name not in GATED_AA_BENCHMARKS)
    if len(aa_evals) != len(_ORIGINAL_AA_EVALS) - len(GATED_AA_BENCHMARKS):
        raise ValueError(f"AA_EVALS does not list every gated benchmark {GATED_AA_BENCHMARKS}")
    unknown = set(LMH_TASKS) - set(_ORIGINAL_LMH_TASK_NAMES())
    if unknown:
        raise ValueError(f"STUB-D lm-eval tasks are not configured upstream: {sorted(unknown)}")
    aa_names = tuple(cfg.name for cfg in aa_evals)
    for module in (prepare_eval_corpus, reference_pipeline):
        module.AA_BENCHMARK_NAMES = aa_names
        module.EVAL_CORPUS_VERSION = EVAL_CORPUS_VERSION
        module.EVALS_RELATIVE = evals_relative
    prepare_eval_corpus.AA_EVALS = aa_evals
    prepare_eval_corpus.LMH_EVALS_RELATIVE = f"{evals_relative}/lmh"
    prepare_eval_corpus._lmh_task_names = _lmh_task_names
    prepare_eval_corpus.BEST_EFFORT_LMH_TASKS = {}
    prepare_eval_corpus.LMH_LEAF_TASK_COUNTS = {
        k: v for k, v in _ORIGINAL_LMH_LEAF_TASK_COUNTS.items() if k in LMH_TASKS
    }
    coverage_relative = f"datakit/decontam/evals/{COVERAGE_VERSION}"
    for module in (pinned_references, reference_pipeline):
        module.COVERAGE_VERSION = COVERAGE_VERSION
        module.COVERAGE_RELATIVE = coverage_relative
        module.reference_catalog = reference_catalog
    # reference_pipeline imported prepare_eval_corpus.required_lmh_tasks by value; it reads the patched globals.
    logger.info(
        "STUB-D: %d AA benchmarks (no %s), %d Atlas references (no %s), %d lm-eval tasks; corpus %s",
        len(aa_names),
        ", ".join(GATED_AA_BENCHMARKS),
        len(reference_catalog()),
        ", ".join(PRIVATE_REFERENCES),
        len(LMH_TASKS),
        EVAL_CORPUS_VERSION,
    )


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def lmh_text(row: dict[str, Any]) -> str:
    """Every string in the row in sorted key order, without passage fields (upstream's passage-drop policy)."""
    keys = sorted(k for k in row if k.lower() not in prepare_eval_corpus._PASSAGE_FIELDS)
    return "\n\n".join(s for k in keys for s in _strings(row[k]))


def prepare_lmh() -> dict[str, Any]:
    """The lm-eval manifest ``_prepare_lmh`` would seal, from :data:`LMH_DATASETS` read without ``lm_eval``."""
    root = prepare_eval_corpus._lmh_output_root()
    artifacts = []
    for task in LMH_TASKS:
        repo, config, split = LMH_DATASETS[task]
        rows = load_dataset(repo, config, split=split)
        out = f"{root}/{task}/eval.parquet"
        records = ({"id": f"{task}-{split}-{i}", "text": t} for i, row in enumerate(rows) if (t := lmh_text(row)))
        prepare_eval_corpus._write_parquet(out, records)
        with StoragePath(f"{root}/{task}/{prepare_eval_corpus._LMH_VERSION_SIDECAR}").open("w") as fh:
            fh.write(prepare_eval_corpus._LMH_EXTRACTION_VERSION)
        with StoragePath(out).open("rb") as fh:
            n = pq.ParquetFile(fh).metadata.num_rows
        artifacts.append({"task": task, "artifact": f"{task}/eval.parquet", "records": n})
        logger.info("lmh/%s: %d records from %s (%s, %s)", task, n, repo, config, split)
    manifest = {
        "schema_version": 1,
        "corpus_version": prepare_eval_corpus.EVAL_CORPUS_VERSION,
        "required": False,
        "status": "complete",
        "artifact_root": prepare_eval_corpus.LMH_EVALS_RELATIVE,
        "extraction_version": prepare_eval_corpus._LMH_EXTRACTION_VERSION,
        "configured_tasks": list(LMH_TASKS),
        "required_tasks": {task: [task] for task in LMH_TASKS},
        "best_effort_tasks": {},
        "included_leaf_tasks": list(LMH_TASKS),
        "artifacts": artifacts,
        "failed": [],
        "stub": "STUB-D: read with datasets, not lm_eval",
    }
    prepare_eval_corpus._write_json(
        f"{prepare_eval_corpus._output_root()}/{prepare_eval_corpus.LMH_MANIFEST_RELATIVE}", manifest
    )
    return manifest


def main() -> None:
    configure_logging(logging.INFO)
    apply()
    prepare_eval_corpus._prepare_lmh = prepare_lmh
    prepare_eval_corpus.main()
    atlas_root = prefix_join(marin_prefix(), pinned_references.COVERAGE_RELATIVE)
    if StoragePath(prefix_join(atlas_root, pinned_references.COVERAGE_MANIFEST)).exists():
        logger.info("Atlas references already sealed at %s", atlas_root)
    else:
        pinned_references.prepare_references(atlas_root, reference_catalog())
    logger.info("STUB-D corpus under %s", prefix_join(marin_prefix(), "datakit/decontam/evals"))


if __name__ == "__main__":
    main()
