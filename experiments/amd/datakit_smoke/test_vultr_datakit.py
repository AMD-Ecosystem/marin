# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.amd.datakit_smoke import stub_decon, vultr_datakit
from experiments.amd.datakit_smoke.stub_quality import quintile_calibration
from experiments.datakit import reference_pipeline
from experiments.datakit.cluster.quality.fast_transformer.artifact import BUCKET_EDGES
from experiments.datakit.decontam import prepare_eval_corpus


@pytest.fixture
def raw_root(tmp_path):
    root = tmp_path / "raw"
    sources = []
    for name, field, n in (("finemath-4plus", "text", 50), ("sc2-stackoverflow", "content", 20)):
        rel = f"{name}/part-0.parquet"
        (root / name / name).mkdir(parents=True)
        pq.write_table(pa.table({field: [f"{name} document {i} " * 30 for i in range(n)]}), root / name / rel)
        pq.write_table(pa.table({field: ["unused"]}), root / name / f"{name}/part-1.parquet")
        sources.append({"name": name, "files": [{"path": f"{name}/part-1.parquet"}, {"path": rel}]})
    (root / "manifest.json").write_text(json.dumps({"sources": sources}))
    return root


def plan_args(raw_root, out, **kw):
    argv = [
        "plan",
        "--raw-root",
        str(raw_root),
        "--manifest",
        str(raw_root / "manifest.json"),
        "--tokenizer",
        "t",
        "--out",
        str(out),
        "--assets",
        "/a",
        "--hf-home",
        "/h",
    ]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
    return argv


def run_cli(monkeypatch, argv):
    monkeypatch.setattr("sys.argv", ["vultr_datakit", *argv])
    vultr_datakit.main()


def test_plan_links_first_files_and_writes_controls(monkeypatch, raw_root, tmp_path):
    out = tmp_path / "out"
    run_cli(monkeypatch, plan_args(raw_root, out, controls=True, near_dup_docs=40, boilerplate_docs=30))
    plan = vultr_datakit.Plan.load(str(out / "plan.json"))
    by = {s.name: s for s in plan.sources}
    assert list(by) == ["finemath-4plus", "sc2-stackoverflow", "zz-canary-dup", "zz-near-dup", "zz-boilerplate"]
    assert by["finemath-4plus"].files == [str(out / "slice/finemath-4plus/finemath-4plus/part-0.parquet")]
    assert by["finemath-4plus"].rows == 50 and by["sc2-stackoverflow"].text_field == "content"
    assert by["zz-canary-dup"].rows == 50 and by["zz-boilerplate"].rows == 30
    near = pq.read_table(by["zz-near-dup"].files[0]).to_pylist()
    assert [r["edit_rate"] for r in near] == [0.02] * 20 + [0.10] * 20
    original = pq.read_table(by["finemath-4plus"].files[0]).column("text").to_pylist()
    changed = [
        np.mean([a != b for a, b in zip(o.split(" "), r["text"].split(" "), strict=True)])
        for o, r in zip(original, near, strict=False)
    ]
    assert np.mean(changed[:20]) < 0.06 < np.mean(changed[20:]) < 0.16
    boiler = pq.read_table(by["zz-boilerplate"].files[0]).column("text").to_pylist()
    assert len(set(boiler)) == 30 and len({t[60:] for t in boiler}) == 1  # only the header differs
    # The same plan again is accepted; another one in the same output is refused.
    run_cli(monkeypatch, plan_args(raw_root, out, controls=True, near_dup_docs=40, boilerplate_docs=30))
    with pytest.raises(SystemExit, match="holds another plan"):
        run_cli(monkeypatch, plan_args(raw_root, out, controls=True, near_dup_docs=40, boilerplate_docs=31))


def test_controls_need_finemath(monkeypatch, raw_root, tmp_path):
    with pytest.raises(SystemExit, match="copies finemath-4plus"):
        run_cli(monkeypatch, plan_args(raw_root, tmp_path / "o", sources="sc2-stackoverflow", controls=True))


def test_stage_family_and_source():
    assert vultr_datakit.stage_family("datakit/tokenize/finemath-4plus") == "tokenize"
    assert vultr_datakit.stage_family("datakit-smoke/normalize/zz-canary-dup") == "normalize"
    assert vultr_datakit.stage_family("datakit/report/store") == "report/store"
    assert vultr_datakit.stage_family("datakit/cluster/train_centroids") == "cluster/train_centroids"
    assert vultr_datakit.step_source("datakit/quality/stack-v3", ["stack-v3"]) == "stack-v3"
    assert vultr_datakit.step_source("datakit/store", ["stack-v3"]) == "-"


def test_quintile_calibration_gives_uniform_buckets():
    raw = np.random.default_rng(0).normal(0.9, 0.01, 10_000)
    cal = quintile_calibration(raw)
    counts = np.bincount(np.digitize(cal.apply(raw, None), BUCKET_EDGES), minlength=5)
    assert counts.min() >= 1990 and counts.max() <= 2010


def test_stub_d_patches_both_sides():
    stub_decon.apply()
    stub_decon.apply()  # build and check both apply it in one process
    assert "GPQA Diamond" not in reference_pipeline.AA_BENCHMARK_NAMES
    assert prepare_eval_corpus.AA_BENCHMARK_NAMES == reference_pipeline.AA_BENCHMARK_NAMES
    assert reference_pipeline.EVALS_RELATIVE.endswith(stub_decon.EVAL_CORPUS_VERSION)
    assert "long-loop-holdouts" not in {s.name for s in reference_pipeline.reference_catalog()}
    assert reference_pipeline.required_lmh_tasks() == dict.fromkeys(stub_decon.LMH_TASKS, 1)
    row = {"question": "Q?", "passage": "long public text", "choices": {"text": ["a", "b"]}, "answer": "A"}
    assert stub_decon.lmh_text(row) == "A\n\na\n\nb\n\nQ?"
