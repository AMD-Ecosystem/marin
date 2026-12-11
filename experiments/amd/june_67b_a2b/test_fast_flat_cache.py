# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The fast flat-cache builder (fork overlay) on tiny synthetic parquet: plan, build, finalize and check, and the
cache read back through slurm_train's data path."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from levanter.data.text.datasets import TokenSeqDataset
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.store.cache import TreeCache
from levanter.tokenizers import _safe_split_for_tokenizer, load_tokenizer
from marin.datakit.download.stack_v3 import row_to_doc
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from experiments.amd.june_67b_a2b import fast_flat_cache as ffc
from experiments.amd.june_67b_a2b import slurm_train

BOS, EOS = "<|begin_of_text|>", "<|end_of_text|>"
MAX_DOC_CHARS = 60_000
WORDS = "the of and data model token cache part row group river music theory number proof code import return".split()
# Set to a real tokenizer directory (e.g. the Marin tokenizer) to also run the id tests on it.
REAL_TOKENIZER_ENV = "FAST_FLAT_CACHE_TOKENIZER"


def words(rng: np.random.Generator, n: int) -> str:
    return " ".join(rng.choice(WORDS, n))


def write_tokenizer(path: Path) -> Path:
    """A small byte-level BPE with Llama-3's BOS/EOS names, trained on the fixture vocabulary."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400, special_tokens=[BOS, EOS], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tokenizer.train_from_iterator([" ".join(WORDS) * 3, "def f(x):\n    return x\n"], trainer)
    path.mkdir()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({"bos_token": BOS, "eos_token": EOS}))
    return path


def web_texts(rng: np.random.Generator) -> list[str | None]:
    texts: list[str | None] = [words(rng, int(rng.integers(5, 80))) for _ in range(30)]
    texts[3] = ""
    texts[4] = "   \n\t "
    texts[5] = None
    texts[6] = f"before {EOS} middle {BOS} after"
    texts[7] = "ends with newline\n"
    texts[8] = "ends with spaces   "
    texts[9] = "a" * 30_000 + " tail " + " " * 26_000 + "end"  # runs over 25k characters: Levanter's split
    texts[10] = "x" * (MAX_DOC_CHARS + 1)  # skipped as oversize
    texts[11] = "unicode: naïve café 数学 ∑ ✓"
    return texts


def stack_rows(rng: np.random.Generator) -> list[dict]:
    def file(path, content, cid):
        return {
            "content_id": cid,
            "content": content,
            "size_bytes": len(content),
            "file_path": path,
            "file_timestamp": 0,
            "language": "Python",
            "is_vendor": False,
            "license_type": "mit",
            "detected_licenses": ["mit"],
        }

    rows = []
    for i in range(6):
        files = [
            file("src/pkg/b.py", words(rng, 20), f"b{i}"),
            file("README.md", words(rng, 10), f"r{i}"),
            file("src/a.py", "def f(x):\n    return x\n", f"a{i}"),
            file("src/a.py", "def f(x):\n    return x\n", f"a{i}"),  # duplicate entry
            file("docs/z/y.md", words(rng, 5), f"y{i}"),
        ]
        rows.append(
            {
                "repo_path": f"org/repo{i}",
                "repo_id": i,
                "commit_id": "c" * 40,
                "github_metadata": {"branch": "main", "stars": i},
                "num_files": len(files),
                "files": files,
            }
        )
    rows[2]["files"] = [file("big.txt", "y " * MAX_DOC_CHARS, "big")]  # one oversize file: skipped
    # Three files that fit the cap alone but not together: cut into two documents at a file boundary.
    rows[4]["files"] = [file(f"gen/f{k}.txt", f"{k} " * (MAX_DOC_CHARS // 5), f"g{k}") for k in range(3)]
    return rows


def write_raw(root: Path) -> Path:
    rng = np.random.default_rng(0)
    sources = []

    def add(name: str, rel: str, table: pa.Table, row_group_size: int) -> None:
        path = root / name / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, row_group_size=row_group_size)
        entry = next((s for s in sources if s["name"] == name), None)
        if entry is None:
            entry = {"name": name, "files": []}
            sources.append(entry)
        entry["files"].append({"path": rel, "size": path.stat().st_size})

    # Files listed out of order: the plan sorts them by path.
    add("web", "data/b.parquet", pa.table({"text": web_texts(rng), "id": [str(i) for i in range(30)]}), 4)
    add("web", "data/a.parquet", pa.table({"text": [words(rng, 40) for _ in range(9)]}), 3)
    add("extras", "train-0.parquet", pa.table({"content": [words(rng, 60) for _ in range(12)], "meta": ["m"] * 12}), 5)
    add("stack-v3", "data/part-0.parquet", pa.Table.from_pylist(stack_rows(rng)), 2)
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"sources": sources}))
    return manifest


@pytest.fixture(scope="module")
def raw(tmp_path_factory) -> tuple[Path, Path, Path]:
    base = tmp_path_factory.mktemp("raw")
    manifest = write_raw(base / "raw")
    return base / "raw", manifest, write_tokenizer(base / "tokenizer")


def plan_argv(raw, out: Path, *extra: str) -> list[str]:
    root, manifest, tokenizer = raw
    return [
        "plan",
        "--raw-root",
        str(root),
        "--manifest",
        str(manifest),
        "--tokenizer",
        str(tokenizer),
        "--out",
        str(out),
        "--max-part-tokens",
        "300",
        "--max-doc-chars",
        str(MAX_DOC_CHARS),
        *extra,
    ]


def tree_digest(path: Path) -> dict[str, str]:
    """sha256 of every file under ``path`` by relative path."""
    return {
        str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


@pytest.fixture(scope="module")
def built(raw, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("built") / "cache"
    assert ffc.main(plan_argv(raw, out)) == 0
    assert ffc.main(["build", "--plan", str(out / "plan.json"), "--workers", "3"]) == 0
    assert ffc.main(["finalize", "--plan", str(out / "plan.json")]) == 0
    return out


def test_plan_is_deterministic_and_packs_whole_row_groups(raw, tmp_path):
    assert ffc.main(plan_argv(raw, tmp_path / "a")) == 0
    assert ffc.main(plan_argv(raw, tmp_path / "b")) == 0
    plan_a, hash_a = ffc.load_plan(tmp_path / "a" / "plan.json")
    plan_b, hash_b = ffc.load_plan(tmp_path / "b" / "plan.json")
    assert (plan_a, hash_a) == (plan_b, hash_b)
    assert [s.name for s in plan_a.sources] == ["web", "extras", "stack-v3"]
    assert [(s.reader, s.column) for s in plan_a.sources] == [
        (ffc.ReaderKind.TEXT, "text"),
        (ffc.ReaderKind.TEXT, "content"),
        (ffc.ReaderKind.STACK_V3, "files"),
    ]
    assert [f.path for f in plan_a.source("web").files] == ["data/a.parquet", "data/b.parquet"]
    # Every row of every row group appears exactly once, in file and row order; row groups over the cap are cut into
    # row slices, so every part stays within it (a slice of a single row can be over).
    for source in plan_a.sources:
        units = [u for p in plan_a.parts if p.source == source.name for u in p.units]
        covered = [(f, g, r) for f, g, first, end in units for r in range(first, end)]
        assert covered == [
            (f, g, r)
            for f, file in enumerate(source.files)
            for g, rows in enumerate(file.row_group_rows)
            for r in range(rows)
        ]
    assert all(p.est_tokens <= 300 or p.rows == 1 for p in plan_a.parts)
    assert any(first > 0 for p in plan_a.parts for _, _, first, _ in p.units)
    assert len(plan_a.parts) > len(plan_a.sources)
    # Rerunning the same plan is a no-op; another plan over it is refused.
    assert ffc.main(plan_argv(raw, tmp_path / "a")) == 0
    with pytest.raises(SystemExit, match="holds another plan"):
        ffc.main(plan_argv(raw, tmp_path / "a", "--max-part-tokens", "1000"))


@pytest.mark.timeout(600)
def test_build_output_does_not_depend_on_workers_or_nodes(raw, built, tmp_path):
    one, nodes = tmp_path / "one", tmp_path / "nodes"
    for out in (one, nodes):
        assert ffc.main(plan_argv(raw, out)) == 0
    assert ffc.main(["build", "--plan", str(one / "plan.json"), "--workers", "1"]) == 0
    for node in ("0", "1"):
        argv = ["build", "--plan", str(nodes / "plan.json"), "--workers", "2", "--node-index", node, "--num-nodes", "2"]
        assert ffc.main(argv) == 0
    reference = tree_digest(built / "parts")
    assert tree_digest(one / "parts") == reference
    assert tree_digest(nodes / "parts") == reference


def stack_v3_reference(row: dict) -> list[str]:
    """datakit's document, cut greedily at its ``File:`` sections when over the cap, each piece under the header."""
    text = row_to_doc(row)["text"]
    if len(text) <= MAX_DOC_CHARS:
        return [text]
    header, *sections = re.split(r"\n\n(?=File: )", text)
    pieces: list[list[str]] = [[]]
    for section in sections:
        if pieces[-1] and len("\n\n".join([header, *pieces[-1], section])) > MAX_DOC_CHARS:
            pieces.append([])
        pieces[-1].append(section)
    return ["\n\n".join([header, *piece]) for piece in pieces]


def expected_documents(raw) -> list[list[int]]:
    """Every kept document of the fixture in plan order, encoded one at a time outside the builder."""
    root, manifest, tokenizer_dir = raw
    info = ffc.tokenizer_info(str(tokenizer_dir))
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    tokenizer.encode_special_tokens = True
    sources = {s["name"]: s for s in json.loads(manifest.read_text())["sources"]}
    documents = []
    for name in ("web", "extras", "stack-v3"):
        for file in sorted(sources[name]["files"], key=lambda f: f["path"]):
            table = pq.read_table(root / name / file["path"])
            if name == "stack-v3":
                rows = [stack_v3_reference(row) for row in table.to_pylist()]
            else:
                rows = [
                    [t] if t is not None else []
                    for t in table.column("text" if name == "web" else "content").to_pylist()
                ]
            for row in rows:
                for text in row:
                    if ffc.skip_reason(text, MAX_DOC_CHARS) is None:
                        documents.append(ffc.reference_builder_ids(tokenizer, text, info))
    return documents


def test_finalized_cache_reads_back_through_the_trainer(raw, built):
    documents = expected_documents(raw)
    cache = slurm_train.open_cache(str(built))
    assert cache.is_sharded
    assert len(cache) == len(documents)
    stream = np.concatenate([np.asarray(row["input_ids"]) for row in cache.get_batch_sync(range(len(cache)))])
    assert stream.dtype == np.int32
    assert stream.tolist() == [t for d in documents for t in d]
    assert cache.flat_field_length("input_ids") == len(stream)
    tokenizer = load_tokenizer(str(raw[2]))
    slurm_train.check_cache_tokens(cache, tokenizer, 1000)
    windows = slurm_train.training_windows(cache, 64, 0)
    assert windows == len(stream) // 64
    (window,) = TokenSeqDataset(cache, 64).as_sync_dataset().get_batch([windows - 1])
    assert window["input_ids"].tolist() == stream[(windows - 1) * 64 : windows * 64].tolist()

    manifest = json.loads((built / "manifest.json").read_text())
    assert manifest["documents"] == len(documents) and manifest["tokens"] == len(stream)
    assert manifest["sources"]["web"]["skipped_empty"] == 3
    assert manifest["sources"]["web"]["skipped_oversize"] == 1
    assert manifest["sources"]["stack-v3"]["skipped_oversize"] == 1
    assert manifest["sources"]["stack-v3"]["multi_doc_rows"] == 1
    assert manifest["sources"]["web"]["skipped_oversize_chars"] == MAX_DOC_CHARS + 1
    zarr = json.loads((built / "parts" / "part-00000" / "input_ids" / "data" / "zarr.json").read_text())
    assert zarr["data_type"] == "int32"


@pytest.mark.timeout(300)
def test_check_passes_and_names_each_difference(built, capsys):
    argv = [
        "check",
        "--plan",
        str(built / "plan.json"),
        "--sample-docs",
        "200",
        "--sample-units",
        "100",
        "--seq-len",
        "64",
        "--model-vocab-size",
        "1000",
    ]
    assert ffc.main(argv) == 0
    out = capsys.readouterr().out
    assert "CHECK PASSED" in out
    table = out.split("(a) sampled documents")[1].split("(a')")[0].splitlines()
    header = table[1].split()
    web = dict(zip(header, next(line for line in table if line.startswith("web")).split(), strict=True))
    # Every web unit is sampled whole: each kept document differs from Levanter's by the separator, the one
    # with literals by its special tokens; empty, whitespace-only and null texts are skipped, as is the oversize one.
    assert web["special_literal"] == "1"
    assert web["skipped_empty"] == "3" and web["skipped_oversize"] == "1"
    assert web["eos_separator"] != "0"
    assert web["builder_mismatch"] == web["unexplained"] == "0"


def test_check_fails_on_a_corrupted_part(raw, built, tmp_path):
    out = tmp_path / "cache"
    shutil.copytree(built, out)
    # Swap one token of the first document for another valid id: only the id gate can see it.
    cache = TreeCache.load(str(out / "parts" / "part-00000"), ffc.CACHE_EXEMPLAR)
    field = cache.store.tree["input_ids"]
    field.data[1].write(np.int32(int(field.data[1].read().result()) + 1)).result()
    argv = [
        "check",
        "--plan",
        str(out / "plan.json"),
        "--sample-docs",
        "200",
        "--sample-units",
        "100",
        "--seq-len",
        "64",
        "--model-vocab-size",
        "1000",
    ]
    assert ffc.main(argv) == 1


def test_classify_names_unexplained_differences():
    assert ffc.classify([1, 5, 2], [1, 5, 2], [1, 5, 2], [1, 5, 2], False) == ffc.DocClass.IDENTICAL
    assert ffc.classify([1, 5, 2], [1, 5, 2], [1, 5, 9, 2], [1, 5, 2], False) == ffc.DocClass.EOS_SEPARATOR
    assert ffc.classify([1, 5, 2], [1, 5, 2], [1, 2, 9, 2], [1, 2, 2], True) == ffc.DocClass.SPECIAL_LITERAL
    assert ffc.classify([1, 5, 2], [1, 5, 2], [1, 6, 9, 2], [1, 6, 2], False) == ffc.DocClass.UNEXPLAINED
    assert ffc.classify([1, 5, 2], [1, 6, 2], [1, 5, 2], [1, 5, 2], False) == ffc.DocClass.BUILDER_MISMATCH


def test_stack_v3_documents_match_the_datakit_serialization():
    rows = stack_rows(np.random.default_rng(1))
    table = pa.Table.from_pylist(rows)
    batch = table.select(["repo_path", "files"]).to_batches()[0]
    expected = [stack_v3_reference(row) for row in rows]
    assert [len(d) for d in expected] == [1, 1, 1, 1, 2, 1]
    assert ffc.stack_v3_rows(batch, MAX_DOC_CHARS).rows == expected
    # A sliced batch (as pyarrow's batch reader yields) serializes the same rows.
    assert ffc.stack_v3_rows(batch.slice(2, 3), MAX_DOC_CHARS).rows == expected[2:5]
    # Cut documents are within the cap and hold every file once.
    assert all(len(d) <= MAX_DOC_CHARS for d in expected[4])
    assert sum(d.count("\nFile: ") for d in expected[4]) == 3


def test_stack_v3_null_contents_are_left_out_and_counted():
    rows = stack_rows(np.random.default_rng(1))[:2]
    rows[0]["files"][0]["content"] = None
    rows[1]["files"] = [dict(f, content=None) for f in rows[1]["files"]]
    batch = pa.Table.from_pylist(rows).select(["repo_path", "files"]).to_batches()[0]
    result = ffc.stack_v3_rows(batch, MAX_DOC_CHARS)
    assert result.null_files == 1 + len(rows[1]["files"])
    assert "None" not in result.rows[0][0] and "src/pkg/b.py" not in result.rows[0][0]
    assert result.rows[1] == []  # no file with content: the row is skipped as empty
    assert ffc.row_outcome(result.rows[1], MAX_DOC_CHARS)[1] == ffc.SkipReason.EMPTY


@pytest.mark.parametrize(
    "text",
    [
        "short",
        "a" * 25_000,
        "a" * 25_001,
        "a" * 24_999 + " " + "b" * 24_999,
        " " * 30_000 + "x" * 50_001 + "\n" * 25_000,
        ("w " * 7_000) + "z" * 60_000 + " end",
        "\t" * 25_000 + "\u00a0" * 3 + "q" * 26_000,
        ("x" * 24_000 + " ") * 3,
    ],
)
def test_split_for_tokenizer_matches_levanter(text):
    assert ffc.split_for_tokenizer(text) == _safe_split_for_tokenizer(text)


def test_max_files_per_source_keeps_the_first_files(raw, tmp_path):
    assert ffc.main(plan_argv(raw, tmp_path / "c", "--sources", "web", "--max-files-per-source", "1")) == 0
    plan, _ = ffc.load_plan(tmp_path / "c" / "plan.json")
    assert [f.path for f in plan.source("web").files] == ["data/a.parquet"]


def test_resume_skips_built_parts_and_rebuilds_stale_ones(raw, tmp_path):
    out = tmp_path / "cache"
    assert ffc.main(plan_argv(raw, out, "--sources", "extras")) == 0
    plan_path = str(out / "plan.json")
    assert ffc.main(["build", "--plan", plan_path, "--workers", "2"]) == 0
    before = tree_digest(out / "parts")
    mtimes = {p: p.stat().st_mtime_ns for p in (out / "parts").rglob("*")}

    # A stale part (another plan's .success) and a leftover temp dir from a killed run.
    (out / "parts" / "part-00001" / ".success").write_text("another-plan\n")
    (out / "parts" / ".tmp-part-00001.host.1.dead").mkdir()
    assert ffc.main(["build", "--plan", plan_path, "--workers", "2"]) == 0
    assert tree_digest(out / "parts") == before
    assert not list((out / "parts").glob(".tmp-*"))
    for path, mtime in mtimes.items():
        if path.exists() and "part-00001" not in str(path):
            assert path.stat().st_mtime_ns == mtime, f"{path} was rewritten"
    log = [json.loads(line) for line in (out / "logs" / "build-node0.jsonl").read_text().splitlines()]
    assert [e["status"] for e in log if "status" in e][-1:] == ["built"]
    parts = len(ffc.load_plan(plan_path)[0].parts)
    assert parts > 1 and log[-1]["built"] == 1 and log[-1]["skipped"] == parts - 1


def test_a_failed_part_fails_the_build_and_leaves_no_partial_output(raw, tmp_path):
    root = tmp_path / "raw"
    shutil.copytree(raw[0], root)
    out = tmp_path / "cache"
    argv = plan_argv((root, root / "manifest.json", raw[2]), out, "--sources", "web")
    assert ffc.main(argv) == 0
    plan, _ = ffc.load_plan(out / "plan.json")
    # Corrupt the second file after planning: its parts fail, the first file's still build.
    broken = root / "web" / "data" / "b.parquet"
    broken.write_bytes(b"\0" * broken.stat().st_size)
    assert ffc.main(["build", "--plan", str(out / "plan.json"), "--workers", "2"]) == 1
    web = plan.source("web")
    for part in plan.parts:
        reads_broken = any(web.files[unit[0]].path == "data/b.parquet" for unit in part.units)
        assert (out / "parts" / ffc.part_name(part.index)).exists() != reads_broken
    assert not list((out / "parts").glob(".tmp-*"))
    log = [json.loads(line) for line in (out / "logs" / "build-node0.jsonl").read_text().splitlines()]
    assert any(e.get("status") == "failed" and "b.parquet" in e["error"] for e in log)
    with pytest.raises(SystemExit, match="not built"):
        ffc.main(["finalize", "--plan", str(out / "plan.json"), "--missing-retries", "0"])


def test_a_ledger_that_does_not_commit_fails_the_part(raw, tmp_path, monkeypatch):
    out = tmp_path / "cache"
    assert ffc.main(plan_argv(raw, out, "--sources", "extras")) == 0
    plan, digest = ffc.load_plan(out / "plan.json")
    real_write = ffc.write_text_strict

    def failing_write(path: Path, text: str) -> None:
        if path.name == ffc.LEDGER_FILE:
            raise FileNotFoundError(path)
        real_write(path, text)

    monkeypatch.setattr(ffc, "write_text_strict", failing_write)
    with pytest.raises(FileNotFoundError):
        ffc.build_part(plan, digest, out, plan.parts[0], ffc.DocumentEncoder(plan.tokenizer))
    assert not (out / "parts" / "part-00000").exists()
    assert not list((out / "parts").glob(".tmp-*"))


def real_tokenizer_dir() -> str:
    path = os.environ.get(REAL_TOKENIZER_ENV)
    if not path:
        pytest.skip(f"set {REAL_TOKENIZER_ENV} to a tokenizer directory")
    return path


def test_encoder_differs_from_levanter_only_by_separator_and_literals():
    path = real_tokenizer_dir()
    info = ffc.tokenizer_info(path)
    tokenizer = load_tokenizer(path)
    levanter_path = TextLmDatasetFormat().build_preprocessor(tokenizer)
    texts = [t for t in web_texts(np.random.default_rng(0)) if ffc.skip_reason(t, MAX_DOC_CHARS) is None]
    texts += ["Code:\n```python\nx = 1\n```\n", "Ends with punctuation.\n\n", "tab\tseparated\t", "x" * 26_000]
    data, lengths = ffc.DocumentEncoder(info).encode(texts)
    ours = np.split(data, np.cumsum(lengths)[:-1])
    for text, ids in zip(texts, ours, strict=True):
        trainer = levanter_path([{"text": text}])[0]["input_ids"]
        assert ids[0] == info.bos_id == trainer[0] and ids[-1] == info.eos_id == trainer[-1]
        if BOS in text or EOS in text:
            assert EOS in tokenizer.decode(ids.tolist()[1:-1]) and info.eos_id not in ids[1:-1]
            continue
        assert ids.tolist() == [info.bos_id, *tokenizer.encode(text), info.eos_id]
        if not text[-1].isspace():
            # Levanter encodes text + " " + EOS: the same ids with the space token before EOS.
            assert trainer == [*ids.tolist()[:-1], tokenizer.encode(" ")[0], info.eos_id]
