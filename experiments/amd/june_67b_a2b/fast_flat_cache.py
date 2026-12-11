# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the token cache ``slurm_train.py`` reads (``--data-cache-dir``) from raw parquet, fast. Fork overlay only.

Four steps, each a subcommand::

    python -m experiments.amd.june_67b_a2b.fast_flat_cache plan --raw-root R --manifest R/manifest.json \\
        --tokenizer TOKDIR --out OUT [--sources a,b] [--max-part-tokens 100_000_000]
    python -m experiments.amd.june_67b_a2b.fast_flat_cache build --plan OUT/plan.json --workers N \\
        [--node-index i --num-nodes n]
    python -m experiments.amd.june_67b_a2b.fast_flat_cache finalize --plan OUT/plan.json
    python -m experiments.amd.june_67b_a2b.fast_flat_cache check --plan OUT/plan.json [--sample-docs 2000]

``plan`` lists the sources in manifest order, their files sorted by path and every parquet row group, cuts a row
group whose estimate is over ``--max-part-tokens`` into equal row slices, and packs consecutive units (row groups or
slices) of one source into parts of at most ``--max-part-tokens`` tokens, estimated from the text column's
uncompressed bytes. ``build`` tokenizes the parts whose index is
``node_index`` modulo ``num_nodes`` in ``--workers`` single-threaded processes and writes each part once, as a stock
Levanter cache (``TreeStore``, zarr3, blosc zstd, int32 ids, int64 offsets), to ``OUT/parts/part-NNNNN``. ``finalize``
writes the sharded top-level ledger ``OUT/shard_ledger.json`` that lists the parts in plan order (no token data is
copied) and ``OUT/manifest.json``. ``OUT`` is then the flat cache: ``--data-cache-dir OUT``.

Each document is ``[BOS] + ids(text) + [EOS]``, with ids from Hugging Face ``tokenizers``' ``encode_batch_fast``
without special tokens. Choices that make these ids differ from Levanter's ``BatchTokenizer`` (the path the
FineWeb-Edu cache of ``make_fineweb_mini.py`` came from), all reported by ``check``:

- No separator before EOS. ``BatchTokenizer`` encodes ``text + " " + eos_token``, so its documents end
  ``[..., 220, EOS]`` (or a merged whitespace token); ``slurm_train.py``'s contract is ``[BOS, text, EOS]``.
- Special-token literals in the text (``<|end_of_text|>`` ...) are encoded as plain text
  (``Tokenizer.encode_special_tokens``), so data cannot inject control tokens; ``BatchTokenizer`` turns them into
  control ids.
- Levanter's split of homogeneous runs over 25,000 characters (``_safe_split_for_tokenizer``) is kept, so those ids
  match the trainer path. Marin's ``long_string_workaround`` (split every 10,000 characters) is not: it changes ids
  and only protects memory, which ``max_doc_chars`` bounds instead.
- No normalization; empty and whitespace-only documents, and documents over ``max_doc_chars`` characters, are skipped
  and counted (rows and characters).

Stack v3 repositories are serialized as Marin's datakit does (``stack_v3.row_to_doc``), except that files with a null
content are left out (datakit writes ``None``), and a repository over ``max_doc_chars`` characters is cut at file
boundaries into several documents, each under the ``Repository:`` header, instead of being dropped whole.
"""

import argparse
import bisect
import concurrent.futures
import dataclasses
import hashlib
import itertools
import json
import logging
import math
import multiprocessing
import os
import re
import resource
import shutil
import socket
import sys
import time
import traceback
import uuid
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from levanter.store.cache import CACHE_LAYOUT_SHARDED, CacheLedger, CacheMetadata, TreeCache, _validate_sharded_ledger
from levanter.store.jagged_array import PreparedBatch
from levanter.store.tree_store import TreeStore
from levanter.tokenizers import _MAX_HOMOGENEOUS_RUN_CHARS
from tokenizers import Tokenizer

logger = logging.getLogger("fast_flat_cache")

# Bump whenever the ids, the document layout or the on-disk format change: it is part of the plan hash, so parts
# built by older code are rebuilt.
FORMAT_VERSION = 2
FIELD = "input_ids"
CACHE_EXEMPLAR = {FIELD: np.zeros((0,), dtype=np.int32)}
TOKEN_DTYPE = np.int32
LEDGER_FILE = "shard_ledger.json"
PLAN_FILE = "plan.json"
MANIFEST_FILE = "manifest.json"
PARTS_DIR = "parts"
LOGS_DIR = "logs"
SUCCESS_FILE = ".success"
PART_STATS_FILE = "stats.json"
TMP_PREFIX = ".tmp-"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")

DEFAULT_MAX_PART_TOKENS = 100_000_000
# Text bytes per token used only to size parts; the Llama-3 BPE gives about 4.3 on English web text, less on code.
DEFAULT_BYTES_PER_TOKEN = 4.0
# Longer documents are skipped (and counted): bounds a worker's tokenizer memory (one 8M-character document is
# about 2-3M tokens, a few hundred MB of Rust encodings).
DEFAULT_MAX_DOC_CHARS = 8_000_000
# Rows per pyarrow batch (a Stack v3 row is a whole repository, up to ~100 MB), and documents / characters per
# encode_batch_fast call: bound a worker's transient memory.
READ_BATCH_ROWS = 1024
STACK_V3_READ_BATCH_ROWS = 64
ENCODE_BATCH_DOCS = 1024
ENCODE_BATCH_CHARS = 16_000_000
FOOTER_READ_THREADS = 32
# A node's build rebuilds its process pool this many times when a worker dies (OOM kill), then fails what is left.
POOL_RESTARTS = 2
# finalize looks again for parts another node built, which NFS attribute caching can hide for a while.
DEFAULT_FINALIZE_MISSING_RETRIES = 4
FINALIZE_MISSING_WAIT = 30.0
# Per-process environment of build workers: one Rayon thread, no tokenizers thread pool.
WORKER_ENV = {"RAYON_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}

# Stack v3 repository serialization, as marin.datakit.download.stack_v3.row_to_doc writes it.
STACK_V3_REPOSITORY_HEADER = "Repository:"
STACK_V3_FILE_HEADER = "File:"
STACK_V3_UNKNOWN_FILE_PATH = "(unknown path)"
STACK_V3_SEPARATOR = "\n\n"
STACK_V3_COLUMNS = (
    "repo_path",
    "files.list.element.file_path",
    "files.list.element.content_id",
    "files.list.element.content",
)
STACK_V3_TEXT_COLUMN_PATH = "files.list.element.content"
TEXT_COLUMNS = ("text", "content")

# check: Marin's datakit normalize caps whitespace runs at this many characters (make_fineweb_mini.py's clean()).
NORMALIZE_MAX_WHITESPACE_RUN = 128
DEFAULT_CHECK_UNITS_PER_SOURCE = 8
CHECK_LONGEST_ROWS_PER_ROW_GROUP = 2
CHECKED_DOCUMENTS = 1024


class ReaderKind(StrEnum):
    TEXT = "text"
    STACK_V3 = "stack_v3"


class DocClass(StrEnum):
    """How a sampled document's builder ids compare with the trainer-path tokenization (``check``)."""

    IDENTICAL = "identical"
    EOS_SEPARATOR = "eos_separator"
    SPECIAL_LITERAL = "special_literal"
    SKIPPED_EMPTY = "skipped_empty"
    SKIPPED_OVERSIZE = "skipped_oversize"
    BUILDER_MISMATCH = "builder_mismatch"
    CONTROL_ID = "control_id"
    """A special-token id inside a document (between its BOS and EOS)."""
    UNEXPLAINED = "unexplained"


FAILING_CLASSES = (DocClass.BUILDER_MISMATCH, DocClass.CONTROL_ID, DocClass.UNEXPLAINED)

# Levanter's _OVERLONG_RUN_RE anchored at run starts: the same matches (each match starts at a run boundary, because
# the previous one ends at a run end), but each run is scanned once, not once per position (quadratic on runs just
# under the cap, e.g. minified code).
_OVERLONG_RUN_RE = re.compile(rf"(?<!\s)\s{{{_MAX_HOMOGENEOUS_RUN_CHARS},}}|(?<!\S)\S{{{_MAX_HOMOGENEOUS_RUN_CHARS},}}")


class SkipReason(StrEnum):
    EMPTY = "empty"
    OVERSIZE = "oversize"


@dataclasses.dataclass(frozen=True)
class TokenizerInfo:
    path: str
    sha256: dict[str, str]
    bos_id: int
    eos_id: int
    vocab_size: int
    special_tokens: list[str]


@dataclasses.dataclass(frozen=True)
class PlanOptions:
    max_part_tokens: int
    bytes_per_token: float
    max_doc_chars: int


@dataclasses.dataclass(frozen=True)
class SourceFile:
    path: str
    """Path under ``<raw_root>/<source>``, as the manifest lists it."""
    size: int
    row_group_rows: list[int]
    row_group_text_bytes: list[int]


@dataclasses.dataclass(frozen=True)
class Source:
    name: str
    reader: ReaderKind
    column: str
    files: list[SourceFile]


@dataclasses.dataclass(frozen=True)
class Part:
    index: int
    source: str
    units: list[tuple[int, int, int, int]]
    """(file index within the source, row group, first row, end row) in read order; rows are within the row group."""
    rows: int
    est_tokens: int


@dataclasses.dataclass(frozen=True)
class Plan:
    format_version: int
    raw_root: str
    tokenizer: TokenizerInfo
    options: PlanOptions
    sources: list[Source]
    parts: list[Part]

    def source(self, name: str) -> Source:
        for source in self.sources:
            if source.name == name:
                return source
        raise KeyError(name)

    def file_path(self, source: Source, file_index: int) -> str:
        return os.path.join(self.raw_root, source.name, source.files[file_index].path)


def plan_hash(plan: Plan) -> str:
    return hashlib.sha256(_canonical_json(dataclasses.asdict(plan)).encode()).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def plan_from_dict(raw: dict) -> Plan:
    return Plan(
        format_version=raw["format_version"],
        raw_root=raw["raw_root"],
        tokenizer=TokenizerInfo(**raw["tokenizer"]),
        options=PlanOptions(**raw["options"]),
        sources=[
            Source(
                name=s["name"],
                reader=ReaderKind(s["reader"]),
                column=s["column"],
                files=[SourceFile(**f) for f in s["files"]],
            )
            for s in raw["sources"]
        ],
        parts=[
            Part(
                index=p["index"],
                source=p["source"],
                units=[(int(f), int(g), int(a), int(b)) for f, g, a, b in p["units"]],
                rows=p["rows"],
                est_tokens=p["est_tokens"],
            )
            for p in raw["parts"]
        ],
    )


def load_plan(plan_path: str | Path) -> tuple[Plan, str]:
    """The plan and its hash; refuses a plan file whose recorded hash does not match its content."""
    raw = json.loads(Path(plan_path).read_text())
    recorded = raw.pop("plan_hash")
    raw.pop("created_utc", None)
    plan = plan_from_dict(raw)
    computed = plan_hash(plan)
    if computed != recorded:
        raise ValueError(f"{plan_path}: recorded plan hash {recorded} != content hash {computed}")
    if plan.format_version != FORMAT_VERSION:
        raise ValueError(f"{plan_path}: format version {plan.format_version}, this builder writes {FORMAT_VERSION}")
    return plan, computed


# ---------------------------------------------------------------------------------------------------------------
# Small I/O helpers


def write_text_strict(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (temp file, fsync, rename) and read it back; any failure raises."""
    tmp = path.with_name(f"{TMP_PREFIX}{path.name}.{uuid.uuid4().hex}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if path.read_text() != text:
        raise OSError(f"{path} does not read back as written")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def part_name(index: int) -> str:
    return f"part-{index:05d}"


def part_dir(out: Path, index: int) -> Path:
    return out / PARTS_DIR / part_name(index)


def part_is_done(directory: Path, expected_hash: str) -> bool:
    success = directory / SUCCESS_FILE
    if not success.is_file() or not (directory / LEDGER_FILE).is_file():
        return False
    return success.read_text().strip() == expected_hash


def _peak_rss_reset() -> None:
    """Reset this process's peak RSS (VmHWM), so each part reports its own peak. Linux only; best effort."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        pass


def _peak_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ---------------------------------------------------------------------------------------------------------------
# Tokenizer


def tokenizer_info(tokenizer_dir: str) -> TokenizerInfo:
    directory = Path(tokenizer_dir).resolve()
    hashes = {name: file_sha256(directory / name) for name in TOKENIZER_FILES}
    config = json.loads((directory / "tokenizer_config.json").read_text())
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    def special_id(key: str) -> int:
        token = config.get(key)
        if isinstance(token, dict):
            token = token["content"]
        if token is None:
            raise ValueError(f"{directory}/tokenizer_config.json has no {key}")
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"{key} {token!r} is not in {directory}/tokenizer.json")
        return token_id

    special = sorted(token.content for token in tokenizer.get_added_tokens_decoder().values() if token.special)
    return TokenizerInfo(
        path=str(directory),
        sha256=hashes,
        bos_id=special_id("bos_token"),
        eos_id=special_id("eos_token"),
        vocab_size=tokenizer.get_vocab_size(with_added_tokens=True),
        special_tokens=special,
    )


def verify_tokenizer(info: TokenizerInfo) -> None:
    for name, expected in info.sha256.items():
        actual = file_sha256(Path(info.path) / name)
        if actual != expected:
            raise ValueError(f"{info.path}/{name} changed since the plan: sha256 {actual} != {expected}")


def split_for_tokenizer(text: str) -> list[str]:
    """Levanter's ``_safe_split_for_tokenizer`` (homogeneous runs capped at 25,000 characters), in linear time."""
    if len(text) <= _MAX_HOMOGENEOUS_RUN_CHARS:
        return [text]
    parts: list[str] = []
    last = 0
    for m in _OVERLONG_RUN_RE.finditer(text):
        if m.start() > last:
            parts.append(text[last : m.start()])
        run = m.group()
        for i in range(0, len(run), _MAX_HOMOGENEOUS_RUN_CHARS):
            parts.append(run[i : i + _MAX_HOMOGENEOUS_RUN_CHARS])
        last = m.end()
    if last < len(text):
        parts.append(text[last:])
    return parts or [text]


class DocumentEncoder:
    """Encodes documents as ``[BOS] + ids + [EOS]`` int32 runs with ``encode_batch_fast``.

    Special-token literals are encoded as text. Texts over 25,000 characters are split exactly as Levanter's
    ``HfMarinTokenizer.encode_batch`` splits them (homogeneous runs capped at 25,000 characters).
    """

    def __init__(self, info: TokenizerInfo):
        self.tokenizer = Tokenizer.from_file(os.path.join(info.path, "tokenizer.json"))
        self.tokenizer.encode_special_tokens = True
        self.bos_id = info.bos_id
        self.eos_id = info.eos_id

    def encode(self, texts: Sequence[str]) -> tuple[np.ndarray, list[int]]:
        """The documents' tokens concatenated, and each document's length (BOS and EOS included)."""
        pieces: list[str] = []
        owners: list[int] = []
        for doc_index, text in enumerate(texts):
            if len(text) <= _MAX_HOMOGENEOUS_RUN_CHARS:
                pieces.append(text)
                owners.append(doc_index)
                continue
            for piece in split_for_tokenizer(text):
                pieces.append(piece)
                owners.append(doc_index)
        encodings = self.tokenizer.encode_batch_fast(pieces, add_special_tokens=False)

        flat: list[int] = []
        lengths: list[int] = []
        previous = -1
        start = 0
        for owner, encoding in zip(owners, encodings, strict=True):
            if owner != previous:
                if previous >= 0:
                    flat.append(self.eos_id)
                    lengths.append(len(flat) - start)
                start = len(flat)
                flat.append(self.bos_id)
                previous = owner
            flat.extend(encoding.ids)
        if previous >= 0:
            flat.append(self.eos_id)
            lengths.append(len(flat) - start)
        if len(lengths) != len(texts):
            raise AssertionError(f"encoded {len(lengths)} documents from {len(texts)} texts")
        return np.array(flat, dtype=TOKEN_DTYPE), lengths


# ---------------------------------------------------------------------------------------------------------------
# Readers


def _stack_v3_directory_block_dfs(files: list[dict]) -> list[dict]:
    """Files ordered directory by directory, depth first (``stack_v3._directory_block_dfs``; a null path counts as
    a file at the repository root, where Marin's version raises)."""
    files_by_directory: dict[tuple[str, ...], list[dict]] = {}
    child_directories: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for file in files:
        directory = PurePosixPath(file["file_path"] or "").parts[:-1]
        files_by_directory.setdefault(directory, []).append(file)
        for depth in range(len(directory)):
            child_directories.setdefault(directory[:depth], set()).add(directory[: depth + 1])

    ordered: list[dict] = []
    pending: list[tuple[str, ...]] = [()]
    while pending:
        directory = pending.pop()
        ordered.extend(
            sorted(files_by_directory.get(directory, []), key=lambda f: PurePosixPath(f["file_path"] or "").name)
        )
        pending.extend(sorted(child_directories.get(directory, ()), reverse=True))
    return ordered


def stack_v3_documents(repo_path: str, files: list[dict], max_doc_chars: int) -> tuple[list[str], int]:
    """One repository as Marin's datakit serializes it (``stack_v3.row_to_doc``): files deduplicated by (path, content
    id), ordered by directory, each under a ``File:`` header after a ``Repository:`` header.

    Files with a null content are left out; their count is returned. A repository over ``max_doc_chars`` characters
    becomes several documents, cut at file boundaries, each starting with the ``Repository:`` header (a single file
    over the cap stays one document, which is then skipped as oversize). No document when no file has content.
    """
    unique: dict[tuple[Any, Any], dict] = {}
    null_files = 0
    for file in files:
        if file["content"] is None:
            null_files += 1
            continue
        unique.setdefault((file["file_path"], file["content_id"]), file)
    if not unique:
        return [], null_files
    header = f"{STACK_V3_REPOSITORY_HEADER} {repo_path}"
    documents: list[str] = []
    chunk: list[str] = []
    size = len(header)
    for file in _stack_v3_directory_block_dfs(list(unique.values())):
        section = f"{STACK_V3_FILE_HEADER} {file['file_path'] or STACK_V3_UNKNOWN_FILE_PATH}\n{file['content']}"
        added = len(STACK_V3_SEPARATOR) + len(section)
        if chunk and size + added > max_doc_chars:
            documents.append(STACK_V3_SEPARATOR.join([header, *chunk]))
            chunk, size = [], len(header)
        chunk.append(section)
        size += added
    documents.append(STACK_V3_SEPARATOR.join([header, *chunk]))
    return documents, null_files


@dataclasses.dataclass(frozen=True)
class RowBatch:
    rows: list[list[str]]
    """Each row's documents: one for a text row (none for a null text), one or more for a Stack v3 repository."""
    null_files: int
    """Stack v3 files left out for a null content."""


def stack_v3_rows(batch: pa.RecordBatch, max_doc_chars: int) -> RowBatch:
    files = batch.column("files")
    lengths = pc.list_value_length(files).fill_null(0).to_numpy(zero_copy_only=False)
    flat = files.flatten()
    paths = pc.struct_field(flat, "file_path").to_pylist()
    content_ids = pc.struct_field(flat, "content_id").to_pylist()
    contents = pc.struct_field(flat, "content").to_pylist()
    rows = []
    null_files = 0
    position = 0
    for repo_path, count in zip(batch.column("repo_path").to_pylist(), lengths, strict=True):
        end = position + int(count)
        repo_files = [
            {"file_path": paths[i], "content_id": content_ids[i], "content": contents[i]} for i in range(position, end)
        ]
        documents, nulls = stack_v3_documents(repo_path, repo_files, max_doc_chars)
        rows.append(documents)
        null_files += nulls
        position = end
    return RowBatch(rows, null_files)


def read_unit_rows(
    parquet: pq.ParquetFile, path: str, unit: tuple[int, int, int, int], source: Source, max_doc_chars: int
) -> Iterator[RowBatch]:
    """Batches of the rows ``[first, end)`` of one row group, each row as its documents."""
    _, row_group, first, end = unit
    stack_v3 = source.reader == ReaderKind.STACK_V3
    columns = list(STACK_V3_COLUMNS) if stack_v3 else [source.column]
    offset = 0
    try:
        for batch in parquet.iter_batches(
            batch_size=STACK_V3_READ_BATCH_ROWS if stack_v3 else READ_BATCH_ROWS,
            row_groups=[row_group],
            columns=columns,
            use_threads=False,
        ):
            low, high = max(first - offset, 0), min(end - offset, batch.num_rows)
            offset += batch.num_rows
            if high > low:
                batch = batch.slice(low, high - low)
                if stack_v3:
                    yield stack_v3_rows(batch, max_doc_chars)
                else:
                    yield RowBatch([[t] if t is not None else [] for t in batch.column(0).to_pylist()], 0)
            if offset >= end:
                return
    except (OSError, pa.ArrowException) as exc:
        exc.add_note(f"reading {path} row group {row_group} rows {first}-{end}")
        raise


def skip_reason(text: str, max_doc_chars: int) -> SkipReason | None:
    if not text or text.isspace():
        return SkipReason.EMPTY
    if len(text) > max_doc_chars:
        return SkipReason.OVERSIZE
    return None


def row_outcome(documents: Sequence[str], max_doc_chars: int) -> tuple[list[str], SkipReason | None, int]:
    """A row's kept documents; why the row is skipped when none is kept; the characters of its oversize documents."""
    kept: list[str] = []
    oversize_chars = 0
    for document in documents:
        reason = skip_reason(document, max_doc_chars)
        if reason is None:
            kept.append(document)
        elif reason == SkipReason.OVERSIZE:
            oversize_chars += len(document)
    if kept:
        return kept, None, oversize_chars
    return kept, SkipReason.OVERSIZE if oversize_chars else SkipReason.EMPTY, oversize_chars


# ---------------------------------------------------------------------------------------------------------------
# plan


def infer_reader(schema: pa.Schema) -> tuple[ReaderKind, str]:
    """The reader for a source's parquet schema: Stack v3 repositories (``repo_path`` and a ``files`` list of
    structs with content), else the first string column of ``text``, ``content``."""
    names = schema.names
    if "files" in names and "repo_path" in names:
        files_type = schema.field("files").type
        if pa.types.is_list(files_type) and pa.types.is_struct(files_type.value_type):
            fields = {files_type.value_type.field(i).name for i in range(files_type.value_type.num_fields)}
            if {"file_path", "content_id", "content"} <= fields:
                return ReaderKind.STACK_V3, "files"
    for column in TEXT_COLUMNS:
        if column in names:
            column_type = schema.field(column).type
            if pa.types.is_string(column_type) or pa.types.is_large_string(column_type):
                return ReaderKind.TEXT, column
            raise ValueError(f"column {column} has type {column_type}, not string")
    raise ValueError(f"no text column ({', '.join(TEXT_COLUMNS)}) or Stack v3 files list in schema {names}")


def _column_path(reader: ReaderKind, column: str) -> str:
    return STACK_V3_TEXT_COLUMN_PATH if reader == ReaderKind.STACK_V3 else column


def _read_footer(path: str, expected_size: int) -> pq.FileMetaData:
    size = os.path.getsize(path)
    if size != expected_size:
        raise ValueError(f"{path}: {size} bytes, the manifest says {expected_size} (incomplete download?)")
    return pq.ParquetFile(path).metadata


def plan_source(raw_root: str, entry: dict, pool: concurrent.futures.Executor, max_files: int | None = None) -> Source:
    name = entry["name"]
    files = sorted(entry["files"], key=lambda f: f["path"])[:max_files]
    if not files:
        raise ValueError(f"source {name} lists no files")
    paths = [os.path.join(raw_root, name, f["path"]) for f in files]
    footers = list(pool.map(_read_footer, paths, [f["size"] for f in files]))
    reader, column = infer_reader(footers[0].schema.to_arrow_schema())
    column_path = _column_path(reader, column)
    planned = []
    for path, manifest_file, footer in zip(paths, files, footers, strict=True):
        if infer_reader(footer.schema.to_arrow_schema()) != (reader, column):
            raise ValueError(f"{path}: schema differs from the rest of source {name}")
        rows, text_bytes = [], []
        for rg in range(footer.num_row_groups):
            meta = footer.row_group(rg)
            rg_bytes = sum(
                meta.column(i).total_uncompressed_size
                for i in range(meta.num_columns)
                if meta.column(i).path_in_schema == column_path
            )
            if meta.num_rows and not rg_bytes:
                # The part sizes would be wrong: the text column is not where the reader expects it.
                raise ValueError(f"{path} row group {rg}: no column {column_path} in the footer")
            rows.append(meta.num_rows)
            text_bytes.append(rg_bytes)
        planned.append(SourceFile(manifest_file["path"], manifest_file["size"], rows, text_bytes))
    return Source(name=name, reader=reader, column=column, files=planned)


def row_group_units(
    file_index: int, row_group: int, rows: int, text_bytes: int, options: PlanOptions
) -> list[tuple[tuple[int, int, int, int], int, int]]:
    """A row group as (unit, rows, estimated tokens): whole, or cut into equal row slices when its estimate is over
    ``max_part_tokens`` (a worker then reads the row group and keeps its slice)."""
    estimate = math.ceil(text_bytes / options.bytes_per_token)
    slices = max(1, min(rows, math.ceil(estimate / options.max_part_tokens)))
    bounds = [rows * i // slices for i in range(slices + 1)]
    return [
        ((file_index, row_group, first, end), end - first, math.ceil(estimate * (end - first) / max(rows, 1)))
        for first, end in itertools.pairwise(bounds)
    ]


def pack_parts(sources: Sequence[Source], options: PlanOptions) -> list[Part]:
    """Consecutive units (row groups or row slices) of one source, in file and row order, while the estimate stays
    within ``max_part_tokens``."""
    parts: list[Part] = []

    for source in sources:
        units: list[tuple[int, int, int, int]] = []
        rows = 0
        tokens = 0

        def emit() -> None:
            parts.append(Part(len(parts), source.name, list(units), rows, tokens))  # noqa: B023

        for file_index, file in enumerate(source.files):
            for rg, (rg_rows, rg_bytes) in enumerate(zip(file.row_group_rows, file.row_group_text_bytes, strict=True)):
                for unit, unit_rows, estimate in row_group_units(file_index, rg, rg_rows, rg_bytes, options):
                    if units and tokens + estimate > options.max_part_tokens:
                        emit()
                        units, rows, tokens = [], 0, 0
                    units.append(unit)
                    rows += unit_rows
                    tokens += estimate
        if units:
            emit()
    return parts


def make_plan(
    raw_root: str,
    manifest: dict,
    tokenizer_dir: str,
    options: PlanOptions,
    sources: Sequence[str] | None,
    max_files_per_source: int | None = None,
) -> Plan:
    entries = manifest["sources"]
    names = [entry["name"] for entry in entries]
    if sources is not None:
        unknown = sorted(set(sources) - set(names))
        if unknown:
            raise ValueError(f"sources {unknown} are not in the manifest ({names})")
        entries = [entry for entry in entries if entry["name"] in set(sources)]
    with concurrent.futures.ThreadPoolExecutor(FOOTER_READ_THREADS) as pool:
        planned = [plan_source(raw_root, entry, pool, max_files_per_source) for entry in entries]
    return Plan(
        format_version=FORMAT_VERSION,
        raw_root=str(Path(raw_root).resolve()),
        tokenizer=tokenizer_info(tokenizer_dir),
        options=options,
        sources=planned,
        parts=pack_parts(planned, options),
    )


def cmd_plan(args: argparse.Namespace) -> int:
    out = Path(args.out)
    options = PlanOptions(
        max_part_tokens=args.max_part_tokens, bytes_per_token=args.bytes_per_token, max_doc_chars=args.max_doc_chars
    )
    manifest = json.loads(Path(args.manifest).read_text())
    sources = args.sources.split(",") if args.sources else None
    plan = make_plan(args.raw_root, manifest, args.tokenizer, options, sources, args.max_files_per_source)
    digest = plan_hash(plan)
    plan_path = out / PLAN_FILE
    if plan_path.exists():
        _, existing = load_plan(plan_path)
        if existing != digest:
            raise SystemExit(
                f"{plan_path} holds another plan ({existing}); this one is {digest}. Use a new --out, or delete "
                "the old plan and its parts on purpose."
            )
        logger.info("plan unchanged: %s", digest)
    out.mkdir(parents=True, exist_ok=True)
    document = {**dataclasses.asdict(plan), "plan_hash": digest, "created_utc": _utc_now()}
    write_text_strict(plan_path, json.dumps(document, indent=1) + "\n")
    for source in plan.sources:
        source_parts = [p for p in plan.parts if p.source == source.name]
        logger.info(
            "%s: reader %s(%s), %d files, %d row groups, %d rows, %d parts, ~%.2fB tokens",
            source.name,
            source.reader,
            source.column,
            len(source.files),
            sum(len(f.row_group_rows) for f in source.files),
            sum(p.rows for p in source_parts),
            len(source_parts),
            sum(p.est_tokens for p in source_parts) / 1e9,
        )
    logger.info(
        "plan %s: %d parts, ~%.1fB tokens -> %s",
        digest,
        len(plan.parts),
        sum(p.est_tokens for p in plan.parts) / 1e9,
        plan_path,
    )
    return 0


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------------------------
# build


@dataclasses.dataclass
class PartTokens:
    data: np.ndarray
    lengths: np.ndarray
    rows: int
    skipped_rows: dict[str, list[int]]
    multi_doc_rows: list[tuple[int, int]]
    """(row, documents) for the rows kept as more than one document (cut Stack v3 repositories)."""
    oversize_chars: int
    null_files: int
    text_chars: int
    encode_seconds: float


def tokenize_part(plan: Plan, part: Part, encoder: DocumentEncoder) -> PartTokens:
    """Read a part's units in order and encode every kept document."""
    source = plan.source(part.source)
    max_doc_chars = plan.options.max_doc_chars
    chunks: list[np.ndarray] = []
    lengths: list[int] = []
    skipped: dict[str, list[int]] = {reason.value: [] for reason in SkipReason}
    multi_doc_rows: list[tuple[int, int]] = []
    pending: list[str] = []
    pending_chars = 0
    text_chars = 0
    oversize_chars = 0
    null_files = 0
    encode_seconds = 0.0
    row = 0

    def flush() -> None:
        nonlocal pending_chars, encode_seconds
        if not pending:
            return
        start = time.perf_counter()
        data, doc_lengths = encoder.encode(pending)
        encode_seconds += time.perf_counter() - start
        chunks.append(data)
        lengths.extend(doc_lengths)
        pending.clear()
        pending_chars = 0

    for file_index, units in itertools.groupby(part.units, key=lambda unit: unit[0]):
        path = plan.file_path(source, file_index)
        try:
            parquet = pq.ParquetFile(path)
        except (OSError, pa.ArrowException) as exc:
            exc.add_note(f"opening {path}")
            raise
        with parquet:
            for unit in units:
                _, rg, first, end = unit
                unit_rows = 0
                for batch in read_unit_rows(parquet, path, unit, source, max_doc_chars):
                    null_files += batch.null_files
                    for documents in batch.rows:
                        kept, reason, row_oversize_chars = row_outcome(documents, max_doc_chars)
                        oversize_chars += row_oversize_chars
                        if reason is not None:
                            skipped[reason.value].append(row)
                        if len(kept) > 1:
                            multi_doc_rows.append((row, len(kept)))
                        for text in kept:
                            pending.append(text)
                            pending_chars += len(text)
                            text_chars += len(text)
                            if len(pending) >= ENCODE_BATCH_DOCS or pending_chars >= ENCODE_BATCH_CHARS:
                                flush()
                        row += 1
                        unit_rows += 1
                if unit_rows != end - first:
                    raise ValueError(f"{path} row group {rg}: read {unit_rows} rows, planned {end - first}")
    flush()
    if row != part.rows:
        raise AssertionError(f"part {part.index}: read {row} rows, planned {part.rows}")
    data = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=TOKEN_DTYPE)
    chunks.clear()
    return PartTokens(
        data,
        np.asarray(lengths, dtype=np.int64),
        row,
        skipped,
        multi_doc_rows,
        oversize_chars,
        null_files,
        text_chars,
        encode_seconds,
    )


def validate_documents(data: np.ndarray, lengths: np.ndarray, info: TokenizerInfo) -> int:
    """Every document starts with BOS and ends with EOS; every id is in the vocabulary. Returns the largest id."""
    if data.dtype != TOKEN_DTYPE:
        raise TypeError(f"token dtype {data.dtype}, expected {np.dtype(TOKEN_DTYPE)}")
    if int(lengths.sum()) != len(data):
        raise AssertionError(f"document lengths sum to {int(lengths.sum())}, {len(data)} tokens")
    if len(lengths) == 0:
        return -1
    if int(lengths.min()) < 2:
        raise AssertionError("a document is shorter than [BOS, EOS]")
    ends = np.cumsum(lengths)
    starts = ends - lengths
    if not np.all(data[starts] == info.bos_id) or not np.all(data[ends - 1] == info.eos_id):
        raise AssertionError("a document does not start with BOS or end with EOS")
    largest = int(data.max())
    if int(data.min()) < 0 or largest >= info.vocab_size:
        raise AssertionError(f"token ids span [{int(data.min())}, {largest}], vocabulary {info.vocab_size}")
    return largest


def write_part_store(directory: Path, data: np.ndarray, lengths: np.ndarray, metadata: dict) -> None:
    """One Levanter cache in ``directory``: the whole part written with one TensorStore write per array (no
    read-modify-write of a growing shard), then its ledger, verified on disk."""
    store = TreeStore.open(CACHE_EXEMPLAR, str(directory), mode="w", cache_metadata=True)
    if len(lengths):
        store.tree[FIELD].extend(PreparedBatch(data, np.cumsum(lengths), None))
    reread = TreeStore.open(CACHE_EXEMPLAR, str(directory), mode="r", cache_metadata=False).tree[FIELD]
    if reread.num_rows != len(lengths) or reread.data_size != len(data):
        raise OSError(f"{directory}: store holds {reread.num_rows} rows / {reread.data_size} tokens after the write")
    if len(data) and not np.array_equal(reread.data[0 : len(data)].read().result(), data):
        raise OSError(f"{directory}: the tokens do not read back as written")
    offsets = reread.offsets[0 : len(lengths) + 1].read().result()
    if len(lengths) and not (offsets[0] == len(lengths) and np.array_equal(offsets[1:], np.cumsum(lengths))):
        raise OSError(f"{directory}: the document offsets do not read back as written")
    ledger = CacheLedger(
        total_num_rows=len(lengths),
        shard_rows={"": len(lengths)},
        is_finished=True,
        finished_shards=[""],
        field_counts={FIELD: len(data)},
        metadata=CacheMetadata(metadata),
    )
    write_text_strict(directory / LEDGER_FILE, ledger.to_json())
    loaded = CacheLedger.load(str(directory))
    if loaded.total_num_rows != len(lengths) or loaded.field_counts != {FIELD: len(data)}:
        raise OSError(f"{directory}: ledger does not read back as written")


def build_part(plan: Plan, digest: str, out: Path, part: Part, encoder: DocumentEncoder) -> dict:
    """Build one part into a temp dir and rename it into place; returns its log record."""
    final = part_dir(out, part.index)
    if part_is_done(final, digest):
        return {"part": part.index, "source": part.source, "status": "skipped"}
    _peak_rss_reset()
    start = time.perf_counter()
    tokens = tokenize_part(plan, part, encoder)
    largest = validate_documents(tokens.data, tokens.lengths, plan.tokenizer)
    tokenized = time.perf_counter()

    tmp = final.parent / f"{TMP_PREFIX}{final.name}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        tmp.mkdir(parents=True)
        metadata = {"builder": __name__, "format_version": FORMAT_VERSION, "plan_hash": digest, "part": part.index}
        write_part_store(tmp, tokens.data, tokens.lengths, metadata)
        stats = {
            "part": part.index,
            "source": part.source,
            "rows": tokens.rows,
            "docs": len(tokens.lengths),
            "tokens": len(tokens.data),
            "text_chars": tokens.text_chars,
            "max_id": largest,
            "skipped_rows": tokens.skipped_rows,
            "multi_doc_rows": tokens.multi_doc_rows,
            "skipped_oversize_chars": tokens.oversize_chars,
            "stack_v3_null_content_files": tokens.null_files,
        }
        write_text_strict(tmp / PART_STATS_FILE, json.dumps(stats, sort_keys=True) + "\n")
        write_text_strict(tmp / SUCCESS_FILE, digest + "\n")
        if final.exists():
            shutil.rmtree(final)
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if not part_is_done(final, digest):
        raise OSError(f"{final} is not complete after the rename")
    seconds = time.perf_counter() - start
    return {
        "part": part.index,
        "source": part.source,
        "status": "built",
        "docs": len(tokens.lengths),
        "tokens": len(tokens.data),
        "est_tokens": part.est_tokens,
        "skipped_empty": len(tokens.skipped_rows[SkipReason.EMPTY]),
        "skipped_oversize": len(tokens.skipped_rows[SkipReason.OVERSIZE]),
        "skipped_oversize_chars": tokens.oversize_chars,
        "seconds": round(seconds, 3),
        "encode_seconds": round(tokens.encode_seconds, 3),
        "read_seconds": round(tokenized - start - tokens.encode_seconds, 3),
        "write_seconds": round(seconds - (tokenized - start), 3),
        "tok_per_s": round(len(tokens.data) / seconds) if seconds > 0 else None,
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "host": socket.gethostname(),
        "pid": os.getpid(),
    }


_WORKER: dict[str, Any] = {}


def _init_worker(plan_path: str) -> None:
    os.environ.update(WORKER_ENV)
    # One process per core: keep pyarrow's decode pool from starting a thread per core in every worker.
    pa.set_cpu_count(1)
    plan, digest = load_plan(plan_path)
    verify_tokenizer(plan.tokenizer)
    _WORKER.update(
        plan=plan,
        digest=digest,
        out=Path(plan_path).parent,
        encoder=DocumentEncoder(plan.tokenizer),
        parts={p.index: p for p in plan.parts},
    )


def _build_part_task(index: int) -> dict:
    try:
        return build_part(
            _WORKER["plan"], _WORKER["digest"], _WORKER["out"], _WORKER["parts"][index], _WORKER["encoder"]
        )
    except Exception as exc:
        # The traceback text survives the trip to the parent; the exception's own traceback object does not.
        raise RuntimeError(f"part {index} failed:\n{traceback.format_exc()}") from exc


def remove_stale_tmp_dirs(out: Path, indices: set[int]) -> int:
    parts = out / PARTS_DIR
    if not parts.is_dir():
        return 0
    removed = 0
    for entry in parts.iterdir():
        name = entry.name
        if not name.startswith(TMP_PREFIX + "part-"):
            continue
        index = int(name[len(TMP_PREFIX + "part-") :].split(".")[0])
        if index in indices:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
            removed += 1
    return removed


def cmd_build(args: argparse.Namespace) -> int:
    if not 0 <= args.node_index < args.num_nodes:
        raise SystemExit(f"--node-index {args.node_index} is not in [0, {args.num_nodes})")
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    plan_path = Path(args.plan).resolve()
    plan, digest = load_plan(plan_path)
    verify_tokenizer(plan.tokenizer)
    out = plan_path.parent
    mine = [p for p in plan.parts if p.index % args.num_nodes == args.node_index]
    todo = [p for p in mine if not part_is_done(part_dir(out, p.index), digest)]
    (out / PARTS_DIR).mkdir(exist_ok=True)
    (out / LOGS_DIR).mkdir(exist_ok=True)
    removed = remove_stale_tmp_dirs(out, {p.index for p in todo})
    log_path = out / LOGS_DIR / f"build-node{args.node_index}.jsonl"
    started = time.perf_counter()
    counts: Counter[str] = Counter({"skipped": len(mine) - len(todo)})
    tokens = 0

    with open(log_path, "a") as log:

        def record(entry: dict) -> None:
            log.write(json.dumps({"time": _utc_now(), **entry}, sort_keys=True) + "\n")
            log.flush()

        record(
            {
                "event": "start",
                "plan_hash": digest,
                "node_index": args.node_index,
                "num_nodes": args.num_nodes,
                "workers": args.workers,
                "parts": len(mine),
                "todo": len(todo),
                "stale_tmp_removed": removed,
                "host": socket.gethostname(),
            }
        )
        logger.info(
            "node %d/%d: %d parts, %d to build, %d workers",
            args.node_index,
            args.num_nodes,
            len(mine),
            len(todo),
            args.workers,
        )
        # Spawned workers inherit this environment: Rust tokenizers must see it before it starts its pool.
        os.environ.update(WORKER_ENV)
        context = multiprocessing.get_context("spawn")
        # Largest parts first, so the last ones to finish are small.
        pending = sorted(todo, key=lambda p: (-p.est_tokens, p.index))
        for attempt in range(POOL_RESTARTS + 1):
            if not pending:
                break
            last_attempt = attempt == POOL_RESTARTS
            broken: list[Part] = []
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(args.workers, len(pending)),
                mp_context=context,
                initializer=_init_worker,
                initargs=(str(plan_path),),
            ) as pool:
                futures = {pool.submit(_build_part_task, p.index): p for p in pending}
                for future in concurrent.futures.as_completed(futures):
                    part = futures[future]
                    try:
                        entry = future.result()
                    except concurrent.futures.process.BrokenProcessPool as exc:
                        # A worker died (OOM kill): every part still in the pool fails with it; build them again
                        # in a new pool.
                        if not last_attempt:
                            broken.append(part)
                            continue
                        entry = {"part": part.index, "source": part.source, "status": "failed", "error": repr(exc)}
                        logger.error("part %d failed: %r", part.index, exc)
                    except Exception as exc:  # recorded, then the exit code reports it
                        entry = {"part": part.index, "source": part.source, "status": "failed", "error": str(exc)}
                        logger.error("part %d failed: %s", part.index, exc)
                    counts[entry["status"]] += 1
                    tokens += entry.get("tokens", 0)
                    record(entry)
            if broken:
                record({"event": "pool_broken", "attempt": attempt, "parts_resubmitted": len(broken)})
                logger.error("a worker died; resubmitting %d parts in a new pool", len(broken))
            pending = sorted(broken, key=lambda p: (-p.est_tokens, p.index))
        seconds = time.perf_counter() - started
        summary = {
            "event": "end",
            "built": counts["built"],
            "skipped": counts["skipped"],
            "failed": counts["failed"],
            "tokens": tokens,
            "seconds": round(seconds, 1),
            "tok_per_s": round(tokens / seconds) if seconds > 0 else None,
        }
        record(summary)
    logger.info("node %d: %s", args.node_index, summary)
    return 1 if counts["failed"] else 0


# ---------------------------------------------------------------------------------------------------------------
# finalize


def _part_stats(out: Path, part: Part) -> dict:
    return json.loads((part_dir(out, part.index) / PART_STATS_FILE).read_text())


def _dir_bytes(path: Path) -> int:
    total = 0
    for entry in os.scandir(path):
        if entry.is_dir(follow_symlinks=False):
            total += _dir_bytes(Path(entry.path))
        else:
            total += entry.stat(follow_symlinks=False).st_size
    return total


def top_level_ledger(plan: Plan, stats: Sequence[dict], digest: str) -> CacheLedger:
    names = [f"{PARTS_DIR}/{part_name(p.index)}" for p in plan.parts]
    ledger = CacheLedger(
        total_num_rows=sum(s["docs"] for s in stats),
        shard_rows={name: s["docs"] for name, s in zip(names, stats, strict=True)},
        is_finished=True,
        finished_shards=names,
        field_counts={FIELD: sum(s["tokens"] for s in stats)},
        field_counts_by_shard={name: {FIELD: s["tokens"]} for name, s in zip(names, stats, strict=True)},
        layout=CACHE_LAYOUT_SHARDED,
        metadata=CacheMetadata(None),
    )
    _validate_sharded_ledger(ledger)
    return ledger


def cmd_finalize(args: argparse.Namespace) -> int:
    plan_path = Path(args.plan).resolve()
    plan, digest = load_plan(plan_path)
    out = plan_path.parent
    missing = [p.index for p in plan.parts if not part_is_done(part_dir(out, p.index), digest)]
    for _ in range(args.missing_retries):
        if not missing:
            break
        # Parts another node renamed into place can stay invisible here for a while (NFS attribute caching).
        logger.warning("%d parts not visible yet; looking again in %.0f s", len(missing), FINALIZE_MISSING_WAIT)
        time.sleep(FINALIZE_MISSING_WAIT)
        os.listdir(out / PARTS_DIR)
        missing = [i for i in missing if not part_is_done(part_dir(out, i), digest)]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(plan.parts)} parts are not built for plan {digest}: {missing[:20]}")

    stats = []
    for part in plan.parts:
        directory = part_dir(out, part.index)
        part_stats = _part_stats(out, part)
        ledger = CacheLedger.load(str(directory))
        if ledger.total_num_rows != part_stats["docs"] or ledger.field_counts != {FIELD: part_stats["tokens"]}:
            raise SystemExit(f"{directory}: ledger and stats.json disagree")
        if part_stats["rows"] != part.rows:
            raise SystemExit(f"{directory}: {part_stats['rows']} rows, planned {part.rows}")
        data_type = json.loads((directory / FIELD / "data" / "zarr.json").read_text())["data_type"]
        if data_type != np.dtype(TOKEN_DTYPE).name:
            raise SystemExit(f"{directory}: token data_type {data_type}, expected {np.dtype(TOKEN_DTYPE).name}")
        stats.append(part_stats)

    ledger = top_level_ledger(plan, stats, digest)
    write_text_strict(out / LEDGER_FILE, ledger.to_json())

    cache = TreeCache.load(str(out), CACHE_EXEMPLAR)
    documents, tokens = ledger.total_num_rows, ledger.field_counts[FIELD]
    if len(cache) != documents or cache.flat_field_length(FIELD) != tokens:
        raise SystemExit(f"{out}: the cache reads {len(cache)} documents / {cache.flat_field_length(FIELD)} tokens")
    if documents:
        first, last = cache.get_batch_sync([0, documents - 1])
        bos, eos = plan.tokenizer.bos_id, plan.tokenizer.eos_id
        if first[FIELD][0] != bos or last[FIELD][-1] != eos:
            raise SystemExit(f"{out}: first or last document lacks BOS/EOS")

    disk_bytes_by_part = [_dir_bytes(part_dir(out, p.index)) for p in plan.parts]
    sources = {}
    for source in plan.sources:
        rows = [
            (p, s, b) for p, s, b in zip(plan.parts, stats, disk_bytes_by_part, strict=True) if p.source == source.name
        ]
        source_tokens = sum(s["tokens"] for _, s, _ in rows)
        source_bytes = sum(b for _, _, b in rows)
        sources[source.name] = {
            "reader": f"{source.reader}({source.column})",
            "parts": len(rows),
            "rows": sum(s["rows"] for _, s, _ in rows),
            "docs": sum(s["docs"] for _, s, _ in rows),
            "tokens": source_tokens,
            "skipped_empty": sum(len(s["skipped_rows"][SkipReason.EMPTY]) for _, s, _ in rows),
            "skipped_oversize": sum(len(s["skipped_rows"][SkipReason.OVERSIZE]) for _, s, _ in rows),
            "skipped_oversize_chars": sum(s["skipped_oversize_chars"] for _, s, _ in rows),
            "text_chars": sum(s["text_chars"] for _, s, _ in rows),
            "multi_doc_rows": sum(len(s["multi_doc_rows"]) for _, s, _ in rows),
            "stack_v3_null_content_files": sum(s["stack_v3_null_content_files"] for _, s, _ in rows),
            "raw_bytes": sum(f.size for f in source.files),
            "chars_per_token": (
                round(sum(s["text_chars"] for _, s, _ in rows) / source_tokens, 3) if source_tokens else None
            ),
            "disk_bytes_per_token": round(source_bytes / source_tokens, 3) if source_tokens else None,
        }
    disk_bytes = sum(disk_bytes_by_part)
    manifest = {
        "format": "levanter sharded cache, flat documents [BOS] text [EOS], int32 input_ids",
        "builder": __name__,
        "format_version": FORMAT_VERSION,
        "plan_hash": digest,
        "tokenizer": plan.tokenizer.path,
        "tokenizer_sha256": plan.tokenizer.sha256,
        "bos_id": plan.tokenizer.bos_id,
        "eos_id": plan.tokenizer.eos_id,
        "max_token_id": max(s["max_id"] for s in stats),
        "options": dataclasses.asdict(plan.options),
        "documents": documents,
        "tokens": tokens,
        "parts": len(plan.parts),
        "disk_bytes": disk_bytes,
        "disk_bytes_per_token": round(disk_bytes / tokens, 3) if tokens else None,
        "sources": sources,
        "created_utc": _utc_now(),
    }
    write_text_strict(out / MANIFEST_FILE, json.dumps(manifest, indent=1) + "\n")
    logger.info(
        "finalized %s: %d documents, %d tokens, %d parts, %.2f bytes/token",
        out,
        documents,
        tokens,
        len(plan.parts),
        manifest["disk_bytes_per_token"] or 0,
    )
    for name, source in sources.items():
        logger.info("  %s: %s", name, source)
    return 0


# ---------------------------------------------------------------------------------------------------------------
# check


@dataclasses.dataclass(frozen=True)
class SampledRow:
    source: str
    part: int
    row: int
    """Row within the part."""
    documents: list[str]
    """The row's documents as the reader gives them (before skipping)."""
    doc: int | None
    """Global index of the row's first kept document, None when the row was skipped."""
    skipped: SkipReason | None


class DocumentIndex:
    """Global index of a part row's first kept document, from the parts' stats (skipped and multi-document rows)."""

    def __init__(self, stats: Sequence[dict]):
        self.stats = stats
        self.part_starts = list(itertools.accumulate((s["docs"] for s in stats), initial=0))
        self._parts: dict[int, tuple[list[int], list[int], list[int]]] = {}

    def first_document(self, part: int, row: int) -> int:
        if part not in self._parts:
            part_stats = self.stats[part]
            skipped = sorted(r for rows in part_stats["skipped_rows"].values() for r in rows)
            multi = sorted((int(r), int(n)) for r, n in part_stats["multi_doc_rows"])
            extra = list(itertools.accumulate((n - 1 for _, n in multi), initial=0))
            self._parts[part] = (skipped, [r for r, _ in multi], extra)
        skipped, multi_rows, extra = self._parts[part]
        before = row - bisect.bisect_left(skipped, row) + extra[bisect.bisect_left(multi_rows, row)]
        return self.part_starts[part] + before


def sample_rows(
    plan: Plan,
    stats: Sequence[dict],
    sample_docs: int,
    seed: int,
    units_per_source: int = DEFAULT_CHECK_UNITS_PER_SOURCE,
) -> list[SampledRow]:
    """For each source: up to ``units_per_source`` random units (row groups or slices), and in each its
    longest rows plus random others, about ``sample_docs`` rows per source. Deterministic for a plan and seed."""
    index = DocumentIndex(stats)
    sampled: list[SampledRow] = []
    for source_index, source in enumerate(plan.sources):
        rng = np.random.default_rng([seed, source_index])
        units = [
            (part, position) for part in plan.parts if part.source == source.name for position in range(len(part.units))
        ]
        if not units:
            continue
        chosen = sorted(rng.choice(len(units), size=min(units_per_source, len(units)), replace=False))
        per_unit = max(1, math.ceil(sample_docs / len(chosen)))
        for choice in chosen:
            part, position = units[choice]
            unit = part.units[position]
            row_base = sum(end - first for _, _, first, end in part.units[:position])
            path = plan.file_path(source, unit[0])
            with pq.ParquetFile(path) as parquet:
                rows = [
                    documents
                    for batch in read_unit_rows(parquet, path, unit, source, plan.options.max_doc_chars)
                    for documents in batch.rows
                ]
            lengths = np.array([sum(len(d) for d in documents) for documents in rows])
            longest = list(np.argsort(-lengths, kind="stable")[:CHECK_LONGEST_ROWS_PER_ROW_GROUP])
            others = [i for i in rng.permutation(len(rows)) if i not in set(longest)]
            picks = sorted({int(i) for i in (longest + others)[:per_unit]})
            skipped = {
                row: SkipReason(reason)
                for reason, part_rows in stats[part.index]["skipped_rows"].items()
                for row in part_rows
            }
            for i in picks:
                row = row_base + i
                reason = skipped.get(row)
                doc = None if reason else index.first_document(part.index, row)
                sampled.append(SampledRow(source.name, part.index, row, rows[i], doc, reason))
    return sampled


def reference_builder_ids(tokenizer: Tokenizer, text: str, info: TokenizerInfo) -> list[int]:
    """The builder's ids recomputed one document at a time with ``Tokenizer.encode`` (not the batch path)."""
    ids = [info.bos_id]
    for piece in split_for_tokenizer(text):
        ids.extend(tokenizer.encode(piece, add_special_tokens=False).ids)
    ids.append(info.eos_id)
    return ids


def classify(
    ours: Sequence[int],
    builder_reference: Sequence[int],
    trainer_path: Sequence[int],
    trainer_path_without_separator: Sequence[int],
    has_special_literal: bool,
    control_ids: frozenset[int] = frozenset(),
) -> DocClass:
    """Explain the difference between our ids and the trainer path's (Levanter ``BatchTokenizer``)."""
    if list(ours) != list(builder_reference):
        return DocClass.BUILDER_MISMATCH
    if any(token in control_ids for token in ours[1:-1]):
        return DocClass.CONTROL_ID
    if list(ours) == list(trainer_path):
        return DocClass.IDENTICAL
    if list(ours) == list(trainer_path_without_separator):
        return DocClass.EOS_SEPARATOR
    if has_special_literal:
        return DocClass.SPECIAL_LITERAL
    return DocClass.UNEXPLAINED


def _print_table(title: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    widths = [max(len(str(x)) for x in column) for column in zip(header, *rows, strict=True)]
    print(f"\n{title}")
    print("  ".join(str(h).ljust(w) for h, w in zip(header, widths, strict=True)))
    for row in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(row, widths, strict=True)))


def cmd_check(args: argparse.Namespace) -> int:
    # The trainer's modules (model kernels, optimizer) load only here, never in the build workers. They are the ones
    # slurm_train.py imports, so check runs wherever the trainer does.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax  # noqa: PLC0415
    from levanter.data.text._batch_tokenizer import BatchTokenizer  # noqa: PLC0415
    from levanter.data.text.datasets import TokenSeqDataset  # noqa: PLC0415
    from levanter.data.text.formats import TextLmDatasetFormat  # noqa: PLC0415
    from levanter.schedule import BatchSchedule  # noqa: PLC0415
    from levanter.tokenizers import _safe_split_for_tokenizer, load_tokenizer  # noqa: PLC0415
    from levanter.utils.thread_utils import blocking_wait  # noqa: PLC0415

    from experiments.amd.june_67b_a2b import run_config, slurm_train  # noqa: PLC0415
    from experiments.june_tpu_67b_a2b.moe.train import build_train_dataset  # noqa: PLC0415

    if args.imports_only:
        print("check imports: OK")
        return 0
    plan_path = Path(args.plan).resolve()
    plan, digest = load_plan(plan_path)
    out = plan_path.parent
    info = plan.tokenizer
    verify_tokenizer(info)
    stats = [_part_stats(out, p) for p in plan.parts]
    failures: list[str] = []
    max_doc_chars = plan.options.max_doc_chars

    # (b) slurm_train's own BOS / EOS / largest-id check on the cache's first documents, then the same on the first
    # documents of every source, and the largest id of every part against the model's vocabulary.
    model_vocab = args.model_vocab_size or run_config.preset("full", None)[0].vocab_size
    cache = slurm_train.open_cache(str(out))
    tokenizer = load_tokenizer(info.path)
    slurm_train.check_cache_tokens(cache, tokenizer, model_vocab)
    doc_starts = DocumentIndex(stats).part_starts
    gate_b = []
    for source in plan.sources:
        indices = [i for i, p in enumerate(plan.parts) if p.source == source.name]
        first, docs = doc_starts[indices[0]], sum(stats[i]["docs"] for i in indices)
        documents = cache.get_batch_sync(range(first, first + min(CHECKED_DOCUMENTS, docs)))
        bos_ok = all(int(d[FIELD][0]) == info.bos_id for d in documents)
        eos_ok = all(int(d[FIELD][-1]) == info.eos_id for d in documents)
        largest = max(stats[i]["max_id"] for i in indices)
        gate_b.append(
            (source.name, len(documents), bos_ok, eos_ok, largest, largest < min(model_vocab, info.vocab_size))
        )
        if not (bos_ok and eos_ok and largest < min(model_vocab, info.vocab_size)):
            failures.append(f"gate b: {source.name}")
    _print_table(
        f"(b) BOS {info.bos_id} / EOS {info.eos_id} / largest id (tokenizer {info.vocab_size}, model {model_vocab}); "
        "slurm_train.check_cache_tokens passed",
        ("source", "first_docs", "bos_ok", "eos_ok", "max_id_all_parts", "max_id_ok"),
        gate_b,
    )

    # (a) ids of sampled documents against the trainer-path tokenization.
    sampled = sample_rows(plan, stats, args.sample_docs, args.seed, args.sample_units)
    plain = Tokenizer.from_file(os.path.join(info.path, "tokenizer.json"))
    plain.encode_special_tokens = True
    levanter_path = TextLmDatasetFormat().build_preprocessor(tokenizer)
    # Marin's tokenize() (marin.processing.tokenize._core.text_preprocessor): the same with long_string_workaround.
    marin_path = BatchTokenizer(tokenizer, long_string_workaround=True)
    specials = re.compile("|".join(re.escape(t) for t in info.special_tokens)) if info.special_tokens else None
    control_ids = frozenset(plain.token_to_id(t) for t in info.special_tokens)
    long_whitespace = re.compile(rf"\s{{{NORMALIZE_MAX_WHITESPACE_RUN + 1},}}")
    outcomes = [row_outcome(s.documents, max_doc_chars) for s in sampled]
    wanted = [
        s.doc + j
        for s, (kept, _, _) in zip(sampled, outcomes, strict=True)
        if s.doc is not None
        for j in range(len(kept))
    ]
    ours_by_doc = {doc: np.asarray(row[FIELD]) for doc, row in zip(wanted, cache.get_batch_sync(wanted), strict=True)}
    classes: dict[str, Counter[str]] = {source.name: Counter() for source in plan.sources}
    info_classes: dict[str, Counter[str]] = {source.name: Counter() for source in plan.sources}
    examples: dict[str, str] = {}
    for s, (kept, reason, _) in zip(sampled, outcomes, strict=True):
        counter = classes[s.source]
        if s.skipped is not None or reason is not None:
            doc_class = DocClass.SKIPPED_EMPTY if s.skipped == SkipReason.EMPTY else DocClass.SKIPPED_OVERSIZE
            counter[doc_class if reason == s.skipped else DocClass.BUILDER_MISMATCH] += 1
            continue
        assert s.doc is not None
        for j, text in enumerate(kept):
            ours = ours_by_doc[s.doc + j].tolist()
            trainer = levanter_path([{"text": text}])[0][FIELD]
            without_separator = [info.bos_id, *tokenizer.encode(text, add_special_tokens=False), info.eos_id]
            literal = bool(specials and specials.search(text))
            doc_class = classify(
                ours, reference_builder_ids(plain, text, info), trainer, without_separator, literal, control_ids
            )
            counter[doc_class] += 1
            if (doc_class in FAILING_CLASSES or doc_class == DocClass.SPECIAL_LITERAL) and doc_class not in examples:
                where = f"{s.source} part {s.part} row {s.row} doc {s.doc + j}"
                if doc_class == DocClass.SPECIAL_LITERAL:
                    match = specials.search(text) if specials else None
                    assert match is not None
                    context = text[max(0, match.start() - 40) : match.end() + 40]
                    examples[doc_class] = f"{where}: {context!r} -> {tokenizer.decode(ours[1:-1])[:200]!r}"
                else:
                    examples[doc_class] = f"{where}: {text[:200]!r}"
            marin = marin_path([{"text": text}])[0][FIELD]
            if list(marin) != list(trainer):
                info_classes[s.source]["marin_long_string_split" if len(text) > 10_000 else "marin_other"] += 1
            if long_whitespace.search(text):
                info_classes[s.source]["not_normalized_ws_run"] += 1
            if len(text) > _MAX_HOMOGENEOUS_RUN_CHARS and len(split_for_tokenizer(text)) > 1:
                info_classes[s.source]["safe_split_25k"] += 1
                if split_for_tokenizer(text) != _safe_split_for_tokenizer(text):
                    counter[DocClass.BUILDER_MISMATCH] += 1
        if len(kept) > 1:
            info_classes[s.source]["cut_repository"] += 1
    columns = [c.value for c in DocClass]
    _print_table(
        "(a) sampled documents vs Levanter BatchTokenizer ([BOS] + text + ' ' + EOS literal); failing classes: "
        + ", ".join(c.value for c in FAILING_CLASSES),
        ("source", *columns),
        [(name, *(counter[c] for c in columns)) for name, counter in classes.items()],
    )
    info_columns = (
        "marin_long_string_split",
        "marin_other",
        "not_normalized_ws_run",
        "safe_split_25k",
        "cut_repository",
    )
    _print_table(
        "(a') informational: Marin tokenize() (long_string_workaround) differs from Levanter; whitespace runs datakit "
        "normalize would cap; documents Levanter's 25k-run split applies to (we apply it too); Stack v3 repositories "
        "cut into several documents",
        ("source", *info_columns),
        [(name, *(counter[c] for c in info_columns)) for name, counter in info_classes.items()],
    )
    for name, counter in classes.items():
        for c in FAILING_CLASSES:
            if counter[c]:
                failures.append(f"gate a: {name} {c.value} x{counter[c]}")
    for doc_class, example in examples.items():
        print(f"  first {doc_class.value}: {example}")

    # (c) the training mixture slurm_train builds, on CPU.
    seq_len = args.seq_len
    train_windows = slurm_train.training_windows(cache, seq_len, 0)
    data = slurm_train.real_data_config(str(out), info.path, model_vocab, eval_sequences=0, train_windows=train_windows)
    dataset = build_train_dataset(
        data, max_seq_len=seq_len, batch_schedule=BatchSchedule(args.windows), key=jax.random.PRNGKey(args.data_seed)
    )
    mixed = blocking_wait(dataset.get_batch(list(range(args.windows))))
    stream = blocking_wait(TokenSeqDataset(cache, seq_len).get_batch(list(range(min(args.windows, train_windows)))))
    print(f"\n(c) {train_windows} windows of {seq_len} tokens ({train_windows * seq_len / 1e9:.3f}B tokens)")
    for label, windows in (
        ("mixture (shuffled, as trained)", [np.asarray(e.tokens) for e in mixed]),
        ("stream (unshuffled)", [w[FIELD] for w in stream]),
    ):
        for i, tokens in enumerate(windows):
            tokens = np.asarray(tokens)
            if tokens.shape != (seq_len,) or tokens.dtype != np.int32:
                failures.append(f"gate c: {label} window {i} has shape {tokens.shape} dtype {tokens.dtype}")
            bos, eos = int((tokens == info.bos_id).sum()), int((tokens == info.eos_id).sum())
            print(f"  {label} {i}: {bos} BOS, {eos} EOS: {tokenizer.decode(tokens[:48].tolist())!r}")

    if failures:
        print("\nCHECK FAILED: " + "; ".join(failures))
        return 1
    print(f"\nCHECK PASSED: plan {digest}")
    return 0


# ---------------------------------------------------------------------------------------------------------------
# CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="list row groups and pack them into parts")
    plan.add_argument("--raw-root", required=True, help="raw data root: <raw-root>/<source>/<manifest path>")
    plan.add_argument("--manifest", required=True, help="manifest.json: sources in order, each with its files")
    plan.add_argument("--tokenizer", required=True, help="tokenizer directory (tokenizer.json, tokenizer_config.json)")
    plan.add_argument("--out", required=True, help="output directory: the cache root slurm_train reads")
    plan.add_argument("--sources", help="comma-separated subset of the manifest's sources (manifest order is kept)")
    plan.add_argument("--max-part-tokens", type=int, default=DEFAULT_MAX_PART_TOKENS)
    plan.add_argument("--bytes-per-token", type=float, default=DEFAULT_BYTES_PER_TOKEN, help="sizes parts only")
    plan.add_argument(
        "--max-doc-chars",
        type=int,
        default=DEFAULT_MAX_DOC_CHARS,
        help="longer documents are skipped (Stack v3 repositories are cut at file boundaries first)",
    )
    plan.add_argument(
        "--max-files-per-source", type=int, help="only the first N files of each source, by path (smoke runs)"
    )
    plan.set_defaults(fn=cmd_plan)

    build = commands.add_parser("build", help="tokenize and write this node's parts")
    build.add_argument("--plan", required=True)
    build.add_argument("--workers", type=int, required=True, help="worker processes (one tokenizer thread each)")
    build.add_argument("--node-index", type=int, default=0)
    build.add_argument("--num-nodes", type=int, default=1)
    build.set_defaults(fn=cmd_build)

    finalize = commands.add_parser("finalize", help="write the top-level ledger and manifest.json")
    finalize.add_argument("--plan", required=True)
    finalize.add_argument(
        "--missing-retries",
        type=int,
        default=DEFAULT_FINALIZE_MISSING_RETRIES,
        help=f"look again for missing parts this many times, {FINALIZE_MISSING_WAIT:.0f} s apart",
    )
    finalize.set_defaults(fn=cmd_finalize)

    check = commands.add_parser("check", help="id, BOS/EOS and reader gates")
    check.add_argument("--plan", required=True)
    check.add_argument("--sample-docs", type=int, default=2000, help="sampled documents per source")
    check.add_argument(
        "--sample-units",
        type=int,
        default=DEFAULT_CHECK_UNITS_PER_SOURCE,
        help="random units (row groups or slices) read per source",
    )
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--model-vocab-size", type=int, help="default: the full June model's")
    check.add_argument("--seq-len", type=int, default=4096)
    check.add_argument("--windows", type=int, default=2, help="training windows to read back and print")
    check.add_argument("--data-seed", type=int, default=0)
    check.add_argument(
        "--imports-only", action="store_true", help="only import the trainer modules check needs, then exit"
    )
    check.set_defaults(fn=cmd_check)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
