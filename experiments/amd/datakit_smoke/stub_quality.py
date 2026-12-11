# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""STUB-T: a random-weight stand-in for the pooled fast-transformer quality scorer (``pooled_junkgate2_marin``).

The real model lives only in Marin's private buckets. This writes a model dir that the reference quality step loads
and scores exactly as it would the real one, so the stage's cost is measured with the deployed architecture
(``train.DEPLOY_CONFIG``, ``max_tokens`` 512, ``final_pool`` mean, tokenizer ``marin-community/marin-tokenizer``) and
random weights:

- ``pooled_junkgate2.eqx`` + ``_remap.json`` + ``_meta.json``: as ``train._save_scorer`` writes them. The remap keeps
  every id of the tokenizer (the real remap keeps the ids seen twice in its labels), so the embedding table is an
  upper bound on the real one.
- ``calib_bme.json``: a global calibration whose cutpoints are the raw-score quintiles of the random model on
  ``--calib-docs`` documents of ``--calib-parquet``, so the quality buckets come out about uniform (the store's
  fan-out over quality buckets stays like production's). Scores carry no quality signal.

    python -m experiments.amd.datakit_smoke.stub_quality --out-dir D --tokenizer TOKDIR --calib-parquet P
"""

import argparse
import dataclasses
import json
import logging
import os

import equinox as eqx
import jax.random as jr
import numpy as np
import pyarrow.parquet as pq
from levanter.tokenizers import load_tokenizer
from rigging.log_setup import configure_logging

from experiments.datakit.cluster.quality.fast_transformer.artifact import BUCKET_EDGES, MODEL_CALIB
from experiments.datakit.cluster.quality.fast_transformer.calibrate import YK, Calibration, Curve
from experiments.datakit.cluster.quality.fast_transformer.data import NUM_RESERVED, encode_texts
from experiments.datakit.cluster.quality.fast_transformer.model import FastTransformer, FastTransformerConfig
from experiments.datakit.cluster.quality.fast_transformer.scorer import (
    MODEL_EQX,
    MODEL_META,
    MODEL_REMAP,
    load_pooled_scorer,
    score_bme,
)
from experiments.datakit.cluster.quality.fast_transformer.train import DEPLOY_CONFIG, MAX_TOKENS, TOKENIZER

logger = logging.getLogger(__name__)

STUB_T_VERSION = "stub-t-random-v1"
"""Identity tag hashed into the quality step in place of ``pooled-junkgate2-marin``."""


def stub_config(vocab_size: int) -> FastTransformerConfig:
    return FastTransformerConfig(
        vocab_size=vocab_size, max_tokens=MAX_TOKENS, dropout=0.1, final_pool="mean", **DEPLOY_CONFIG
    )


def write_model(out_dir: str, tokenizer_vocab: int, seed: int) -> None:
    """Write the random model, the identity remap over the tokenizer's ids and the meta json."""
    os.makedirs(out_dir, exist_ok=True)
    remap = {raw: raw + NUM_RESERVED for raw in range(tokenizer_vocab)}
    config = stub_config(len(remap) + NUM_RESERVED)
    model = FastTransformer(config, key=jr.PRNGKey(seed))
    eqx.tree_serialise_leaves(os.path.join(out_dir, MODEL_EQX), model)
    with open(os.path.join(out_dir, MODEL_REMAP), "w") as fh:
        json.dump(remap, fh)
    with open(os.path.join(out_dir, MODEL_META), "w") as fh:
        json.dump({"tokenizer": TOKENIZER, "max_tokens": config.max_tokens, "config": dataclasses.asdict(config)}, fh)


def quintile_calibration(raw: np.ndarray) -> Calibration:
    """The calibration that maps the raw-score quintiles of ``raw`` onto ``BUCKET_EDGES``."""
    cuts = np.quantile(raw, [i / (len(BUCKET_EDGES) + 1) for i in range(1, len(BUCKET_EDGES) + 1)])
    if not np.all(np.diff(cuts) > 0) or cuts[0] <= 0.0 or cuts[-1] >= 1.0:
        raise ValueError(f"raw-score quintiles {cuts.tolist()} are not strictly inside (0, 1)")
    return Calibration(default=Curve(xk=[0.0, *cuts.tolist(), 1.0], yk=list(YK)))


def calibration_texts(parquet: str, text_field: str, n: int) -> list[str]:
    texts: list[str] = []
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=1024, columns=[text_field]):
        texts.extend(t for t in batch.column(text_field).to_pylist() if t)
        if len(texts) >= n:
            break
    return texts[:n]


def build(out_dir: str, tokenizer: str, calib_parquet: str, text_field: str, calib_docs: int, seed: int) -> dict:
    """Write a complete STUB-T model dir; return the calibration's bucket histogram on the calibration docs."""
    vocab = len(load_tokenizer(tokenizer).get_vocab())
    write_model(out_dir, vocab, seed)
    scorer = load_pooled_scorer(out_dir)
    ids = [
        np.asarray(x, dtype=np.int32)
        for x in encode_texts(tokenizer, calibration_texts(calib_parquet, text_field, calib_docs))
    ]
    raw = score_bme(scorer, ids)
    calibration = quintile_calibration(raw)
    with open(os.path.join(out_dir, MODEL_CALIB), "w") as fh:
        json.dump(calibration.to_json(), fh)
    buckets = np.bincount(np.digitize(calibration.apply(raw, None), BUCKET_EDGES), minlength=len(BUCKET_EDGES) + 1)
    info = {
        "version": STUB_T_VERSION,
        "seed": seed,
        "tokenizer_vocab": vocab,
        "calib_docs": len(ids),
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
        "bucket_counts": buckets.tolist(),
    }
    with open(os.path.join(out_dir, "STUB_T.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tokenizer", default=TOKENIZER, help="hub name or local dir of marin-community/marin-tokenizer")
    p.add_argument("--calib-parquet", required=True)
    p.add_argument("--text-field", default="text")
    p.add_argument("--calib-docs", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    configure_logging(logging.INFO)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    info = build(args.out_dir, args.tokenizer, args.calib_parquet, args.text_field, args.calib_docs, args.seed)
    logger.info("STUB-T in %s: %s", args.out_dir, info)


if __name__ == "__main__":
    main()
