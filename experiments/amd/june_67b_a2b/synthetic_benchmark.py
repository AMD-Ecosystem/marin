# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Time the AMD copy of the June 67B-A2B model on synthetic tokens on one or more Slurm nodes, without Fray or Iris.

The AMD counterpart of ``experiments/june_tpu_67b_a2b/moe/synthetic_benchmark.py``: the same presets, synthetic data
and report, on ``experiments/amd/june_67b_a2b``'s model and training loop. Every step sees fresh uniform-random
tokens, so the loss cannot fall below ln(vocab_size). No checkpoint is written. It logs the model FLOPs per example up
front and ends with the median step time from step 2 on, tokens/s, model TFLOP/s and MFU, the median wall step
(the time between consecutive steps' hooks, host work included), then each device's peak memory.

Fork overlay: ``--optimizer muonh`` times June's MuonH instead of flat Adam, built as ``slurm_train.py`` builds it
for a budget of the benchmark's steps (``slurm_train.optimizer_config``, no warmup, the ``--muonh-dense-*`` options);
``--learning-rate`` then replaces the heuristic's MuonH LR. The default ``--optimizer adamw`` is Adam at
``--learning-rate`` (3e-4), as before.

Fork overlay: with ``--eval-every N`` every N-th step from step 0 (and the last) also runs a forward-only held-out loss
(the step eval) on ``--eval-microbatches`` microbatches of separate random sequences (seed 1), so its loss is
about ln(vocab_size). The headline then covers the train-only steps, and a further line gives the eval steps' cost.

Example, two 8-GPU MI355X nodes, expert parallelism within each node and data parallelism across them::

    srun -N2 --ntasks-per-node=1 python experiments/amd/june_67b_a2b/synthetic_benchmark.py \\
        --size full --steps 30 --gpus-per-node 8 --expert-axis 8 --replica-axis 2 --batch-size 512 \\
        --microbatches 4 --zero1 --attention gpu_pallas_triton_flash --watch-interval 0

On the AMD fork (amd/snowball-mi355x), the "best7" configuration is the same command with
``--attention gpu_aiter_flash`` (jax-aiter) and ``RAGGED_DOT_IMPL=flydsl FLYDSL_GPU_ARCH=gfx950`` in the
environment (jax-flydsl), which also turns on the MoE's FlyDSL expert kernels; see the README.
"""

import argparse
import logging
from pathlib import Path

from fray.cluster import ResourceConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import DirectDatasetComponent, LmDataConfig
from levanter.optim.config import AdamConfig, OptimizerConfig
from levanter.tracker.json_logger import JsonLoggerConfig
from rigging.log_setup import configure_logging

from experiments.amd.june_67b_a2b import slurm_train
from experiments.amd.june_67b_a2b.model import W13_PARAM_ENV, w13_param
from experiments.amd.june_67b_a2b.run_config import (
    StepTimes,
    add_run_arguments,
    build_grug_trainer,
    build_model,
    build_trainer,
    eval_config,
    global_batch_size,
    initialize_distributed,
    log_run_config,
    shared_run_id,
    step_eval_sequences,
)
from experiments.amd.june_67b_a2b.train import GrugRunConfig, _run_grug_local
from experiments.june_tpu_67b_a2b.moe.synthetic_benchmark import log_model_flops, report_memory, synthetic_examples
from experiments.june_tpu_67b_a2b.moe.train import _compute_flops

# The training examples' seed and the held-out ones': no held-out sequence is a training sequence.
TRAIN_SEED = 0
EVAL_SEED = 1
ADAMW_LEARNING_RATE = 3e-4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_arguments(parser)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--optimizer", choices=("adamw", "muonh"), default="adamw")
    parser.add_argument(
        "--learning-rate",
        type=float,
        help=f"Peak LR (default: {ADAMW_LEARNING_RATE} for adamw; MoeMuonHHeuristic's for muonh).",
    )
    slurm_train.add_muonh_arguments(parser)
    parser.add_argument("--log-dir", type=Path, default=Path("logs/amd-june-synthetic"))
    parser.add_argument("--run-id", help="Run id under --log-dir (default: size and timestamp).")
    return parser.parse_args(argv)


def optimizer_config(args: argparse.Namespace, *, batch_size: int, seq_len: int, hidden_dim: int) -> OptimizerConfig:
    """Flat Adam, or ``slurm_train``'s MuonH for a budget of ``--steps`` steps with no warmup."""
    if args.optimizer == "adamw":
        if args.muonh_dense_ns != "replicated":
            raise ValueError("--muonh-dense-ns is a MuonH option; --optimizer adamw has no Newton-Schulz")
        learning_rate = ADAMW_LEARNING_RATE if args.learning_rate is None else args.learning_rate
        return AdamConfig(learning_rate=learning_rate, warmup=0.0)
    if w13_param():
        # One fused gate|up leaf would be orthogonalized as one matrix, not as MuonH's two halves.
        raise ValueError(f"{W13_PARAM_ENV}=1 is not supported with --optimizer muonh")
    budget = argparse.Namespace(
        **vars(args), train_tokens=args.steps * batch_size * seq_len, warmup=0.0, min_lr_ratio=None
    )
    return slurm_train.optimizer_config(budget, batch_size=batch_size, seq_len=seq_len, hidden_dim=hidden_dim)


def build_run_config(args: argparse.Namespace) -> GrugRunConfig:
    """The benchmark's run: the command line's model and mesh on fresh random tokens, the chosen optimizer (flat Adam
    by default), no checkpoints."""
    model, default_mp = build_model(args)
    batch_size = global_batch_size(args)
    if args.steps * batch_size >= 2**16:
        raise ValueError(f"{args.steps} batches of {batch_size} sequences exceed the mixture block limit of 65535")
    run_id = shared_run_id(args, "amd-june")
    trainer = build_trainer(
        args,
        batch_size=batch_size,
        num_train_steps=args.steps,
        run_id=run_id,
        default_mp=default_mp,
        tracker=JsonLoggerConfig(),
        checkpointer=CheckpointerConfig(base_path=str(args.log_dir / run_id / "checkpoints")),
    )
    # One fresh example per sequence, and a mixture block exactly as long as the dataset so nothing repeats.
    examples = synthetic_examples(args.steps * batch_size, model.max_seq_len, model.vocab_size, TRAIN_SEED)
    datasets = {"train": ListAsyncDataset(examples)}
    held_out = step_eval_sequences(args, batch_size)
    if held_out:
        datasets["validation"] = ListAsyncDataset(
            synthetic_examples(held_out, model.max_seq_len, model.vocab_size, EVAL_SEED)
        )
    data = LmDataConfig(
        components={"synthetic": DirectDatasetComponent(datasets=datasets)},
        tokenizer="passthrough",
        vocab_size=model.vocab_size,
        mixture_block_size=len(examples),
    )
    return GrugRunConfig(
        model=model,
        data=data,
        resources=ResourceConfig(),
        optimizer=optimizer_config(args, batch_size=batch_size, seq_len=model.max_seq_len, hidden_dim=model.hidden_dim),
        trainer=build_grug_trainer(args, trainer, save_checkpoints=False),
        # Random tokens have no bytes to count, so no bits per byte.
        eval=eval_config(args, batch_size, compute_bpb=False),
    )


def main() -> None:
    args = parse_args()
    # The training loop sets up logging only once it starts; without this, the lines logged before it are dropped.
    configure_logging(logging.INFO)
    initialize_distributed(args)
    config = build_run_config(args)
    model, trainer = config.model, config.trainer.trainer
    batch_size = trainer.train_batch_size
    flops_per_example, flops_summary = _compute_flops(model_config=model)
    log_run_config(args, model, trainer, batch_size, flops_per_example)
    log_model_flops(flops_per_example, flops_summary)
    step_times = StepTimes(config.eval, trainer.num_train_steps)
    _run_grug_local(config, step_hooks=[step_times])
    step_times.log_summary(batch_size, model.max_seq_len, flops_per_example)
    report_memory()


if __name__ == "__main__":
    main()
