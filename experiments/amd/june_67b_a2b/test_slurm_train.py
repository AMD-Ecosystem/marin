# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The AMD copy's real-data run (fork overlay): its config against the benchmark's, the token budget, the held-out
split for the step eval, and the data path on four CPU devices."""

import dataclasses
import datetime
import json
import sys

import haliax as hax
import jax
import numpy as np
import pytest
from haliax.partitioning import set_mesh
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import CheckpointRetention
from levanter.grug.sharding import compact_grug_mesh
from levanter.optim.config import AdamConfig
from levanter.schedule import BatchSchedule
from levanter.store.cache import SerialCacheWriter
from levanter.testing.devices import use_test_devices
from levanter.tracker.helpers import hparams_to_dict
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from experiments.amd.june_67b_a2b import model, slurm_train, synthetic_benchmark
from experiments.amd.june_67b_a2b.train import TrainOutcome
from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig
from experiments.june_tpu_67b_a2b.moe.train import GrugEvalConfig, build_train_dataset, build_train_loader

SEQ_LEN = 4096
BATCH = 512
BOS, EOS = 1, 2
CACHE_EXEMPLAR = {"input_ids": np.zeros((0,), dtype=np.int32)}
# best7's options on the AMD copy (expert kernels and loop are fixed in code).
BEST7_ARGV = (
    "--size",
    "full",
    "--expert-axis",
    "8",
    "--replica-axis",
    "2",
    "--batch-size",
    str(BATCH),
    "--microbatches",
    "4",
    "--zero1",
    "--attention",
    "gpu_aiter_flash",
    "--watch-interval",
    "0",
)
# A small batch and window keep these caches to tens of thousands of tokens: 4096 tokens a step.
SMALL_STEP = ("--batch-size", "16", "--seq-len", "256")


def write_tokenizer(path) -> str:
    """A five-token tokenizer with BOS and EOS, saved where Levanter's loader reads local tokenizers."""
    vocab = {"<unk>": 0, "<s>": BOS, "</s>": EOS, "hi": 3, "there": 4}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    path.mkdir()
    tokenizer.save(str(path / "tokenizer.json"))
    config = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}
    (path / "tokenizer_config.json").write_text(json.dumps(config))
    return str(path)


def write_document_cache(path, num_tokens: int, *, seed: int = 0) -> None:
    """A flat cache of documents laid out as the Marin preprocessor writes them: [BOS, text..., EOS]."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(10, 3000, num_tokens // 10)
    lengths = lengths[: np.searchsorted(np.cumsum(lengths + 2), num_tokens) + 1]
    docs = [np.concatenate([[BOS], rng.integers(3, 128_000, n), [EOS]]).astype(np.int32) for n in lengths]
    with SerialCacheWriter(str(path), CACHE_EXEMPLAR) as writer:
        writer.write_batch([{"input_ids": doc} for doc in docs])


def write_stream_cache(path, num_tokens: int, *, seed: int = 0) -> None:
    """A flat cache whose token stream is 0, 1, 2, ...: window i of a run holds exactly i * L ... (i + 1) * L - 1, so
    a batch row names the window it came from. Documents of random lengths, as in a real cache."""
    rng = np.random.default_rng(seed)
    stream = np.arange(num_tokens, dtype=np.int32)
    cuts = np.sort(rng.choice(np.arange(1, num_tokens), size=num_tokens // 1000, replace=False))
    with SerialCacheWriter(str(path), CACHE_EXEMPLAR) as writer:
        writer.write_batch([{"input_ids": doc} for doc in np.split(stream, cuts)])


def train_argv(tmp_path, cache_tokens: int, *extra: str) -> list[str]:
    """best7's command line as the training script takes it, on a fresh cache."""
    write_document_cache(tmp_path / "cache", cache_tokens)
    tokenizer = write_tokenizer(tmp_path / "tokenizer")
    return [*BEST7_ARGV, "--data-cache-dir", str(tmp_path / "cache"), "--tokenizer", tokenizer, *extra]


def test_training_runs_best7_with_the_benchmark_options(tmp_path):
    step_tokens = BATCH * SEQ_LEN
    argv = train_argv(tmp_path, step_tokens + 10_000, "--train-tokens", str(step_tokens), "--optimizer", "muonh")
    train = slurm_train.build_run_config(slurm_train.parse_args(argv))
    benchmark = synthetic_benchmark.build_run_config(
        synthetic_benchmark.parse_args([*BEST7_ARGV, "--steps", "1", "--run-id", train.trainer.trainer.id])
    )

    assert train.model == benchmark.model
    # Only the run's own settings differ: data, budget, optimizer, z-loss, checkpoints and their tracker.
    run_only = dict(save_checkpoints=False, data_seed=None, z_loss_weight=0.0, trainer=None)
    assert dataclasses.replace(train.trainer, **run_only) == dataclasses.replace(benchmark.trainer, **run_only)
    trainer_only = dict(num_train_steps=0, tracker=None, checkpointer=None, load_checkpoint=None, log_dir=None)
    assert dataclasses.replace(train.trainer.trainer, **trainer_only) == dataclasses.replace(
        benchmark.trainer.trainer, **trainer_only
    )
    assert train.trainer.trainer.num_train_steps == 1
    # The cache-backed config logs (log_configuration converts it to a dict first).
    hparams_to_dict(train)


@pytest.mark.parametrize(("optimizer", "extra"), [("muonh", []), ("adamw", ["--learning-rate", "3e-4"])])
def test_lr_schedule_ends_at_the_token_budget(tmp_path, optimizer, extra):
    budget = int(5.5 * 4096)  # not a whole number of steps: the last one is completed
    argv = train_argv(tmp_path, 8 * 4096, *SMALL_STEP, "--train-tokens", str(budget), "--optimizer", optimizer)
    run = slurm_train.build_run_config(slurm_train.parse_args([*argv, "--warmup", "2", *extra]))
    steps = run.trainer.trainer.num_train_steps
    assert steps == 6
    schedule = run.optimizer.lr_scheduler(steps)
    lrs = np.array([float(schedule(step)) for step in range(steps + 2)])
    peak, floor = run.optimizer.learning_rate, run.optimizer.learning_rate * run.optimizer.min_lr_ratio
    assert lrs[0] == 0 and lrs[2] == pytest.approx(peak)
    assert np.all(np.diff(lrs[2 : steps + 1]) < 0)
    assert lrs[steps] == pytest.approx(floor) and lrs[steps - 1] > floor
    assert lrs[steps + 1] == pytest.approx(floor)


def test_w13_compute_layout_trains_with_muonh_but_not_on_a_model_axis(tmp_path, monkeypatch):
    # MARIN_W13_PARAM fuses only the compute layout, so real-data runs take it with any optimizer (MuonH included);
    # a model axis would shard the fused 2I dimension, so it is refused there.
    monkeypatch.setenv(model.W13_PARAM_ENV, "1")
    argv = train_argv(tmp_path, 8 * 4096, *SMALL_STEP, "--train-tokens", str(4 * 4096), "--optimizer", "muonh")
    run = slurm_train.build_run_config(slurm_train.parse_args(argv))
    assert run.trainer.model_axis_size == 1

    build_grug_trainer = slurm_train.build_grug_trainer
    monkeypatch.setattr(
        slurm_train,
        "build_grug_trainer",
        lambda *a, **k: dataclasses.replace(build_grug_trainer(*a, **k), model_axis_size=2),
    )
    with pytest.raises(ValueError, match="model axis of 1"):
        slurm_train.build_run_config(slurm_train.parse_args(argv))
    monkeypatch.setenv(model.W13_PARAM_ENV, "0")
    assert slurm_train.build_run_config(slurm_train.parse_args(argv)).trainer.model_axis_size == 2


def test_muonh_dense_newton_schulz_options(tmp_path):
    argv = train_argv(tmp_path, 8 * 4096, *SMALL_STEP, "--train-tokens", str(4 * 4096), "--optimizer", "muonh")
    default = slurm_train.build_run_config(slurm_train.parse_args(argv)).optimizer
    assert (default.dense_orthogonalization, default.dense_ns_scope, default.dense_zero) == (
        "replicated",
        "intra_node",
        True,
    )
    packed = slurm_train.parse_args([*argv, "--muonh-dense-ns", "packed", "--muonh-dense-ns-scope", "all"])
    packed = slurm_train.build_run_config(packed).optimizer
    # Only the dense Newton-Schulz layout changes.
    assert packed == dataclasses.replace(default, dense_orthogonalization="packed", dense_ns_scope="all")
    unsharded = slurm_train.parse_args([*argv, "--muonh-dense-ns", "packed", "--no-muonh-dense-zero"])
    assert slurm_train.build_run_config(unsharded).optimizer.dense_zero is False
    assert default.dense_owner_tail is False
    owner = slurm_train.parse_args([*argv, "--muonh-dense-ns", "packed", "--muonh-dense-owner-tail"])
    assert slurm_train.build_run_config(owner).optimizer.dense_owner_tail is True
    assert default.expert_ns_fold_linear is False
    fold = slurm_train.parse_args([*argv, "--muonh-expert-ns-fold-linear"])
    assert slurm_train.build_run_config(fold).optimizer == dataclasses.replace(default, expert_ns_fold_linear=True)
    adamw = [*argv[:-1], "adamw", "--learning-rate", "3e-4", "--muonh-dense-ns", "packed"]
    with pytest.raises(ValueError, match="MuonH option"):
        slurm_train.build_run_config(slurm_train.parse_args(adamw))
    fold_adamw = [*argv[:-1], "adamw", "--learning-rate", "3e-4", "--muonh-expert-ns-fold-linear"]
    with pytest.raises(ValueError, match="MuonH option"):
        slurm_train.build_run_config(slurm_train.parse_args(fold_adamw))
    # The packed-only options are refused where nothing would read them (replicated MuonH, or AdamW).
    adamw = [*argv[:-1], "adamw", "--learning-rate", "3e-4"]
    for base in (argv, adamw):
        for option in ("--muonh-dense-owner-tail", "--no-muonh-dense-zero"):
            with pytest.raises(ValueError, match="need --muonh-dense-ns packed"):
                slurm_train.build_run_config(slurm_train.parse_args([*base, option]))


def test_benchmark_times_the_run_optimizer(tmp_path):
    # The benchmark's MuonH is the training run's for a budget of the benchmark's steps, with no warmup; its default
    # stays flat Adam at 3e-4.
    benchmark_argv = [*BEST7_ARGV, "--steps", "3", "--run-id", "bench"]
    adam = synthetic_benchmark.build_run_config(synthetic_benchmark.parse_args(benchmark_argv)).optimizer
    assert adam == AdamConfig(learning_rate=3e-4, warmup=0.0)
    with pytest.raises(ValueError, match="need --muonh-dense-ns packed"):
        synthetic_benchmark.build_run_config(
            synthetic_benchmark.parse_args([*benchmark_argv, "--muonh-dense-owner-tail"])
        )
    muonh_argv = [*benchmark_argv, "--optimizer", "muonh", "--muonh-dense-ns", "packed"]
    muonh = synthetic_benchmark.build_run_config(synthetic_benchmark.parse_args(muonh_argv)).optimizer
    step_tokens = BATCH * SEQ_LEN
    train_argv_ = train_argv(tmp_path, 3 * step_tokens + 10_000, "--train-tokens", str(3 * step_tokens))
    train_args = slurm_train.parse_args(
        [*train_argv_, "--optimizer", "muonh", "--warmup", "0", "--muonh-dense-ns", "packed"]
    )
    assert muonh == slurm_train.build_run_config(train_args).optimizer
    assert isinstance(muonh, GrugMoeMuonHConfig) and muonh.dense_orthogonalization == "packed"


def test_benchmark_times_muonh_with_the_w13_compute_layout(monkeypatch):
    # MARIN_W13_PARAM fuses only the compute layout, so the benchmark's MuonH (packed dense Newton-Schulz included) is
    # the same optimizer with it on: MuonH still steps the split gate and up halves.
    argv = [*BEST7_ARGV, "--steps", "3", "--run-id", "bench", "--optimizer", "muonh", "--muonh-dense-ns", "packed"]
    configs = {}
    for w13 in ("0", "1"):
        monkeypatch.setenv(model.W13_PARAM_ENV, w13)
        configs[w13] = synthetic_benchmark.build_run_config(synthetic_benchmark.parse_args(argv)).optimizer
    assert configs["1"] == configs["0"]
    assert isinstance(configs["1"], GrugMoeMuonHConfig) and configs["1"].dense_orthogonalization == "packed"


def test_budget_beyond_the_cache_is_refused(tmp_path):
    argv = train_argv(tmp_path, 4 * 4096 + 100, *SMALL_STEP, "--train-tokens", str(5 * 4096), "--optimizer", "muonh")
    with pytest.raises(ValueError, match="allow-data-repeat"):
        slurm_train.build_run_config(slurm_train.parse_args(argv))
    slurm_train.build_run_config(slurm_train.parse_args([*argv, "--allow-data-repeat"]))


def test_eval_holds_out_whole_microbatches_for_the_step_eval(tmp_path):
    # best7's 4 microbatches of a 16-sequence batch: --eval-microbatches 2 holds out 8 windows, which June's
    # GrugEvalConfig evaluates as the step eval with bits per byte.
    windows = 6 * 16 + 8
    argv = train_argv(
        tmp_path, windows * 256 + 100, *SMALL_STEP, "--train-tokens", str(6 * 4096), "--optimizer", "muonh"
    )
    run = slurm_train.build_run_config(slurm_train.parse_args([*argv, "--eval-every", "4", "--eval-microbatches", "2"]))
    assert run.eval == GrugEvalConfig(
        eval_batch_size=8, steps_per_eval=4, max_eval_batches=None, eval_ema=False, compute_bpb=True
    )
    assert run.data.num_validation_sequences == {slurm_train.TRAIN_COMPONENT: 8}
    # Without --eval-every nothing is held out, whatever --eval-microbatches says.
    run = slurm_train.build_run_config(slurm_train.parse_args([*argv, "--eval-microbatches", "2"]))
    assert run.eval is None and run.data.num_validation_sequences is None


def test_checkpoint_staging_budget_reaches_the_writer(tmp_path):
    argv = train_argv(tmp_path, 8 * 4096, *SMALL_STEP, "--train-tokens", str(4 * 4096), "--optimizer", "muonh")
    argv += ["--checkpoint-dir", str(tmp_path / "checkpoints")]
    default = slurm_train.build_run_config(slurm_train.parse_args(argv)).trainer.trainer.checkpointer.write
    staged = slurm_train.build_run_config(slurm_train.parse_args([*argv, "--checkpoint-staged-host-gib", "1.5"]))
    write = staged.trainer.trainer.checkpointer.write
    assert write == dataclasses.replace(default, max_staged_host_bytes=3 * 2**29)


@pytest.mark.parametrize(
    ("seq_len", "batch", "steps", "spare", "held_out"),
    [
        # Exactly the budget's windows (plus the held-out ones), so a repeat or an overlap cannot hide.
        (SEQ_LEN, 8, 4, 0, 8),
        # One whole 2048-sequence mixture block plus a partial one: the run may read only the whole block.
        (256, 64, 32, 80, 0),
    ],
)
def test_loader_yields_sharded_whole_windows_without_repeats(tmp_path, seq_len, batch, steps, spare, held_out):
    cache_dir = str(tmp_path / "cache")
    write_stream_cache(tmp_path / "cache", (steps * batch + spare + held_out) * seq_len)
    tokenizer = write_tokenizer(tmp_path / "tokenizer")
    train_windows = slurm_train.training_windows(slurm_train.open_cache(cache_dir), seq_len, held_out)
    assert slurm_train.usable_windows(train_windows) == steps * batch
    data = slurm_train.real_data_config(
        cache_dir, tokenizer, 1 << 24, eval_sequences=held_out, train_windows=train_windows
    )
    schedule = BatchSchedule(batch)

    def windows_from(loader, step: int, count: int) -> list[int]:
        windows = []
        batches = loader.iter_from_step(step)
        for _, example in zip(range(count), batches, strict=False):
            tokens = example.tokens
            assert tokens.shape == (batch, seq_len) and tokens.dtype == np.int32
            assert tokens.sharding.spec == P(("replica_dcn", "data", "expert"), None)
            weights = np.asarray(example.loss_weight)
            assert np.all(weights[:, :-1] == 1) and np.all(weights[:, -1] == 0)
            # Each of the 4 devices holds its own batch / 4 rows, and every row is one whole window of the stream.
            rows = [np.asarray(shard.data) for shard in tokens.addressable_shards]
            assert all(r.shape == (batch // 4, seq_len) for r in rows)
            rows = np.concatenate(rows)
            assert np.array_equal(rows, rows[:, :1] + np.arange(seq_len, dtype=np.int32))
            windows.extend(int(s) // seq_len for s in rows[:, 0])
        # Stop the prefetch thread: one still in a TensorStore read aborts interpreter teardown.
        batches.close()
        return windows

    with use_test_devices(4):
        mesh = compact_grug_mesh(expert_axis_size=2, replica_axis_size=2, model_axis_size=1)
        with set_mesh(mesh):
            dataset = build_train_dataset(data, max_seq_len=seq_len, batch_schedule=schedule, key=jax.random.PRNGKey(0))
            loader = build_train_loader(dataset, batch_schedule=schedule, mesh=mesh)
            windows = windows_from(loader, 0, steps)
            # A run resumed at step s reads the windows the uninterrupted run reads from step s.
            resumed = windows_from(loader, steps // 2, steps - steps // 2)
    assert len(windows) == steps * batch and len(set(windows)) == len(windows), "a window repeats"
    assert resumed == windows[steps // 2 * batch :]
    if held_out:
        held = data.validation_sets(hax.Axis("position", seq_len))[slurm_train.TRAIN_COMPONENT].as_sync_dataset()
        held = {int(held[i].tokens.array[0]) // seq_len for i in range(len(held))}
        assert len(held) == held_out and not held & set(windows), "eval windows overlap training windows"


@dataclasses.dataclass(frozen=True)
class LoopCall:
    num_train_steps: int
    preemption_retention: CheckpointRetention
    status_at_start: bool
    """Whether a status file existed when training started."""


def _status_run(tmp_path, monkeypatch, outcome, *extra_args):
    """main() on a 6-step budget with --checkpoint-dir, the training loop replaced by one that returns ``outcome``
    (None: the loop must not run). Returns the run's checkpoint directory and the loop's calls."""
    argv = train_argv(tmp_path, 8 * 4096, *SMALL_STEP, "--train-tokens", str(6 * 4096), "--optimizer", "muonh")
    argv += ["--checkpoint-dir", str(tmp_path / "ckpt"), "--run-id", "study-p0", "--log-dir", str(tmp_path / "logs")]
    argv += extra_args
    run_dir = tmp_path / "ckpt" / "study-p0"
    calls = []

    def fake_run(config, *, step_hooks):
        calls.append(
            LoopCall(
                config.trainer.trainer.num_train_steps,
                config.trainer.preemption_retention,
                (run_dir / slurm_train.STATUS_FILENAME).exists(),
            )
        )
        assert outcome is not None, "training ran although it was finished"
        return outcome

    monkeypatch.setattr(slurm_train, "_run_grug_local", fake_run)
    monkeypatch.setattr(sys, "argv", ["slurm_train.py", *argv])
    slurm_train.main()
    return run_dir, calls


def _write_checkpoint_metadata(path, step: int) -> None:
    path.mkdir(parents=True)
    (path / "metadata.json").write_text(
        json.dumps({"step": step, "timestamp": datetime.datetime.now().isoformat(), "is_temporary": False})
    )


@pytest.mark.parametrize(("preempted", "state"), [(True, "preempted"), (False, "finished")])
def test_main_writes_the_status_of_the_run(tmp_path, monkeypatch, preempted, state):
    step = 3 if preempted else 6
    run_dir, calls = _status_run(tmp_path, monkeypatch, TrainOutcome(step, preempted=preempted))

    assert calls == [LoopCall(6, CheckpointRetention.TEMPORARY, status_at_start=False)]
    assert json.loads((run_dir / slurm_train.STATUS_FILENAME).read_text()) == {"state": state, "step": step}
    assert sorted(p.name for p in run_dir.iterdir()) == [slurm_train.STATUS_FILENAME]


def test_main_exits_before_training_once_the_last_step_is_saved(tmp_path, monkeypatch):
    run_dir = tmp_path / "ckpt" / "study-p0"
    _write_checkpoint_metadata(run_dir / "step-6", 6)

    _, calls = _status_run(tmp_path, monkeypatch, None)

    assert calls == []
    assert json.loads((run_dir / slurm_train.STATUS_FILENAME).read_text()) == {"state": "finished", "step": 6}


def test_main_resumes_a_run_saved_before_the_last_step(tmp_path, monkeypatch):
    run_dir = tmp_path / "ckpt" / "study-p0"
    _write_checkpoint_metadata(run_dir / "step-4", 4)
    (run_dir / slurm_train.STATUS_FILENAME).write_text(json.dumps({"state": "preempted", "step": 4}))

    _, calls = _status_run(tmp_path, monkeypatch, TrainOutcome(6, preempted=False))

    # The earlier job's status is gone while this one trains.
    assert calls == [LoopCall(6, CheckpointRetention.TEMPORARY, status_at_start=False)]
    assert json.loads((run_dir / slurm_train.STATUS_FILENAME).read_text()) == {"state": "finished", "step": 6}


def test_main_passes_the_preemption_save_retention(tmp_path, monkeypatch):
    _, calls = _status_run(tmp_path, monkeypatch, TrainOutcome(3, preempted=True), "--preemption-save", "permanent")

    assert calls == [LoopCall(6, CheckpointRetention.PERMANENT, status_at_start=False)]
