# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The AMD June trainer on four CPU devices: microbatching and ZeRO-1 against the whole batch, and the training loop,
which dispatches step N+1 before it checks and logs step N."""

import collections
import concurrent.futures
import contextlib
import dataclasses
import datetime
import json
import logging
import os
import re
import socket
import subprocess
import sys
import textwrap
import threading

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
import pytest
from jax.sharding import PartitionSpec as P
from levanter.callbacks.state_adapter import StateCallbackRunner
from levanter.checkpoint import (
    Checkpointer,
    CheckpointInterval,
    CheckpointRetention,
    load_checkpoint,
    save_checkpoint,
)
from levanter.grug._moe import flydsl_expert
from levanter.grug.attention import AttentionMask
from levanter.grug.grug_moe import MOE_DROPPED_ASSIGNMENTS_METRIC, MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC
from levanter.grug.sharding import compact_grug_mesh
from levanter.optim.config import AdamConfig
from levanter.optim.muon import ScaleByMuonState
from levanter.testing.devices import use_test_devices
from levanter.utils.logging import LoadingTimeTrackerIterator

from experiments.amd.june_67b_a2b import losscheck_logging, train
from experiments.amd.june_67b_a2b import model as amd
from experiments.amd.june_67b_a2b.parallel import mark_batch_reduced
from experiments.june_tpu_67b_a2b.checkpointing import restore_grug_state_from_checkpoint
from experiments.june_tpu_67b_a2b.moe.adamh import ScaleByAdamHState
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig

CONFIG = GrugModelConfig(
    vocab_size=32,
    hidden_dim=128,
    intermediate_dim=16,
    shared_expert_intermediate_dim=16,
    num_experts=4,
    num_experts_per_token=2,
    num_layers=2,
    num_heads=2,
    num_kv_heads=1,
    head_dim=64,
    max_seq_len=8,
    sliding_window=4,
    capacity_factor=8.0,
    pooled_transport_capacity_factor=4.0,
    attention_implementation="reference",
    use_array_stacked_blocks=True,
    disable_pko=True,
)
NUM_STEPS = 4
POLICY = jmp.get_policy("f32")
# Float32 parameters and a bfloat16 compute copy, as the MI355X runs train.
MIXED_POLICY = jmp.get_policy("p=f32,c=bfloat16")
Batch = collections.namedtuple("Batch", "tokens loss_weight attn_mask")


@dataclasses.dataclass
class LoopRun:
    state: object
    hooks: list[tuple[int, float, bool]]
    model_hooks: list[tuple[int, float]]
    checkpoints: list[tuple[int, bool, float]] | None
    dispatched: int
    error: str | None
    outcome: train.TrainOutcome | None = None


class RecordingManager:
    """The checkpointer's write manager: counts the waits for the writes and their commits."""

    def __init__(self):
        self.waits = 0

    def wait_until_finished(self):
        self.waits += 1


class RecordingCheckpointer:
    """What a checkpointer reads: the step it is given and the state, which must still be live."""

    def __init__(self):
        self.saved = []
        self.requests = []
        self.waits = 0
        self._manager = RecordingManager()

    def on_step(self, *, tree, step, force=False):
        self.saved.append((step, force, float(jnp.sum(tree.params.token_embed))))

    def request_checkpoint(self, retention):
        self.requests.append(retention)

    def save_final_checkpoint(self, *, tree, step):
        self.on_step(tree=tree, step=step, force=True)

    def wait_until_finished(self):
        self.waits += 1


def _batches(nan_at_step=None, num_steps=NUM_STEPS):
    tokens = np.asarray(jax.random.randint(jax.random.key(1), (4, CONFIG.max_seq_len), 0, CONFIG.vocab_size))
    for step in range(num_steps):
        weight = np.ones(tokens.shape, np.float32)
        if step == nan_at_step:
            weight[0, 0] = np.nan
        yield Batch(np.roll(tokens, step, axis=0), weight, None)


@contextlib.contextmanager
def _compiled_trainer(num_steps=NUM_STEPS):
    optimizer = AdamConfig(learning_rate=1e-2, warmup=0.0).build(num_steps)
    with use_test_devices(4), jax.set_mesh(compact_grug_mesh(expert_axis_size=2)):
        step = train._make_train_step(optimizer, POLICY, z_loss_weight=0.0, ema_beta=None, microbatches=1, zero1=False)
        init = jax.jit(
            lambda key: train.initial_state(CONFIG, optimizer=optimizer, mp=POLICY, key=key, ema_beta=None, zero1=False)
        )
        yield step, lambda: init(jax.random.key(0))


@pytest.fixture(scope="module")
def trainer():
    """One compiled train step and the initial state, on four CPU devices."""
    with _compiled_trainer() as compiled:
        yield compiled


def _run_loop(
    trainer,
    *,
    nan_at_step=None,
    checkpoint=True,
    checkpointer=None,
    num_steps=NUM_STEPS,
    preemption_retention=CheckpointRetention.TEMPORARY,
):
    train_step, initial = trainer
    dispatched = []

    def counting_step(state, batch, *, compute_watch):
        dispatched.append(state.step)
        return train_step(state, batch, compute_watch=compute_watch)

    hooks, model_hooks = [], []
    runner = StateCallbackRunner(
        step_getter=lambda s: s.step,
        model_getter=lambda s: s.params,
        eval_model_getter=lambda s: s.params,
        opt_state_getter=lambda s: s.opt_state,
    )
    runner.add_hook(lambda info, force=False: hooks.append((info.step, info.loss, force)), every=1)
    # A hook that reads the model, as eval does: the loop finishes its steps before dispatching the next.
    runner.add_hook(
        lambda info, force=False: model_hooks.append((info.step, float(jnp.sum(info.model.token_embed)))), every=2
    )
    if checkpointer is None and checkpoint:
        checkpointer = RecordingCheckpointer()
    state, outcome, error = None, None, None
    try:
        state, outcome = train._train_loop(
            counting_step,
            initial(),
            LoadingTimeTrackerIterator(_batches(nan_at_step, num_steps)),
            num_train_steps=num_steps,
            state_callbacks=runner,
            checkpointer=checkpointer,
            watch_interval=0,
            step_timeout=None,
            diagnose_numerics=False,
            hooks_read_state=lambda step: (step + 1) % 2 == 0,
            preemption_retention=preemption_retention,
        )
    except FloatingPointError as e:
        error = str(e)
    return LoopRun(
        state=state,
        hooks=hooks,
        model_hooks=model_hooks,
        checkpoints=getattr(checkpointer, "saved", None),
        dispatched=len(dispatched),
        error=error,
        outcome=outcome,
    )


def test_pipelined_loop_trains_and_hooks_like_stepping_one_at_a_time(trainer):
    train_step, initial = trainer
    state, losses, embed_sums = initial(), [], []
    for batch in _batches():
        state, metrics, _ = train_step(state, batch, compute_watch=False)
        losses.append(float(metrics["train/loss"]))
        embed_sums.append(float(jnp.sum(state.params.token_embed)))

    run = _run_loop(trainer)

    for got, want in zip(jax.tree.leaves(run.state), jax.tree.leaves(state), strict=True):
        np.testing.assert_array_equal(got, want)
    # Every step hooked once in order with its own loss, then the forced call after the last.
    assert run.hooks == [(s, losses[s], False) for s in range(NUM_STEPS)] + [(NUM_STEPS - 1, losses[-1], True)]
    # The hook that reads the model saw the real state of the steps it is due on.
    assert run.model_hooks == [(1, embed_sums[1]), (3, embed_sums[3]), (3, embed_sums[3])]
    assert run.checkpoints == [(s + 1, False, embed_sums[s]) for s in range(NUM_STEPS)] + [
        (NUM_STEPS, True, embed_sums[-1])
    ]


def test_nonfinite_loss_raises_one_step_late_and_is_never_checkpointed(trainer):
    unchecked = _run_loop(trainer, nan_at_step=2, checkpoint=False)
    checked = _run_loop(trainer, nan_at_step=2)

    for run in (unchecked, checked):
        assert run.error.startswith("Non-finite Grug loss at step 3"), run.error
        # Steps 0 and 1 were hooked; step 2 was not.
        assert [s for s, *_ in run.hooks] == [0, 1]
    # Without a checkpointer, step 3 was dispatched before step 2's loss was fetched.
    assert unchecked.dispatched == 4
    # With one, step 2 is checked before its state can be saved: no state after the non-finite step is saved.
    assert checked.checkpoints is not None and [s for s, *_ in checked.checkpoints] == [1, 2]
    assert checked.dispatched == 3


def _preempt_at(monkeypatch, sync_step):
    """Make the preemption sync point fire at ``sync_step``, recording the steps the loop asked about."""
    asked = []

    def reached(step):
        asked.append(step)
        return step == sync_step

    monkeypatch.setattr(train.multihost_utils, "reached_preemption_sync_point", reached)
    return asked


@pytest.mark.parametrize("sync_step", [1, 2])
def test_preemption_saves_a_temporary_checkpoint_and_stops(trainer, monkeypatch, sync_step):
    asked = _preempt_at(monkeypatch, sync_step)
    checkpointer = RecordingCheckpointer()
    run = _run_loop(trainer, checkpointer=checkpointer)

    assert run.error is None
    assert run.outcome == train.TrainOutcome(sync_step, preempted=True)
    assert asked == list(range(1, sync_step + 1))
    assert run.dispatched == sync_step
    assert int(run.state.step) == sync_step
    # Every dispatched step was hooked, the pending one included; no forced hook after a preemption.
    assert [(s, force) for s, _, force in run.hooks] == [(s, False) for s in range(sync_step)]
    # The step's own on_step, then the temporary save request at the same step; no forced final save.
    assert [(s, force) for s, force, _ in checkpointer.saved] == [(s, False) for s in range(1, sync_step + 1)] + [
        (sync_step, False)
    ]
    assert checkpointer.requests == [train.CheckpointRetention.TEMPORARY]
    # Waits for the write and its commit only, not for the pruning that Checkpointer.wait_until_finished awaits.
    assert checkpointer._manager.waits == 1
    assert checkpointer.waits == 0


def test_preemption_save_is_temporary_and_written(trainer, monkeypatch, tmp_path):
    """With Levanter's checkpointer the save at the sync point is a complete temporary checkpoint."""
    _preempt_at(monkeypatch, 2)
    checkpointer = Checkpointer(tmp_path, save_interval=None, step_policies=[])
    run = _run_loop(trainer, checkpointer=checkpointer)

    assert run.outcome == train.TrainOutcome(2, preempted=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step-2"]
    metadata = json.loads((tmp_path / "step-2" / "metadata.json").read_text())
    assert metadata["step"] == 2 and metadata["is_temporary"] is True


@pytest.mark.parametrize("time_saves", [False, True])
def test_permanent_preemption_save_is_kept(trainer, monkeypatch, tmp_path, time_saves):
    """``preemption_retention`` permanent keeps the save at the sync point, promoting a time-based save of that step."""
    _preempt_at(monkeypatch, 2)
    interval = datetime.timedelta(microseconds=1) if time_saves else None
    checkpointer = Checkpointer(tmp_path, save_interval=interval, step_policies=[])
    run = _run_loop(trainer, checkpointer=checkpointer, preemption_retention=CheckpointRetention.PERMANENT)
    checkpointer.wait_until_finished()

    assert run.outcome == train.TrainOutcome(2, preempted=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step-2"]
    metadata = json.loads((tmp_path / "step-2" / "metadata.json").read_text())
    assert metadata["step"] == 2 and metadata["is_temporary"] is False


def test_preemption_save_does_not_wait_for_pruning(trainer, monkeypatch, tmp_path):
    """The loop returns once the save is committed, while process 0 still deletes the checkpoint it replaces."""
    _preempt_at(monkeypatch, 2)
    deleting, release = threading.Event(), threading.Event()
    delete = Checkpointer._do_rm_checkpoint

    def held_delete(self, path):
        deleting.set()
        release.wait(30)
        delete(self, path)

    monkeypatch.setattr(Checkpointer, "_do_rm_checkpoint", held_delete)
    # A temporary save at every step: step 2's save prunes step 1's.
    checkpointer = Checkpointer(tmp_path, save_interval=datetime.timedelta(microseconds=1), step_policies=[])
    run = _run_loop(trainer, checkpointer=checkpointer)

    assert run.outcome == train.TrainOutcome(2, preempted=True)
    # The deletion of step 1 is queued (or started) and held, so its checkpoint is still whole.
    assert deleting.wait(30) and (tmp_path / "step-1" / "metadata.json").exists()
    assert json.loads((tmp_path / "step-2" / "metadata.json").read_text())["is_temporary"] is True
    release.set()
    checkpointer.wait_until_finished()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step-2"]


def test_preemption_at_a_step_policy_save_keeps_that_save(trainer, monkeypatch, tmp_path):
    """A sync point at a step the policy already saved for good writes nothing more."""
    _preempt_at(monkeypatch, 2)
    checkpointer = Checkpointer(tmp_path, save_interval=None, step_policies=[CheckpointInterval(every=2)])
    run = _run_loop(trainer, checkpointer=checkpointer)

    assert run.outcome == train.TrainOutcome(2, preempted=True)
    metadata = json.loads((tmp_path / "step-2" / "metadata.json").read_text())
    assert metadata["is_temporary"] is False


def test_no_preemption_finishes_and_checks_every_step_but_the_last(trainer, monkeypatch):
    asked = _preempt_at(monkeypatch, None)
    run = _run_loop(trainer)

    assert run.outcome == train.TrainOutcome(NUM_STEPS, preempted=False)
    assert asked == list(range(1, NUM_STEPS))


def test_no_checkpointer_warns_at_the_preemption_sync_point_and_trains_on(trainer, monkeypatch, caplog):
    asked = _preempt_at(monkeypatch, 1)
    with caplog.at_level(logging.WARNING, logger=train.logger.name):
        run = _run_loop(trainer, checkpoint=False)

    assert run.outcome == train.TrainOutcome(NUM_STEPS, preempted=False)
    assert asked == list(range(1, NUM_STEPS))
    assert [r.getMessage() for r in caplog.records if "preemption sync point" in r.getMessage()] == [
        "preemption sync point at step 1 (SIGTERM): no checkpointer (--checkpoint-dir), training on until the job "
        "is killed"
    ]


# Run in a fresh process: jax.distributed (which arms JAX's SIGTERM notifier) must start before any backend.
_SIGTERM_RUN = """
import json, os, signal, sys
import jax
jax.distributed.initialize(f"localhost:{sys.argv[1]}", num_processes=1, process_id=0)
from levanter.checkpoint import Checkpointer
from experiments.amd.june_67b_a2b import test_train as t

steps = int(sys.argv[3])
with t._compiled_trainer(steps) as (step, init):
    dispatched = 0

    def step_then_sigterm(state, batch, *, compute_watch):
        global dispatched
        dispatched += 1
        if dispatched == 3:
            os.kill(os.getpid(), signal.SIGTERM)
        return step(state, batch, compute_watch=compute_watch)

    checkpointer = Checkpointer(sys.argv[2], save_interval=None, step_policies=[])
    run = t._run_loop((step_then_sigterm, init), checkpointer=checkpointer, num_steps=steps)
print(json.dumps({"step": run.outcome.step, "preempted": run.outcome.preempted, "error": run.error}))
"""


@pytest.mark.timeout(300)
def test_sigterm_stops_the_loop_at_a_preemption_sync_point(tmp_path):
    """A real SIGTERM, through JAX's preemption notifier, stops the loop at a sync point with a temporary save."""
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    steps = 500
    env = os.environ | {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=4"}
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_SIGTERM_RUN), str(port), str(tmp_path), str(steps)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    assert outcome["preempted"] and outcome["error"] is None
    assert 3 <= outcome["step"] < steps
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"step-{outcome['step']}"]
    metadata = json.loads((tmp_path / f"step-{outcome['step']}" / "metadata.json").read_text())
    assert metadata["is_temporary"] is True


@pytest.mark.parametrize(("every", "saved_steps"), [(2, [2, 4]), (3, [3, 4])])
def test_final_save_writes_the_last_step_once(trainer, tmp_path, every, saved_steps):
    """A last step the step policy saved is not saved again after the loop; one it did not save still is."""
    checkpointer = Checkpointer(tmp_path, save_interval=None, step_policies=[CheckpointInterval(every=every)])
    saves = []
    save = checkpointer.save_checkpoint

    def recording_save(tree, step, destination, commit_callback=None, **kwargs):
        saves.append(step)
        save(tree, step, destination, commit_callback, **kwargs)

    checkpointer.save_checkpoint = recording_save
    run = _run_loop(trainer, checkpointer=checkpointer)

    assert run.error is None
    assert saves == saved_steps
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"step-{s}" for s in saved_steps]


# Microbatching and ZeRO-1. Eight rows, four batch shards (replica_dcn=2 x expert=2): K=2 is one row per device per
# microbatch. Rows 0, 3 and 6 end in three padding positions, so the microbatches route unequal numbers of tokens, and
# the router z-loss is on, so its token-share weighting matters.
ACCUMULATION_CONFIG = dataclasses.replace(CONFIG, router_z_loss_coef=0.01)


def _padded_batch(rows: int) -> Batch:
    segment_ids = np.zeros((rows, CONFIG.max_seq_len), np.int32)
    segment_ids[::3, -3:] = -1
    loss_weight = np.where(segment_ids >= 0, 1.0, 0.0).astype(np.float32)
    loss_weight[:, -1] = 0
    return Batch(
        np.asarray(jax.random.randint(jax.random.key(1), segment_ids.shape, 0, CONFIG.vocab_size)),
        loss_weight,
        AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids)),
    )


PADDED_BATCH = _padded_batch(8)
# Sixteen rows, for K=4 (production's --microbatches 4): with ZeRO-1 the scan over the middle microbatches runs.
PADDED_BATCH_16 = _padded_batch(16)
# Plain momentum SGD: the first update is the gradient times the learning rate, and its state has the weights' shapes.
OPTIMIZER = optax.sgd(0.5, momentum=0.9)
# Compiled without the collective combiners, so every reduction and gather keeps its own shape and op_name.
NO_COMBINERS = {"xla_disable_hlo_passes": "cpu-all-reduce-combiner,cpu-all-gather-combiner"}


@dataclasses.dataclass
class AccumulationRun:
    states: list  # The state after each step, on the host.
    losses: list[float]
    metrics: dict  # The first step's metrics, on the host.
    hlo: str
    train_step: object  # The compiled step.
    initial: object


def _accumulation_mesh():
    return compact_grug_mesh(expert_axis_size=2, replica_axis_size=2)


@pytest.fixture(scope="module")
def accumulation_runs():
    """Two steps of the train step for each ``(microbatches, zero1, policy)``, compiled once without the combiners;
    cached. The steps a call needs compile concurrently (XLA releases the GIL). The four devices stay up for the
    module, so the compiled steps can run again."""
    runs = {}

    def run(*keys: tuple[int, bool, jmp.Policy]) -> list[AccumulationRun]:
        with jax.set_mesh(_accumulation_mesh()):
            lowered = {}
            for key in dict.fromkeys(keys):
                if key in runs:
                    continue
                microbatches, zero1, policy = key
                initial = jax.jit(
                    lambda k, policy=policy, zero1=zero1: train.initial_state(
                        ACCUMULATION_CONFIG, optimizer=OPTIMIZER, mp=policy, key=k, ema_beta=None, zero1=zero1
                    )
                )
                train_step = train._make_train_step(
                    OPTIMIZER, policy, z_loss_weight=1e-3, ema_beta=None, microbatches=microbatches, zero1=zero1
                )
                state = initial(jax.random.key(0))
                lowered[key] = (initial, state, train_step.lower(state, PADDED_BATCH))
            with concurrent.futures.ThreadPoolExecutor() as pool:
                compiled = dict(
                    zip(
                        lowered,
                        pool.map(lambda entry: entry[2].compile(compiler_options=NO_COMBINERS), lowered.values()),
                        strict=True,
                    )
                )
            for key, (initial, state, _) in lowered.items():
                step = compiled[key]
                states, losses, first_metrics = [], [], None
                for _ in range(2):
                    state, metrics, _ = step(state, PADDED_BATCH)
                    states.append(jax.tree.map(np.asarray, state))
                    losses.append(float(metrics["train/loss"]))
                    first_metrics = first_metrics or jax.tree.map(np.asarray, metrics)
                runs[key] = AccumulationRun(
                    states,
                    losses,
                    first_metrics,
                    step.as_text(),
                    step,
                    lambda initial=initial: initial(jax.random.key(0)),
                )
        return [runs[key] for key in keys]

    with use_test_devices(4):
        yield run


def _relative_errors(tree, reference) -> dict[str, float]:
    return {
        jax.tree_util.keystr(path): float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
        for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(tree), jax.tree.leaves(reference), strict=True)
    }


def _specs(tree) -> dict[str, object]:
    return {jax.tree_util.keystr(path): x.sharding.spec for path, x in jax.tree_util.tree_leaves_with_path(tree)}


def _is_expert(path) -> bool:
    return "expert_mlp" in jax.tree_util.keystr(path)


Collective = collections.namedtuple("Collective", "kind elements in_loop op_name")


def _replica_collectives(hlo: str, mesh) -> list[Collective]:
    """The all-reduces, reduce-scatters and all-gathers of a compiled CPU module whose device groups cross
    ``replica_dcn``, with non-scalar operands: their kind, the elements of their result, whether they run in a while
    loop (the layer scans) and their source op."""
    computations, current = {}, None
    for line in hlo.splitlines():
        header = re.match(r"(ENTRY )?%?([\w.\-]+) .*\{$", line)
        if header and not line.startswith(" "):
            current = header.group(2)
            computations[current] = (bool(header.group(1)), [])
        elif current and line.startswith(" "):
            computations[current][1].append(line.strip())
    in_loop, stack = {}, [(name, False) for name, (entry, _) in computations.items() if entry]
    while stack:
        name, looped = stack.pop()
        if name in in_loop and in_loop[name] >= looped:
            continue
        in_loop[name] = looped
        for line in computations[name][1]:
            body = re.search(r"\bbody=%?([\w.\-]+)", line)
            for callee in re.findall(r"%([\w.\-]+)", line):
                if callee in computations:
                    stack.append((callee, looped or (body is not None and callee == body.group(1))))
    replica = np.unravel_index(np.arange(mesh.devices.size), mesh.devices.shape)[mesh.axis_names.index("replica_dcn")]
    out = []
    for name, (_, lines) in computations.items():
        for line in lines:
            m = re.match(r"(?:ROOT )?%?[\w.\-]+ = (\w+)\[([\d,]*)\]\S* ([\w\-]+)\((.*)$", line)
            kinds = ("all-reduce", "all-reduce-start", "reduce-scatter", "all-gather", "all-gather-start")
            if not m or m.group(3) not in kinds or not m.group(2):
                continue
            attrs = m.group(4)
            named = re.search(
                r"replica_groups=mesh\[([^\]]*)\](?:, device_ids=\(\[([\d,]+)\](?:T\(([\d,]+)\))?\))?\s*\{([^}]*)\}",
                attrs,
            )
            iota = re.search(r"replica_groups=\[(\d+),(\d+)\]<=\[([\d,]+)\](?:T\(([\d,]+)\))?", attrs)
            if named:
                sizes = [(axis, int(size)) for axis, size in re.findall(r"'(\w+)'=(\d+)", named.group(1))]
                names, axes = [axis for axis, _ in sizes], re.findall(r"'(\w+)'", named.group(4))
                ids = np.arange(mesh.devices.size)
                if named.group(2):
                    ids = ids.reshape([int(d) for d in named.group(2).split(",")])
                    if named.group(3):
                        ids = ids.transpose([int(d) for d in named.group(3).split(",")])
                ids = np.moveaxis(
                    ids.reshape([size for _, size in sizes]), [names.index(a) for a in axes], range(-len(axes), 0)
                )
                groups = ids.reshape(-1, int(np.prod([size for axis, size in sizes if axis in axes]))).tolist()
            elif iota:
                count, size, dims, permutation = iota.groups()
                ids = np.arange(mesh.devices.size).reshape([int(d) for d in dims.split(",")])
                if permutation:
                    ids = ids.transpose([int(d) for d in permutation.split(",")])
                groups = ids.reshape(int(count), int(size)).tolist()
            else:
                listed = re.search(r"replica_groups=\{(.*?)\}\}", attrs)
                assert listed, line
                groups = [[int(d) for d in g.split(",")] for g in re.findall(r"\{([\d,]+)", listed.group(0))]
            if any(len({replica[d] for d in group}) > 1 for group in groups):
                op_name = re.search(r'op_name="([^"]*)"', attrs)
                elements = int(np.prod([int(d) for d in m.group(2).split(",")]))
                out.append(Collective(m.group(3).removesuffix("-start"), elements, in_loop[name], op_name.group(1)))
    return out


def test_microbatched_step_matches_the_whole_batch(accumulation_runs):
    # Two microbatches of unequal routed tokens give the whole batch's loss, metrics and (through SGD) gradients:
    # each microbatch's loss share and the once-per-step reduction of the float32 sums reorder sums only (8.6e-8
    # relative observed). The QB thresholds are estimated per microbatch, so only the first step is comparable.
    whole, microbatched = accumulation_runs((1, False, POLICY), (2, False, POLICY))

    np.testing.assert_allclose(microbatched.losses[0], whole.losses[0], rtol=1e-6)
    for key in ("train/cross_entropy_loss", "train/router/router_z_loss", "train/router/aux_loss_weighted"):
        np.testing.assert_allclose(microbatched.metrics[key], whole.metrics[key], rtol=1e-6, err_msg=key)
    for key in (MOE_DROPPED_ASSIGNMENTS_METRIC, MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC):
        np.testing.assert_array_equal(microbatched.metrics[key], whole.metrics[key], err_msg=key)
    errors = _relative_errors(microbatched.states[0].params, whole.states[0].params)
    assert max(errors.values()) <= 1e-6, errors


def test_zero1_matches_microbatching_and_crosses_the_replicas_once(accumulation_runs, tmp_path):
    # In mixed precision: float32 parameters, optimizer state and sums, a bfloat16 compute copy.
    microbatched, zero1 = accumulation_runs((2, False, MIXED_POLICY), (2, True, MIXED_POLICY))
    mesh = _accumulation_mesh()

    # The compute copy is the updated float32 parameters' bfloat16 cast.
    for copy, params in zip(
        jax.tree.leaves(microbatched.states[0].compute_params),
        jax.tree.leaves(microbatched.states[0].params),
        strict=True,
    ):
        assert copy.dtype == jnp.bfloat16 and params.dtype == jnp.float32
        np.testing.assert_array_equal(copy, params.astype(jnp.bfloat16))
    # The same arithmetic in the same order: two steps match bit for bit, the second gathering the first's update.
    assert zero1.losses == microbatched.losses
    for got, want in zip(zero1.states, microbatched.states, strict=True):
        for a, b in zip(jax.tree.leaves(got.params), jax.tree.leaves(want.params), strict=True):
            np.testing.assert_array_equal(a, b)
    # The expert weights' parameters and optimizer state are sharded over the replicas as well; the rest, and the
    # compute copy, keep the model's sharding.
    with jax.set_mesh(mesh):
        zero1_state, state = zero1.initial(), microbatched.initial()
        for tree in ("params", "opt_state"):
            for (path, spec), want in zip(
                _specs(getattr(zero1_state, tree)).items(), _specs(getattr(state, tree)).values(), strict=True
            ):
                expected = want
                if "expert_mlp" in path:
                    expected = P(*(("expert", "replica_dcn") if entry == "expert" else entry for entry in want))
                assert spec == expected, (tree, path, spec, want)
        assert _specs(zero1_state.compute_params) == _specs(state.compute_params)
        marked = jax.eval_shape(mark_batch_reduced, state.compute_params)

    def local_elements(x, *, layer):
        shape = x.sharding.shard_shape(x.shape)
        return int(np.prod(shape[1:] if layer else shape))

    expert_slices = sorted(
        local_elements(x, layer=True) for path, x in jax.tree_util.tree_leaves_with_path(marked) if _is_expert(path)
    )
    other_grads = collections.Counter(
        local_elements(x, layer=False)
        for path, x in jax.tree_util.tree_leaves_with_path(marked)
        if not _is_expert(path) and getattr(path[-1], "name", None) != "router_bias"
    )
    collectives = _replica_collectives(zero1.hlo, mesh)
    reductions = [c for c in collectives if c.kind != "all-gather"]

    # Against microbatching alone, each expert weight is gathered once per step, one layer's slice per iteration of
    # the first microbatch's forward layer scan, and nowhere else: not in a backward, not after the update.
    # Matched by place and op_name, without the microbatch loop's prefix: here the first microbatch runs before it.
    def gathers(listed):
        return collections.Counter(
            c._replace(op_name=c.op_name.replace("jit(train_step)/while/body/eval_jaxpr/", "jit(train_step)/", 1))
            for c in listed
            if c.kind == "all-gather"
        )

    added = gathers(collectives)
    added.subtract(gathers(_replica_collectives(microbatched.hlo, mesh)))
    assert not -added, -added
    added = list((+added).elements())
    assert sorted(c.elements for c in added) == expert_slices, added
    assert all(c.in_loop and "transpose(" not in c.op_name for c in added), added
    # Its gradient is reduce-scattered once per step, layer by layer in the last microbatch's backward (on CPU an
    # all-reduce and a slice); the first microbatch's backward reduces nothing. Every other gradient is reduced once,
    # after the layer scans; the forward's routing statistics are not gradients.
    in_loop = [c for c in reductions if c.in_loop]
    assert sorted(c.elements for c in in_loop) == expert_slices and all("transpose(" in c.op_name for c in in_loop)
    after = collections.Counter(c.elements for c in reductions if not c.in_loop and "jvp()" not in c.op_name)
    assert not other_grads - after and all(size < min(other_grads) for size in after - other_grads), after

    # Checkpoints hold the global shapes without the compute copy: a run saved with ZeRO-1 resumes without it.
    saved = zero1.states[0]
    with jax.set_mesh(mesh):
        save_checkpoint(train._checkpointed(saved), step=1, checkpoint_path=str(tmp_path))
        exemplar = microbatched.initial()
        restored = load_checkpoint(train._checkpointed(exemplar), str(tmp_path), mesh=mesh)
        restored = train.rebuilt_compute_params(restored, MIXED_POLICY, train.compute_shardings(exemplar))
        assert _specs(restored.compute_params) == _specs(exemplar.compute_params)
        resumed, metrics, _ = microbatched.train_step(restored, PADDED_BATCH)
    assert float(metrics["train/loss"]) == zero1.losses[1]
    for a, b in zip(jax.tree.leaves(resumed.params), jax.tree.leaves(zero1.states[1].params), strict=True):
        np.testing.assert_array_equal(np.asarray(a), b)


@pytest.mark.parametrize("zero1", [False, True])
def test_in_kernel_expert_gradient_sums_match_the_scan_sums(accumulation_runs, monkeypatch, zero1):
    """Fork overlay: with the FlyDSL expert kernels (their XLA reference form on CPU) the expert weights' gradient
    sums are written ("init", the ZeRO-1 first microbatch), added ("accum") and read with the per-layer reduction
    ("final", the last microbatch) by the MoE's weight-gradient kernels instead of the layer scan, with the same
    arithmetic: two steps match bit for bit."""
    (baseline,) = accumulation_runs((2, zero1, MIXED_POLICY))
    monkeypatch.setattr(flydsl_expert, "expert_gemm", lambda: "reference")
    with jax.set_mesh(_accumulation_mesh()):
        state = jax.jit(
            lambda k: train.initial_state(
                ACCUMULATION_CONFIG, optimizer=OPTIMIZER, mp=MIXED_POLICY, key=k, ema_beta=None, zero1=zero1
            )
        )(jax.random.key(0))
        train_step = train._make_train_step(
            OPTIMIZER, MIXED_POLICY, z_loss_weight=1e-3, ema_beta=None, microbatches=2, zero1=zero1
        )
        assert train._in_kernel_expert_sums()
        losses = []
        for want in baseline.states:
            state, metrics, _ = train_step(state, PADDED_BATCH)
            losses.append(float(metrics["train/loss"]))
            for a, b in zip(jax.tree.leaves(state.params), jax.tree.leaves(want.params), strict=True):
                np.testing.assert_array_equal(np.asarray(a), b)
    assert losses == baseline.losses


# MARIN_W13_PARAM: the expert gate|up weights as one leaf of the compute layout only (model.w13_compute_layout).


@contextlib.contextmanager
def _w13(on: bool, *, in_kernel: bool = False):
    """``MARIN_W13_PARAM`` on or off and, with ``in_kernel``, the in-kernel expert sums in their XLA reference form;
    both read at trace time. A context manager rather than ``monkeypatch``, so the MuonH checks can use it in their
    own interpreter (``test_muonh.py``)."""
    saved_env, saved_gemm = os.environ.get(amd.W13_PARAM_ENV), flydsl_expert.expert_gemm
    os.environ[amd.W13_PARAM_ENV] = "1" if on else "0"
    if in_kernel:
        flydsl_expert.expert_gemm = lambda: "reference"
    try:
        yield
    finally:
        flydsl_expert.expert_gemm = saved_gemm
        if saved_env is None:
            os.environ.pop(amd.W13_PARAM_ENV, None)
        else:
            os.environ[amd.W13_PARAM_ENV] = saved_env


@dataclasses.dataclass
class W13Run:
    states: list  # (params, opt_state, ema_params) after each step, on the host.
    losses: list[float]
    hyperparams: list[dict]
    compute: list  # The compute copy after each step, on the host.


def _w13_run(
    optimizer, *, w13: bool, zero1: bool, microbatches: int = 2, ema_beta=None, in_kernel=False, steps=2
) -> W13Run:
    """``steps`` train steps on ``ACCUMULATION_CONFIG`` in mixed precision with ``MARIN_W13_PARAM`` on or off, on the
    accumulation mesh (four devices, set up by the caller). One row per batch shard per microbatch: ``PADDED_BATCH``
    up to two microbatches, ``PADDED_BATCH_16`` up to four."""
    batch = PADDED_BATCH if microbatches <= 2 else PADDED_BATCH_16
    with _w13(w13, in_kernel=in_kernel), jax.set_mesh(_accumulation_mesh()):
        state = jax.jit(
            lambda k: train.initial_state(
                ACCUMULATION_CONFIG, optimizer=optimizer, mp=MIXED_POLICY, key=k, ema_beta=ema_beta, zero1=zero1
            )
        )(jax.random.key(0))
        if in_kernel:
            assert train._in_kernel_expert_sums()
        step = train._make_train_step(
            optimizer, MIXED_POLICY, z_loss_weight=1e-3, ema_beta=ema_beta, microbatches=microbatches, zero1=zero1
        )
        run = W13Run([], [], [], [])
        for _ in range(steps):
            state, metrics, _ = step(state, batch)
            run.states.append(jax.tree.map(np.asarray, (state.params, state.opt_state, state.ema_params)))
            run.losses.append(float(metrics["train/loss"]))
            run.hyperparams.append(jax.tree.map(np.asarray, metrics[train._OPTIMIZER_HYPERPARAMS_KEY]))
            run.compute.append(jax.tree.map(np.asarray, state.compute_params))
    return run


def _host_fused_gate_up(tree):
    """``tree`` (split expert gate/up, on the host) in the ``MARIN_W13_PARAM`` compute layout: one ``w_gate_up`` leaf,
    gate columns first."""
    expert_mlp = tree.stacked_blocks.stacked.mlp.expert_mlp
    fused = dataclasses.replace(
        expert_mlp, w_gate=None, w_up=None, w_gate_up=np.concatenate([expert_mlp.w_gate, expert_mlp.w_up], axis=-1)
    )
    return eqx.tree_at(lambda t: t.stacked_blocks.stacked.mlp.expert_mlp, tree, fused, is_leaf=lambda x: x is None)


def _assert_trees_equal(got, want) -> None:
    assert jax.tree.structure(got) == jax.tree.structure(want)
    for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=jax.tree_util.keystr(path))


def assert_w13_matches_split(optimizer_factory, **kwargs) -> None:
    """With ``MARIN_W13_PARAM=1`` the steps match the split run bit for bit: losses, parameters, optimizer state (and
    its key paths), EMA and the optimizer's hyperparameters; the compute copy is the split one's, fused."""
    split = _w13_run(optimizer_factory(), w13=False, **kwargs)
    fused = _w13_run(optimizer_factory(), w13=True, **kwargs)
    assert fused.losses == split.losses
    for got, want in zip(fused.states, split.states, strict=True):
        _assert_trees_equal(got, want)
    for got, want in zip(fused.hyperparams, split.hyperparams, strict=True):
        _assert_trees_equal(got, want)
    for got, want in zip(fused.compute, split.compute, strict=True):
        assert got.stacked_blocks.stacked.mlp.expert_mlp.w_gate is None
        _assert_trees_equal(got, _host_fused_gate_up(want))


def _adamw_clip():
    return AdamConfig(learning_rate=1e-2, warmup=0.0, max_grad_norm=1e-3).build(10)


@pytest.mark.timeout(600)
@pytest.mark.parametrize(("zero1", "in_kernel"), [(False, False), (True, False), (False, True), (True, True)])
def test_w13_compute_layout_trains_like_the_split_one(accumulation_runs, zero1, in_kernel):
    """Fork overlay: ``MARIN_W13_PARAM=1`` fuses the expert gate|up weights in the compute copy, the ZeRO-1 gathers
    and the compute gradients only; the parameters and optimizer state stay split, and two steps match the split run
    bit for bit: with ZeRO-1 and with the in-kernel expert sums (their XLA reference form on CPU, accumulating one
    fused array)."""
    (baseline,) = accumulation_runs((2, zero1, MIXED_POLICY))
    with use_test_devices(4):
        run = _w13_run(OPTIMIZER, w13=True, zero1=zero1, in_kernel=in_kernel, steps=len(baseline.states))
    assert run.losses == baseline.losses
    for (params, opt_state, _), compute, want in zip(run.states, run.compute, baseline.states, strict=True):
        _assert_trees_equal(params, want.params)
        _assert_trees_equal(opt_state, want.opt_state)
        _assert_trees_equal(compute, _host_fused_gate_up(want.compute_params))


@pytest.mark.timeout(600)
@pytest.mark.parametrize(("zero1", "ema_beta"), [(False, 0.9), (True, None)])
def test_w13_compute_layout_keeps_the_global_norm_clip_exact(zero1, ema_beta):
    """With Adam's global-norm clip (and the EMA) too: the clip sums the split leaves, as without the fused layout."""
    with use_test_devices(4):
        assert_w13_matches_split(_adamw_clip, zero1=zero1, ema_beta=ema_beta)


@pytest.mark.timeout(600)
def test_w13_compute_layout_with_one_microbatch():
    """With one microbatch (no ZeRO-1) the gradients come straight from differentiating the fused compute copy."""
    with use_test_devices(4):
        assert_w13_matches_split(_adamw_clip, zero1=False, microbatches=1, ema_beta=0.9)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("in_kernel", [False, True])
def test_w13_compute_layout_with_middle_microbatches(in_kernel):
    """K=4 with ZeRO-1, as production trains: the first microbatch runs before the loop and the scan over the middle
    two reads the fused gathered gate|up and carries the fused gradient sum; still bit for bit the split run."""
    with use_test_devices(4):
        assert_w13_matches_split(_adamw_clip, zero1=True, microbatches=4, ema_beta=0.9, in_kernel=in_kernel)


def test_w13_compute_layout_leaves_the_parameter_tree_split():
    """The parameters, optimizer state and EMA have the split run's key paths (``...expert_mlp.w_gate`` and
    ``.w_up``), so checkpoints and optimizers see no change; only the compute copy holds ``w_gate_up``."""

    def paths(tree):
        return [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(tree)]

    shapes = {}
    with use_test_devices(4):
        for on in (False, True):
            with _w13(on), jax.set_mesh(_accumulation_mesh()):
                shapes[on] = jax.eval_shape(
                    lambda k: train.initial_state(
                        ACCUMULATION_CONFIG, optimizer=_adamw_clip(), mp=MIXED_POLICY, key=k, ema_beta=0.9, zero1=True
                    ),
                    jax.random.key(0),
                )
    split, fused = shapes[False], shapes[True]
    for tree in ("params", "opt_state", "ema_params"):
        got = paths(getattr(fused, tree))
        assert got == paths(getattr(split, tree)), tree
        assert any(p.endswith(".expert_mlp.w_gate") for p in got) and any(p.endswith(".expert_mlp.w_up") for p in got)
        assert not any("w_gate_up" in p for p in got), tree
    assert train._optimizer_hyperparams(fused.opt_state).keys() == train._optimizer_hyperparams(split.opt_state).keys()
    compute = fused.compute_params.stacked_blocks.stacked.mlp.expert_mlp
    want = split.compute_params.stacked_blocks.stacked.mlp.expert_mlp
    assert compute.w_gate is None and compute.w_up is None
    assert compute.w_gate_up.shape == (*want.w_gate.shape[:-1], 2 * want.w_gate.shape[-1])


def test_w13_gradient_split_reads_the_up_half_through_a_barrier():
    """Guard for the XLA:GPU W13 momentum copy (``model._split_gate_up``): the up half of the fused gradient is sliced
    from an ``optimization_barrier`` of it and the gate half from the gradient itself. Without the barrier XLA:GPU
    joins both halves' MuonH momentum updates and Nesterov norms into one multi-output reduction fusion and copies the
    w_up momentum buffer in front of it every step. XLA:CPU forms no such fusion (its compiled step has no copy either
    way), so this checks the traced split; the compiled program is checked by the GPU compile gate."""
    with use_test_devices(4), _w13(True), jax.set_mesh(_accumulation_mesh()):
        state = jax.eval_shape(
            lambda k: train.initial_state(
                ACCUMULATION_CONFIG, optimizer=_adamw_clip(), mp=MIXED_POLICY, key=k, ema_beta=None, zero1=False
            ),
            jax.random.key(0),
        )
        expert_mlp = state.compute_params.stacked_blocks.stacked.mlp.expert_mlp
        jaxpr = jax.make_jaxpr(amd.w13_param_layout)(expert_mlp).jaxpr
    leaves = jax.tree.leaves(expert_mlp)
    (fused,) = [v for v, leaf in zip(jaxpr.invars, leaves, strict=True) if leaf is expert_mlp.w_gate_up]
    slices = [e for e in jaxpr.eqns if e.primitive.name == "slice"]
    barriers = [e for e in jaxpr.eqns if e.primitive.name == "optimization_barrier"]
    assert len(slices) == 2 and len(barriers) == 1, jaxpr
    gate, up = sorted(slices, key=lambda e: e.params["start_indices"][-1])
    assert gate.invars[0] is fused, jaxpr
    assert barriers[0].invars == [fused] and up.invars[0] is barriers[0].outvars[0], jaxpr


@pytest.mark.timeout(600)
@pytest.mark.parametrize(("save_w13", "restore_w13"), [(True, False), (False, True)])
def test_w13_checkpoints_resume_with_the_flag_on_or_off(accumulation_runs, tmp_path, save_w13, restore_w13):
    """A checkpoint holds the split parameter tree whatever the flag: one written with ``MARIN_W13_PARAM`` on
    restores with it off and the other way round, through ``_checkpointed`` and June's restore, and the next step
    matches an uninterrupted run bit for bit. The restored compute copy is the restore side's layout of the cast."""
    (baseline,) = accumulation_runs((2, True, MIXED_POLICY))
    mesh = _accumulation_mesh()
    with use_test_devices(4):
        with _w13(save_w13), jax.set_mesh(mesh):
            state = jax.jit(
                lambda k: train.initial_state(
                    ACCUMULATION_CONFIG, optimizer=OPTIMIZER, mp=MIXED_POLICY, key=k, ema_beta=None, zero1=True
                )
            )(jax.random.key(0))
            step = train._make_train_step(
                OPTIMIZER, MIXED_POLICY, z_loss_weight=1e-3, ema_beta=None, microbatches=2, zero1=True
            )
            state, _, _ = step(state, PADDED_BATCH)
            save_checkpoint(train._checkpointed(state), step=1, checkpoint_path=str(tmp_path / "step-1"))
        # The tensorstore arrays: June's split gate and up keys, as without the flag.
        manifest = json.loads((tmp_path / "step-1" / "manifest.json").read_text())
        written = [a["path"] for a in manifest["arrays"] if "expert_mlp" in a["path"]]
        for tree in ("params", "opt_state/0/trace"):
            for name in ("w_gate", "w_up", "w_down"):
                assert f"{tree}/stacked_blocks/stacked/mlp/expert_mlp/{name}" in written, written
        assert not any("w_gate_up" in path for path in written), written

        with _w13(restore_w13), jax.set_mesh(mesh):
            initial = jax.jit(
                lambda k: train.initial_state(
                    ACCUMULATION_CONFIG, optimizer=OPTIMIZER, mp=MIXED_POLICY, key=k, ema_beta=None, zero1=True
                )
            )(jax.random.key(0))
            shardings = train.compute_shardings(initial)
            restored = restore_grug_state_from_checkpoint(
                train._checkpointed(initial),
                checkpoint_search_paths=[str(tmp_path)],
                load_checkpoint_setting=True,
                mesh=mesh,
                allow_partial=False,
            )
            assert int(restored.step) == 1
            restored = train.rebuilt_compute_params(restored, MIXED_POLICY, shardings)
            assert _specs(restored.compute_params) == _specs(initial.compute_params)
            cast = jax.tree.map(lambda x: np.asarray(x).astype(jnp.bfloat16), restored.params)
            want_compute = _host_fused_gate_up(cast) if restore_w13 else cast
            _assert_trees_equal(jax.tree.map(np.asarray, restored.compute_params), want_compute)
            step = train._make_train_step(
                OPTIMIZER, MIXED_POLICY, z_loss_weight=1e-3, ema_beta=None, microbatches=2, zero1=True
            )
            resumed, metrics, _ = step(restored, PADDED_BATCH)
    assert float(metrics["train/loss"]) == baseline.losses[1]
    _assert_trees_equal(jax.tree.map(np.asarray, resumed.params), baseline.states[1].params)
    _assert_trees_equal(jax.tree.map(np.asarray, resumed.opt_state), baseline.states[1].opt_state)


def _top_level_ops(hlo: str, kinds: tuple[str, ...]) -> collections.Counter:
    """The ``kinds`` ops outside fusion computations of a compiled CPU module, counted by (kind, per-device result
    dims, result bytes)."""
    out, fused = collections.Counter(), False
    for line in hlo.splitlines():
        if line and not line.startswith(" "):
            header = re.match(r"(?:ENTRY )?%?([\w.\-]+) ", line)
            fused = bool(header) and "fused" in header.group(1)
            continue
        m = re.match(r"\s*(?:ROOT )?%?[\w.\-]+ = (\w+)\[([\d,]*)\]\S* ([\w\-]+)\(", line)
        if fused or not m or m.group(3) not in kinds:
            continue
        dims = tuple(int(d) for d in m.group(2).split(",") if d)
        itemsize = {"f32": 4, "bf16": 2, "s32": 4, "u32": 4, "pred": 1}.get(m.group(1), 4)
        out[(m.group(3), dims, int(np.prod(dims)) * itemsize)] += 1
    return out


@pytest.mark.timeout(600)
@pytest.mark.parametrize(("zero1", "microbatches"), [(False, 2), (True, 2), (True, 4)])
def test_w13_compute_layout_adds_no_stacked_copies_and_gathers_one_fused_shard(zero1, microbatches):
    """HLO guard. Against the split step, the fused step adds no top-level (unfused) concatenate or slice of a
    layer-stacked array (the gradient's split into halves and the compute copy's concatenation fuse into their
    neighbours) and no layer-stacked copy beyond the bytes of those it drops, and has at most its top-level copies,
    copied bytes and temporary memory. With ZeRO-1 each layer
    gathers one fused gate|up shard where the split step gathers two: one all-gather fewer per scanned layer (the
    scan's body holds one layer's), the same elements. At K=4 the middle microbatches' scan holds them."""
    batch = PADDED_BATCH if microbatches <= 2 else PADDED_BATCH_16
    compiled = {}
    with use_test_devices(4):
        mesh = _accumulation_mesh()
        for on in (False, True):
            with _w13(on), jax.set_mesh(mesh):
                optimizer = _adamw_clip()
                state = jax.jit(
                    lambda k, optimizer=optimizer: train.initial_state(
                        ACCUMULATION_CONFIG, optimizer=optimizer, mp=MIXED_POLICY, key=k, ema_beta=None, zero1=zero1
                    )
                )(jax.random.key(0))
                step = train._make_train_step(
                    optimizer, MIXED_POLICY, z_loss_weight=1e-3, ema_beta=None, microbatches=microbatches, zero1=zero1
                )
                compiled[on] = step.lower(state, batch).compile(compiler_options=NO_COMBINERS)
    split, fused = compiled[False], compiled[True]
    split_hlo, fused_hlo = split.as_text(), fused.as_text()

    def stacked(ops):
        return collections.Counter({op: n for op, n in ops.items() if op[1][:1] == (ACCUMULATION_CONFIG.num_layers,)})

    split_ops = _top_level_ops(split_hlo, ("copy", "concatenate", "slice"))
    fused_ops = _top_level_ops(fused_hlo, ("copy", "concatenate", "slice"))
    # With ZeRO-1 the fused gate|up gradient sum's copy ([L, S, E, D, 2I]) replaces the gate's and the up's.
    added, removed = stacked(fused_ops) - stacked(split_ops), stacked(split_ops) - stacked(fused_ops)
    assert all(kind == "copy" for kind, _, _ in added), added
    assert sum(n * op[2] for op, n in added.items()) <= sum(n * op[2] for op, n in removed.items()), (added, removed)
    split_copies = {op: n for op, n in split_ops.items() if op[0] == "copy"}
    fused_copies = {op: n for op, n in fused_ops.items() if op[0] == "copy"}
    assert sum(fused_copies.values()) <= sum(split_copies.values())
    assert sum(n * op[2] for op, n in fused_copies.items()) <= sum(n * op[2] for op, n in split_copies.items())
    assert fused.memory_analysis().temp_size_in_bytes <= split.memory_analysis().temp_size_in_bytes

    if zero1:

        def gathers(hlo):
            return collections.Counter(
                c.elements for c in _replica_collectives(hlo, mesh) if c.kind == "all-gather" and c.in_loop
            )

        split_gathers, fused_gathers = gathers(split_hlo), gathers(fused_hlo)
        # The fused step's state (the last one set up): one layer of its compute copy's w_gate_up, on one device.
        w_gate_up = state.compute_params.stacked_blocks.stacked.mlp.expert_mlp.w_gate_up
        half = int(np.prod(w_gate_up.sharding.shard_shape(w_gate_up.shape)[1:])) // 2
        # The gate and up shards' two gathers of one layer's half become one of both halves.
        assert split_gathers - fused_gathers == collections.Counter({half: 2}), (split_gathers, fused_gathers)
        assert fused_gathers - split_gathers == collections.Counter({2 * half: 1}), (split_gathers, fused_gathers)
        assert sum(fused_gathers.values()) == sum(split_gathers.values()) - 1
        assert sum(k * n for k, n in fused_gathers.items()) == sum(k * n for k, n in split_gathers.items())


def _losscheck_steps(monkeypatch, *, logging: bool, microbatches: int, zero1: bool, policy, steps: int = 3, config=None):
    """``steps`` steps of ``config`` (default: Adam with a clip that fires on the first steps) with
    ``MARIN_LOSSCHECK_LOGGING`` off or on: the host states before and after each step, the losses and each step's host
    metrics."""
    config = config or AdamConfig(learning_rate=1e-2, warmup=0.0, max_grad_norm=0.5)
    optimizer = config.build(10)
    monkeypatch.setenv(losscheck_logging.LOSSCHECK_LOGGING_ENV, "1" if logging else "0")
    with jax.set_mesh(_accumulation_mesh()):
        state = jax.jit(
            lambda k: train.initial_state(
                ACCUMULATION_CONFIG, optimizer=optimizer, mp=policy, key=k, ema_beta=None, zero1=zero1
            )
        )(jax.random.key(0))
        step = train._make_train_step(
            optimizer,
            policy,
            z_loss_weight=1e-3,
            ema_beta=None,
            microbatches=microbatches,
            zero1=zero1,
            losscheck=losscheck_logging.LosscheckLogging.from_optimizer_config(config) if logging else None,
        )
        states, losses, metrics = [jax.tree.map(np.asarray, state)], [], []
        for _ in range(steps):
            state, step_metrics, _ = step(state, PADDED_BATCH)
            states.append(jax.tree.map(np.asarray, state))
            losses.append(float(step_metrics["train/loss"]))
            fetched = train._fetch_step_metrics(step_metrics, diagnose_numerics=False)
            metrics.append(
                {**fetched, MOE_DROPPED_ASSIGNMENTS_METRIC: np.asarray(step_metrics[MOE_DROPPED_ASSIGNMENTS_METRIC])}
            )
    return states, losses, metrics, config


def _rms(leaves) -> float:
    leaves = [np.asarray(x, np.float64).ravel() for x in leaves]
    return float(np.sqrt(sum(np.sum(x * x) for x in leaves) / sum(x.size for x in leaves)))


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("microbatches", "zero1", "policy"), [(1, False, POLICY), (2, True, MIXED_POLICY)], ids=["whole", "zero1"]
)
def test_losscheck_logging_reports_the_step_without_changing_it(monkeypatch, microbatches, zero1, policy):
    """Fork overlay: ``MARIN_LOSSCHECK_LOGGING=1`` leaves the losses, parameters and optimizer state of three Adam steps
    bit for bit as they are without it, and its statistics are those of the step: the pre-clip gradient norm and the
    clip, Adam's bias-corrected moments as the update used them, the update and the routing counts."""
    with use_test_devices(4):
        want_states, want_losses, off_metrics, _ = _losscheck_steps(
            monkeypatch, logging=False, microbatches=microbatches, zero1=zero1, policy=policy
        )
        states, losses, metrics, config = _losscheck_steps(
            monkeypatch, logging=True, microbatches=microbatches, zero1=zero1, policy=policy
        )
    assert not any(key.startswith(losscheck_logging.PREFIX) for key in off_metrics[0])
    assert losses == want_losses
    for got, want in zip(states, want_states, strict=True):
        for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(got), jax.tree.leaves(want), strict=True):
            np.testing.assert_array_equal(a, b, err_msg=jax.tree_util.keystr(path))

    fired = [m[losscheck_logging.CLIP_FIRED_KEY] for m in metrics]
    assert [bool(f) for f in fired] == [m[losscheck_logging.GRAD_NORM_KEY] >= 0.5 for m in metrics]
    assert any(bool(f) for f in fired)
    for t, m in enumerate(metrics, start=1):
        before, after = states[t - 1], states[t]
        adam = losscheck_logging._leaf_states(after.params, after.opt_state)
        # The "all" group leaves out the router bias, which the QB thresholds set.
        trained = [
            not jax.tree_util.keystr(path).endswith(".router_bias")
            for path, _ in jax.tree_util.tree_leaves_with_path(after.params)
        ]

        def all_group(tree, trained=trained):
            return [x for x, keep in zip(jax.tree.leaves(tree), trained, strict=True) if keep]

        assert all(isinstance(x, losscheck_logging._MomentsLeaf) for x in adam)
        mu = [x.mu / (1 - config.beta1**t) for x in all_group(adam)]
        nu = [x.nu / (1 - config.beta2**t) for x in all_group(adam)]
        ratios = [a / (np.sqrt(b) + config.epsilon) for a, b in zip(mu, nu, strict=True)]
        # The parameters the update was applied to carry the step's QB router biases.
        params = all_group(train._apply_qb_betas(before.params, before.pending_qb_betas))
        updates = [a - b for a, b in zip(all_group(after.params), params, strict=True)]

        def stat(key: str, m=m) -> float:
            return m[f"{losscheck_logging.PREFIX}adam/all/{key}"]

        np.testing.assert_allclose(stat("mu_rms"), _rms(mu), rtol=1e-5)
        np.testing.assert_allclose(
            stat("sqrt_nu_rms"), np.sqrt(np.mean(np.concatenate([x.ravel() for x in nu]))), rtol=1e-5
        )
        np.testing.assert_allclose(stat("ratio_rms"), _rms(ratios), rtol=1e-5)
        np.testing.assert_allclose(stat("ratio_max"), max(np.abs(r).max() for r in ratios), rtol=1e-5)
        np.testing.assert_allclose(stat("denom_min"), min((np.sqrt(b) + config.epsilon).min() for b in nu), rtol=1e-5)
        np.testing.assert_allclose(stat("param_rms"), _rms(params), rtol=1e-5)
        np.testing.assert_allclose(stat("update_rms"), _rms(updates), rtol=1e-3)
        # The learning rate this step used (the schedule's at step t - 1).
        lr = m[train._OPTIMIZER_HYPERPARAMS_KEY]["learning_rate"]
        np.testing.assert_allclose(stat("effective_step"), lr * _rms(ratios), rtol=1e-5)
        groups = {k.split("/")[2] for k in m if k.startswith(f"{losscheck_logging.PREFIX}adam/")}
        assert groups == {
            "all",
            "embed",
            "output_proj",
            "norm",
            "gated_norm",
            "attn",
            "router",
            "router_bias",
            "experts",
            "shared",
        }
        np.testing.assert_array_equal(m[losscheck_logging.DROPPED_PER_LAYER_KEY], m[MOE_DROPPED_ASSIGNMENTS_METRIC])
        load = m[losscheck_logging.LOAD_MAX_OVER_MEAN_PER_LAYER_KEY]
        assert load.shape == (CONFIG.num_layers,) and np.all(load >= 1.0)
        assert np.all(load <= CONFIG.num_experts)


def test_model_and_train_import_without_the_june_optimizer_registration():
    """Fork overlay: ``losscheck_logging`` recognizes June's MuonH without importing its module, so the model and the
    train step still import next to ``experiments.grug.moe.optimizer``, which registers the same optimizer names."""
    code = (
        "import experiments.grug.moe.optimizer\n"
        "import experiments.amd.june_67b_a2b.model\n"
        "import experiments.amd.june_67b_a2b.train\n"
        "import sys\n"
        "assert 'experiments.june_tpu_67b_a2b.moe.optimizer' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=os.environ | {"JAX_PLATFORMS": "cpu"}
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.timeout(900)
def test_losscheck_logging_reports_muonh_steps_without_changing_them(monkeypatch):
    """Fork overlay: with June's MuonH, ``MARIN_LOSSCHECK_LOGGING=1`` leaves three steps bit for bit as they are
    without it; it reports each optimizer group's pre-clip gradient norm and clip, the MuonH momentum, and the Adam
    and AdamH moments over the leaves they update."""
    # Imported here: the June optimizer module registers optimizer names that experiments.grug.moe.optimizer also
    # registers, so importing it at module level would break test sessions that collect both.
    from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig  # noqa: PLC0415

    config = GrugMoeMuonHConfig(learning_rate=1e-2, adam_lr=1e-2, warmup=0.0, max_grad_norm=0.5)
    with use_test_devices(4):
        want_states, want_losses, _, _ = _losscheck_steps(
            monkeypatch, logging=False, microbatches=2, zero1=True, policy=MIXED_POLICY, config=config
        )
        states, losses, metrics, _ = _losscheck_steps(
            monkeypatch, logging=True, microbatches=2, zero1=True, policy=MIXED_POLICY, config=config
        )
    assert losses == want_losses
    for got, want in zip(states, want_states, strict=True):
        for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(got), jax.tree.leaves(want), strict=True):
            np.testing.assert_array_equal(a, b, err_msg=jax.tree_util.keystr(path))

    for t, m in enumerate(metrics, start=1):
        after = states[t]
        leaf_states = losscheck_logging._leaf_states(after.params, after.opt_state)
        kinds = {s.kind for s in leaf_states}
        assert kinds == {optax.ScaleByAdamState, ScaleByAdamHState, ScaleByMuonState}
        trained = [
            not jax.tree_util.keystr(path).endswith(".router_bias")
            for path, _ in jax.tree_util.tree_leaves_with_path(after.params)
        ]
        kept = [s for s, keep in zip(leaf_states, trained, strict=True) if keep]
        momentum = [s.momentum for s in kept if isinstance(s, losscheck_logging._MomentumLeaf)]
        mu = [s.mu / (1 - config.beta1**t) for s in kept if isinstance(s, losscheck_logging._MomentsLeaf)]

        def stat(key: str, m=m) -> float:
            return m[f"{losscheck_logging.PREFIX}adam/all/{key}"]

        np.testing.assert_allclose(stat("momentum_rms"), _rms(momentum), rtol=1e-5)
        np.testing.assert_allclose(stat("mu_rms"), _rms(mu), rtol=1e-5)
        assert losscheck_logging.CLIP_FIRED_KEY not in m
        norms = {group: m[f"{losscheck_logging.GRAD_NORM_KEY}/{group}"] for group in ("muonh", "adamh", "adam")}
        np.testing.assert_allclose(
            np.sqrt(sum(n**2 for n in norms.values())), m[losscheck_logging.GRAD_NORM_KEY], rtol=1e-5
        )
        for group, norm in norms.items():
            assert m[f"{losscheck_logging.CLIP_FIRED_KEY}/{group}"] == float(norm >= 0.5)
        assert "momentum_rms" not in {
            k.split("/")[3] for k in m if k.startswith(f"{losscheck_logging.PREFIX}adam/embed/")
        }


@pytest.mark.timeout(600)
def test_losscheck_routing_counts_sum_to_the_valid_assignments(monkeypatch):
    """Each layer's per-expert counts add up to its valid tokens times k, padding excluded."""
    monkeypatch.setenv(losscheck_logging.LOSSCHECK_LOGGING_ENV, "1")
    with use_test_devices(4), jax.set_mesh(_accumulation_mesh()):
        model = jax.jit(amd.Transformer.init, static_argnums=0)(ACCUMULATION_CONFIG, key=jax.random.key(0))
        terms = jax.jit(
            lambda m: m.next_token_loss_terms(
                PADDED_BATCH.tokens, PADDED_BATCH.loss_weight, mask=PADDED_BATCH.attn_mask, reduction="sum"
            )
        )(model)
    counts = np.asarray(terms.router_metrics[losscheck_logging.EXPERT_COUNTS_METRIC])
    assert counts.shape == (CONFIG.num_layers, CONFIG.num_experts)
    np.testing.assert_array_equal(
        counts.sum(-1), np.sum(np.asarray(PADDED_BATCH.attn_mask.segment_ids[0]) >= 0) * CONFIG.num_experts_per_token
    )


def test_losscheck_host_metrics_name_each_layer():
    host = {
        "train/loss": np.float32(1.0),
        losscheck_logging.GRAD_NORM_KEY: np.float32(2.0),
        losscheck_logging.DROPPED_PER_LAYER_KEY: np.array([1.0, 3.0], np.float32),
        losscheck_logging.LOAD_MAX_OVER_MEAN_PER_LAYER_KEY: np.array([1.5, 1.25], np.float32),
    }
    assert losscheck_logging.host_metrics(host) == {
        "losscheck/grad_norm": 2.0,
        "losscheck/moe/layer_0/dropped_assignments": 1.0,
        "losscheck/moe/layer_1/dropped_assignments": 3.0,
        "losscheck/moe/dropped_assignments": 4.0,
        "losscheck/moe/layer_0/load_max_over_mean": 1.5,
        "losscheck/moe/layer_1/load_max_over_mean": 1.25,
        "losscheck/moe/load_max_over_mean_max": 1.5,
    }


def test_losscheck_logging_needs_adam_without_nesterov_or_muonh():
    with pytest.raises(ValueError, match="AdamConfig"):
        losscheck_logging.LosscheckLogging.from_optimizer_config(AdamConfig(nesterov=True))


@pytest.mark.timeout(600)
def test_losscheck_logging_logs_every_step_through_the_loop(monkeypatch):
    """The loop logs each step's ``losscheck/`` metrics with the step, per layer for the MoE ones."""
    monkeypatch.setenv(losscheck_logging.LOSSCHECK_LOGGING_ENV, "1")
    config = AdamConfig(learning_rate=1e-2, warmup=0.0)
    optimizer = config.build(NUM_STEPS)
    logged = collections.defaultdict(dict)
    monkeypatch.setattr(train.levanter.tracker, "log", lambda metrics, step: logged[step].update(metrics))
    with use_test_devices(4), jax.set_mesh(compact_grug_mesh(expert_axis_size=2)):
        step = train._make_train_step(
            optimizer,
            POLICY,
            z_loss_weight=0.0,
            ema_beta=None,
            microbatches=1,
            zero1=False,
            losscheck=losscheck_logging.LosscheckLogging.from_optimizer_config(config),
        )
        init = jax.jit(
            lambda key: train.initial_state(CONFIG, optimizer=optimizer, mp=POLICY, key=key, ema_beta=None, zero1=False)
        )
        run = _run_loop((step, lambda: init(jax.random.key(0))), checkpoint=False)
    assert run.error is None
    assert sorted(logged) == list(range(NUM_STEPS))
    for metrics in logged.values():
        assert metrics["losscheck/grad_norm"] > 0
        assert metrics["losscheck/clip_fired"] in (0.0, 1.0)
        assert metrics["losscheck/adam/all/update_rms"] > 0
        for layer in range(CONFIG.num_layers):
            assert metrics[f"losscheck/moe/layer_{layer}/dropped_assignments"] == 0
            assert metrics[f"losscheck/moe/layer_{layer}/load_max_over_mean"] >= 1
