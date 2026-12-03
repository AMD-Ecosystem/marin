# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The AMD June trainer on four CPU devices: microbatching and ZeRO-1 against the whole batch, and the training loop,
which dispatches step N+1 before it checks and logs step N."""

import collections
import concurrent.futures
import dataclasses
import re

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
import pytest
from jax.sharding import PartitionSpec as P
from levanter.callbacks.state_adapter import StateCallbackRunner
from levanter.checkpoint import Checkpointer, CheckpointInterval, load_checkpoint, save_checkpoint
from levanter.grug._moe import flydsl_expert
from levanter.grug.attention import AttentionMask
from levanter.grug.grug_moe import MOE_DROPPED_ASSIGNMENTS_METRIC, MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC
from levanter.grug.sharding import compact_grug_mesh
from levanter.optim.config import AdamConfig
from levanter.testing.devices import use_test_devices
from levanter.utils.logging import LoadingTimeTrackerIterator

from experiments.amd.june_67b_a2b import losscheck_logging, train
from experiments.amd.june_67b_a2b import model as amd
from experiments.amd.june_67b_a2b.parallel import mark_batch_reduced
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


class RecordingCheckpointer:
    """What a checkpointer reads: the step it is given and the state, which must still be live."""

    def __init__(self):
        self.saved = []

    def on_step(self, *, tree, step, force=False):
        self.saved.append((step, force, float(jnp.sum(tree.params.token_embed))))

    def save_final_checkpoint(self, *, tree, step):
        self.on_step(tree=tree, step=step, force=True)

    def wait_until_finished(self):
        pass


def _batches(nan_at_step=None):
    tokens = np.asarray(jax.random.randint(jax.random.key(1), (4, CONFIG.max_seq_len), 0, CONFIG.vocab_size))
    for step in range(NUM_STEPS):
        weight = np.ones(tokens.shape, np.float32)
        if step == nan_at_step:
            weight[0, 0] = np.nan
        yield Batch(np.roll(tokens, step, axis=0), weight, None)


@pytest.fixture(scope="module")
def trainer():
    """One compiled train step and the initial state, on four CPU devices."""
    optimizer = AdamConfig(learning_rate=1e-2, warmup=0.0).build(NUM_STEPS)
    with use_test_devices(4), jax.set_mesh(compact_grug_mesh(expert_axis_size=2)):
        step = train._make_train_step(optimizer, POLICY, z_loss_weight=0.0, ema_beta=None, microbatches=1, zero1=False)
        init = jax.jit(
            lambda key: train.initial_state(CONFIG, optimizer=optimizer, mp=POLICY, key=key, ema_beta=None, zero1=False)
        )
        yield step, lambda: init(jax.random.key(0))


def _run_loop(trainer, *, nan_at_step=None, checkpoint=True, checkpointer=None):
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
    state, error = None, None
    try:
        state = train._train_loop(
            counting_step,
            initial(),
            LoadingTimeTrackerIterator(_batches(nan_at_step)),
            num_train_steps=NUM_STEPS,
            state_callbacks=runner,
            checkpointer=checkpointer,
            watch_interval=0,
            step_timeout=None,
            diagnose_numerics=False,
            hooks_read_state=lambda step: (step + 1) % 2 == 0,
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
_SEGMENT_IDS = np.zeros((8, CONFIG.max_seq_len), np.int32)
_SEGMENT_IDS[::3, -3:] = -1
_LOSS_WEIGHT = np.where(_SEGMENT_IDS >= 0, 1.0, 0.0).astype(np.float32)
_LOSS_WEIGHT[:, -1] = 0
PADDED_BATCH = Batch(
    np.asarray(jax.random.randint(jax.random.key(1), _SEGMENT_IDS.shape, 0, CONFIG.vocab_size)),
    _LOSS_WEIGHT,
    AttentionMask(is_causal=True, segment_ids=(_SEGMENT_IDS, _SEGMENT_IDS)),
)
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


def _fused_gate_up(params):
    """``params`` (split expert gate/up) in the ``MARIN_W13_PARAM`` layout: one ``w_gate_up`` leaf, gate columns
    first."""
    expert_mlp = params.stacked_blocks.stacked.mlp.expert_mlp
    fused = dataclasses.replace(
        expert_mlp, w_gate=None, w_up=None, w_gate_up=np.concatenate([expert_mlp.w_gate, expert_mlp.w_up], axis=-1)
    )
    return eqx.tree_at(lambda t: t.stacked_blocks.stacked.mlp.expert_mlp, params, fused)


def _fused_run(monkeypatch, *, zero1: bool, optimizer, steps: int):
    monkeypatch.setenv(amd.W13_PARAM_ENV, "1")
    with jax.set_mesh(_accumulation_mesh()):
        state = jax.jit(
            lambda k: train.initial_state(
                ACCUMULATION_CONFIG, optimizer=optimizer, mp=MIXED_POLICY, key=k, ema_beta=None, zero1=zero1
            )
        )(jax.random.key(0))
        assert state.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate is None
        train_step = train._make_train_step(
            optimizer, MIXED_POLICY, z_loss_weight=1e-3, ema_beta=None, microbatches=2, zero1=zero1
        )
        states, losses = [], []
        for _ in range(steps):
            state, metrics, _ = train_step(state, PADDED_BATCH)
            states.append(jax.tree.map(np.asarray, state.params))
            losses.append(float(metrics["train/loss"]))
    return states, losses


@pytest.mark.timeout(600)
@pytest.mark.parametrize(("zero1", "in_kernel"), [(False, False), (True, False), (False, True), (True, True)])
def test_fused_expert_gate_up_parameter_trains_like_the_split_one(accumulation_runs, monkeypatch, zero1, in_kernel):
    """Fork overlay: ``MARIN_W13_PARAM=1`` starts from the split weights side by side and, with an optimizer that
    works per element, takes the same two steps bit for bit: with ZeRO-1 and with the in-kernel expert sums (their
    XLA reference form on CPU, accumulating one fused array)."""
    (baseline,) = accumulation_runs((2, zero1, MIXED_POLICY))
    if in_kernel:
        monkeypatch.setattr(flydsl_expert, "expert_gemm", lambda: "reference")
    states, losses = _fused_run(monkeypatch, zero1=zero1, optimizer=OPTIMIZER, steps=len(baseline.states))
    assert losses == baseline.losses
    for got, want in zip(states, baseline.states, strict=True):
        want = _fused_gate_up(want.params)
        assert jax.tree.structure(got) == jax.tree.structure(want)
        for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(got), jax.tree.leaves(want), strict=True):
            np.testing.assert_array_equal(a, b, err_msg=jax.tree_util.keystr(path))


@pytest.mark.timeout(600)
def test_fused_expert_gate_up_moves_the_global_norm_clip_by_rounding_only(monkeypatch):
    """With Adam's global-norm clip the gradient norm sums one leaf where it summed two: the clip scale, and with it
    every update, can move by float32 rounding, no more."""
    optimizer = AdamConfig(learning_rate=1e-2, warmup=0.0, max_grad_norm=1e-3).build(10)
    with use_test_devices(4):
        with jax.set_mesh(_accumulation_mesh()):
            monkeypatch.delenv(amd.W13_PARAM_ENV, raising=False)
            state = jax.jit(
                lambda k: train.initial_state(
                    ACCUMULATION_CONFIG, optimizer=optimizer, mp=MIXED_POLICY, key=k, ema_beta=None, zero1=True
                )
            )(jax.random.key(0))
            step = train._make_train_step(
                optimizer, MIXED_POLICY, z_loss_weight=1e-3, ema_beta=None, microbatches=2, zero1=True
            )
            state, metrics, _ = step(state, PADDED_BATCH)
            want_params, want_loss = jax.tree.map(np.asarray, state.params), float(metrics["train/loss"])
        (got,), (loss,) = _fused_run(monkeypatch, zero1=True, optimizer=optimizer, steps=1)
    assert loss == want_loss
    want = _fused_gate_up(want_params)
    for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_allclose(a, b, rtol=4 * np.finfo(np.float32).eps, atol=0, err_msg=jax.tree_util.keystr(path))


def _losscheck_steps(monkeypatch, *, logging: bool, microbatches: int, zero1: bool, policy, steps: int = 3):
    """``steps`` Adam steps (a clip that fires on the first steps) with ``MARIN_LOSSCHECK_LOGGING`` off or on: the
    host states before and after each step, the losses and each step's host metrics."""
    config = AdamConfig(learning_rate=1e-2, warmup=0.0, max_grad_norm=0.5)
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
        adam = losscheck_logging._adam_state(after.opt_state)
        # The "all" group leaves out the router bias, which the QB thresholds set.
        trained = [
            not jax.tree_util.keystr(path).endswith(".router_bias")
            for path, _ in jax.tree_util.tree_leaves_with_path(after.params)
        ]

        def all_group(tree, trained=trained):
            return [x for x, keep in zip(jax.tree.leaves(tree), trained, strict=True) if keep]

        mu = [x / (1 - config.beta1**t) for x in all_group(adam.mu)]
        nu = [x / (1 - config.beta2**t) for x in all_group(adam.nu)]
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
    np.testing.assert_array_equal(counts.sum(-1), np.sum(_SEGMENT_IDS >= 0) * CONFIG.num_experts_per_token)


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


def test_losscheck_logging_needs_plain_adam():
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
