# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import optax
from jax.sharding import reshard
from levanter.optim.config import OptimizerConfig
from levanter.optim.grugmuon import _grug_scale_with_muon
from levanter.optim.muon import ScaleByMuonState
from levanter.optim.util import CoefficientType
from levanter.utils.jax_utils import leaf_key_paths

from experiments.grug.moe_hero_ep.grugmuon_hero import _grug_scale_with_muon_hero
from experiments.grug.moe_hero_ep.optimizer import ExpertNormalization
from experiments.grug.moe_hero_ep.optimizer import _scale_invariant_hyperball_updates as _hero_hyperball_updates
from experiments.grug.moe_hero_ep.optimizer import scale_with_grug_muonh as scale_with_hero_muonh
from experiments.june_tpu_67b_a2b.moe.adamh import scale_by_adamh
from experiments.june_tpu_67b_a2b.moe.packed_newton_schulz import (
    DenseOrthogonalization,
    PackedPlan,
    PackedScope,
    make_plan,
    packed_directions,
    shape_scale,
)


def _target_named_sharding(array) -> jax.sharding.NamedSharding | None:
    if array is None or not hasattr(array, "shape"):
        return None
    sharding = getattr(array, "sharding", None)
    if sharding is None:
        aval = jax.typeof(array)
        sharding = getattr(aval, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding):
        return sharding
    return None


def _match_named_update_sharding() -> optax.GradientTransformation:
    """Restore named mesh sharding without touching single-device arrays."""

    def init_fn(params):
        del params
        return optax.EmptyState()

    def update_fn(updates, state, params=None):
        if params is None:
            return updates, state

        def match_sharding(update, param):
            if update is None:
                return None
            target_sharding = _target_named_sharding(param)
            if target_sharding is None:
                return update
            return jax.sharding.reshard(update, target_sharding)

        updates = jax.tree.map(match_sharding, updates, params, is_leaf=lambda x: x is None)
        return updates, state

    return optax.GradientTransformation(init_fn, update_fn)


def _match_named_sharding_to_params(updates, params):
    def match_sharding(update, param):
        if update is None:
            return None
        target_sharding = _target_named_sharding(param)
        if target_sharding is None:
            return update
        return jax.sharding.reshard(update, target_sharding)

    return jax.tree.map(match_sharding, updates, params, is_leaf=lambda x: x is None)


def _scale_invariant_hyperball_updates(params, direction_updates, learning_rate: float):
    direction_updates = _match_named_sharding_to_params(direction_updates, params)

    def scale_invariant_update(param, update):
        if update is None:
            return None
        if not hasattr(param, "ndim"):
            return update
        if param.ndim == 2:
            param_norm = jnp.linalg.norm(param)
            update_norm = jnp.linalg.norm(update)
            new_param = param - learning_rate * update * param_norm / jnp.maximum(update_norm, 1e-10)
            new_param_norm = jnp.linalg.norm(new_param)
            return new_param / jnp.maximum(new_param_norm, 1e-10) * param_norm - param

        axes = tuple(range(1, param.ndim))
        param_norm = jnp.sqrt(jnp.sum(jnp.square(param), axis=axes, keepdims=True))
        update_norm = jnp.sqrt(jnp.sum(jnp.square(update), axis=axes, keepdims=True))
        new_param = param - learning_rate * update * param_norm / jnp.maximum(update_norm, 1e-10)
        new_param_norm = jnp.sqrt(jnp.sum(jnp.square(new_param), axis=axes, keepdims=True))
        return new_param / jnp.maximum(new_param_norm, 1e-10) * param_norm - param

    return jax.tree.map(
        scale_invariant_update,
        params,
        direction_updates,
        is_leaf=lambda x: x is None,
    )


def scale_with_grug_muonh(
    momentum: float = 0.95,
    nesterov: bool = True,
    steps: int = 5,
    muon_eps: float = 1e-8,
    learning_rate: float = 0.02,
    coefficient_type: CoefficientType = "quintic",
    dense_orthogonalization: DenseOrthogonalization = "replicated",
    dense_ns_scope: PackedScope = "intra_node",
    dense_zero: bool = True,
    dense_owner_tail: bool = False,
) -> optax.GradientTransformation:
    """MuonH transform for raw Grug arrays with matrix-shaped trailing dims.

    ``dense_orthogonalization="packed"`` spreads the 2-D and 3-D leaves' Newton-Schulz over the mesh
    (``packed_newton_schulz``) over ``dense_ns_scope``'s axes; with ``dense_zero`` their momentum is also stored and
    updated sharded over those axes (ZeRO-dense). By default the shape scale and hyperball then run replicated on the
    gathered leaves, as on the replicated path (bitwise; ZeRO-dense saves only the momentum's memory and arithmetic).
    ``dense_owner_tail`` runs them on each matrix's owner instead and gathers the f32 delta (within a few ulps of the
    parameter, not bitwise; ``packed_newton_schulz``). Other leaves, and meshes the packed layout does not cover, take
    the replicated path. The state is ``ScaleByMuonState`` either way, so checkpoints restore across the two."""
    if dense_orthogonalization not in ("replicated", "packed"):
        raise ValueError(f"Unknown dense_orthogonalization={dense_orthogonalization!r}")
    muon_transform = _grug_scale_with_muon(
        momentum=momentum,
        nesterov=nesterov,
        steps=steps,
        muon_eps=muon_eps,
        use_kimi_scaling=False,
        coefficient_type=coefficient_type,
    )

    def replicated_update(updates, state, params):
        muon_updates, next_state = muon_transform.update(updates, state, params)
        return _scale_invariant_hyperball_updates(params, muon_updates, learning_rate), next_state

    if dense_orthogonalization == "replicated":

        def update_fn(updates, state, params=None):
            if params is None:
                raise ValueError("scale_with_grug_muonh requires params for norm-preserving updates")
            return replicated_update(updates, state, params)

        return optax.GradientTransformation(muon_transform.init, update_fn)

    def plan_for(tree) -> PackedPlan | None:
        return make_plan(jax.tree.leaves(tree, is_leaf=_is_none), dense_ns_scope, dense_zero)

    def init_fn(params):
        state = muon_transform.init(params)
        plan = plan_for(params)
        if plan is None or not plan.zero:
            return state
        return ScaleByMuonState(momentum_buffer=_with_momentum_layout(plan, state.momentum_buffer))

    def update_fn(updates, state, params=None, *, before_gather=None, after_gather=None):
        """``before_gather`` and ``after_gather``: ``packed_directions``'s, on the packed path only (neither is called
        on the replicated path)."""
        if params is None:
            raise ValueError("scale_with_grug_muonh requires params for norm-preserving updates")
        plan = plan_for(params)
        if plan is None:
            return replicated_update(updates, state, params)

        g_leaves, treedef = jax.tree.flatten(updates, is_leaf=_is_none)
        m_leaves = treedef.flatten_up_to(state.momentum_buffer)
        p_leaves = treedef.flatten_up_to(params)
        packed = [i for i, flag in enumerate(plan.packed) if flag and g_leaves[i] is not None]
        assert len(packed) == sum(plan.packed), "updates and params disagree on the packed leaves"

        # Leaves the packed path does not take (none on June's tree) go through the replicated transform.
        def others(leaves):
            return treedef.unflatten([None if i in packed else x for i, x in enumerate(leaves)])

        other_updates, other_state = replicated_update(
            others(g_leaves), ScaleByMuonState(momentum_buffer=others(m_leaves)), others(p_leaves)
        )
        out_updates = treedef.flatten_up_to(other_updates)
        out_momentum = treedef.flatten_up_to(other_state.momentum_buffer)

        # grugmuon.py's momentum and Nesterov arithmetic, on the ZeRO-dense slab when the momentum is sharded.
        directions = []
        for i in packed:
            g, m = g_leaves[i], m_leaves[i]
            if plan.zero:
                spec = plan.slab_spec(g.shape)
                g, m = reshard(g, spec), reshard(m, spec)
            else:
                m = reshard(m, jax.typeof(p_leaves[i]).sharding.spec)
            buf = momentum * m + g
            out_momentum[i] = buf
            directions.append(momentum * buf + g if nesterov else buf)

        packed_params = [p_leaves[i] for i in packed]
        if dense_owner_tail:
            deltas = packed_directions(
                plan,
                directions,
                steps=steps,
                eps=muon_eps,
                coefficient_type=coefficient_type,
                owner_tail=(packed_params, learning_rate),
                before_gather=before_gather,
                after_gather=after_gather,
            )
            for i, update in zip(packed, deltas, strict=True):
                out_updates[i] = update
            return treedef.unflatten(out_updates), ScaleByMuonState(momentum_buffer=treedef.unflatten(out_momentum))

        gathered = packed_directions(
            plan,
            directions,
            steps=steps,
            eps=muon_eps,
            coefficient_type=coefficient_type,
            before_gather=before_gather,
            after_gather=after_gather,
        )
        # grugmuon.py's cast back to the direction's dtype and shape scale, then June's hyperball on the whole
        # replicated leaves, exactly as the replicated path runs them.
        muon_updates = [u.astype(directions[j].dtype) * shape_scale(u.shape[-2:]) for j, u in enumerate(gathered)]
        hyperball = _scale_invariant_hyperball_updates(packed_params, muon_updates, learning_rate)
        for i, update in zip(packed, hyperball, strict=True):
            out_updates[i] = update
        return treedef.unflatten(out_updates), ScaleByMuonState(momentum_buffer=treedef.unflatten(out_momentum))

    return optax.GradientTransformation(init_fn, update_fn)


def _is_none(x) -> bool:
    return x is None


DENSE_NS_FIRST = True
"""With the packed dense Newton-Schulz, run the expert (4-D, hero) Newton-Schulz between the dense one and both
tails, across the dense gathers (``_dense_ns_first``). Only the schedule changes; tests turn it off to compare against
the unordered program."""


def _dense_ns_first(generic, hero_muon, hero_hyperball, updates, state, params, select):
    """The packed dense update and the expert (hero) update, with the expert Newton-Schulz between the dense
    Newton-Schulz and both tails, so the dense gathers run across it.

    Nothing in the data orders the two independent updates, and XLA's GPU scheduler put the expert Newton-Schulz
    first, leaving the dense one and its parameter gather (2 GB at 8 GPUs) after it with little to hide the gather
    behind. Two ``optimization_barrier``s fix the order:

    - The dense Newton-Schulz results (before their gathers) and the expert momentum: the expert momentum and
      Newton-Schulz (``hero_muon``) start from the barrier's momentum, so they run after the dense Newton-Schulz.
    - The gathered buffers and the expert Newton-Schulz results, in bf16 before their cast and shape scale
      (``hero_muon``'s ``orthogonalized`` hook): the dense tail reads the barrier's buffers and everything after the
      expert Newton-Schulz (the cast, the scale and the expert tail ``hero_hyperball``) the barrier's results, so both
      tails wait for the gathers and the expert Newton-Schulz. The gathers are issued after the dense Newton-Schulz
      and awaited before either tail.

    The expert tail must wait too: its norms take small all-reduces, and XLA's GPU scheduler does not keep the gather
    in flight across another collective, so with the expert tail (or part of it) free it placed the gather after
    those all-reduces, behind most of the expert Newton-Schulz again.

    The second barrier takes the expert results in bf16 and in the orientation Newton-Schulz computed them (a tall
    matrix's transpose, as ``_zeropower_via_newtonschulz_local`` orthogonalizes it; transposed back after), so the
    expert tail compiles as without it. The f32 results (after the cast and scale) cost, on GPU, writing the gate /
    up results out in f32 and two transposes of their f32 masters per step; on CPU they kept XLA from folding the
    learning rate's constants into w_down's shape scale and, in the other orientation, from sinking the gate / up norms'
    reductions through the transpose, each an ulp of those updates. The barriers pass values through unchanged: the
    numerics do not change. ``hero_muon`` and ``hero_hyperball`` are the two halves of the hero MuonH transform
    (``scale_with_hero_muonh``), called as it calls them."""
    hero_updates, hero_params = select(updates, True), select(params, True)
    hero_state = state._replace(momentum_buffer=select(state.momentum_buffer, True))
    momenta, expert = [], []

    def before_gather(parts):
        parts, momentum = jax.lax.optimization_barrier((parts, hero_state.momentum_buffer))
        momenta.append(momentum)
        return parts

    def after_gather(gathered):
        out = []

        def orthogonalized(results):
            leaves, treedef = jax.tree.flatten(results, is_leaf=_is_none)
            tall = [x is not None and x.shape[-2] > x.shape[-1] for x in leaves]
            leaves = [jnp.swapaxes(x, -1, -2) if t else x for x, t in zip(leaves, tall, strict=True)]
            barrier_gathered, leaves = jax.lax.optimization_barrier((gathered, leaves))
            out.append(barrier_gathered)
            return treedef.unflatten([jnp.swapaxes(x, -1, -2) if t else x for x, t in zip(leaves, tall, strict=True)])

        expert.append(
            hero_muon.update(
                hero_updates,
                hero_state._replace(momentum_buffer=momenta[0]),
                hero_params,
                orthogonalized=orthogonalized,
            )
        )
        return out[0]

    generic_updates, generic_state = generic.update(
        select(updates, False),
        state._replace(momentum_buffer=select(state.momentum_buffer, False)),
        select(params, False),
        before_gather=before_gather,
        after_gather=after_gather,
    )
    # The packed path falls back to the replicated one (no gather, nothing to order) on meshes it does not cover.
    muon_updates, hero_state = expert[0] if expert else hero_muon.update(hero_updates, hero_state, hero_params)
    return generic_updates, generic_state, hero_hyperball(hero_params, muon_updates), hero_state


def _with_momentum_layout(plan: PackedPlan, momentum_buffer):
    """The ZeRO-dense momentum: each packed leaf sharded over the spread axes along its long dimension."""
    leaves, treedef = jax.tree.flatten(momentum_buffer, is_leaf=_is_none)
    leaves = [reshard(x, plan.slab_spec(x.shape)) if flag else x for x, flag in zip(leaves, plan.packed, strict=True)]
    return treedef.unflatten(leaves)


@OptimizerConfig.register_subclass("grug_moe_adamh_v2")
@dataclass(frozen=True)
class GrugMoeAdamHConfig(OptimizerConfig):
    """AdamH for Grug MoE. Four optimizer groups, no flags.

    - adamh: attention weights, dense MLP weights (2D matrices)
    - adamh_expert: expert MLP weights (mlp.expert_mlp.w_gate_up,
      mlp.expert_mlp.w_down, shared.w_*)
    - adam: norms, biases, router, embeddings, attention gates (1D / small params)
    """

    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    max_grad_norm: float | None = 1.0
    adam_lr: float = 6e-4
    expert_lr: float | None = None

    def build(self, num_train_steps):
        learning_rate_schedule = self.lr_scheduler(num_train_steps)
        adam_lr_schedule = self.lr_scheduler(num_train_steps, override_lr=self.adam_lr)
        expert_lr_val = self.expert_lr if self.expert_lr is not None else self.learning_rate
        expert_lr_schedule = self.lr_scheduler(num_train_steps, override_lr=expert_lr_val)

        def optimizer(learning_rate, adam_lr, expert_lr):
            def adamh_transform():
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                components.append(scale_by_adamh(self.beta1, self.beta2, self.epsilon, learning_rate))
                return optax.chain(*components)

            def adamh_expert_transform():
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                components.append(scale_by_adamh(self.beta1, self.beta2, self.epsilon, expert_lr))
                return optax.chain(*components)

            def adam_transform():
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                components.append(optax.scale_by_adam(self.beta1, self.beta2, self.epsilon))
                components.append(optax.scale(-adam_lr))
                return optax.chain(*components)

            return optax.multi_transform(
                {
                    "adamh": adamh_transform(),
                    "adamh_expert": adamh_expert_transform(),
                    "adam": adam_transform(),
                },
                self.create_mask,
            )

        return optax.inject_hyperparams(optimizer)(
            learning_rate=learning_rate_schedule,
            adam_lr=adam_lr_schedule,
            expert_lr=expert_lr_schedule,
        )

    def create_mask(self, params):
        paths = leaf_key_paths(params)

        def mask_fn(param, path):
            path_str = ".".join(path) if isinstance(path, (list, tuple)) else str(path)
            path_lower = path_str.lower()
            if "token_embed" in path_lower:
                return "adam"
            if "router_bias" in path_lower or "attn_gate" in path_lower or ".router" in path_lower:
                return "adam"
            if ".mlp.expert_mlp.w_" in path_lower or ".mlp.w_" in path_lower or ".shared.w_" in path_lower:
                return "adamh_expert"
            if hasattr(param, "ndim") and param.ndim >= 2:
                return "adamh"
            return "adam"

        return jax.tree.map(mask_fn, params, paths)


@OptimizerConfig.register_subclass("grug_moe_muonh_v1")
@dataclass(frozen=True)
class GrugMoeMuonHConfig(OptimizerConfig):
    """May Recipe MuonH optimizer: 3 LR groups (muonh / adamh / adam).

    Three LR groups:
    - ``muonh``: matrices (attn, MoE MLP, shared) **and** all GatedNorms.
      Newton-Schulz orthogonalisation + Frobenius hyperball scale-invariant step.
      Four-dimensional (layer-stacked) expert banks are orthogonalised per expert and rescaled as
      ``expert_normalization`` selects.
    - ``adamh``: ``lm_head`` / ``output_proj``.
    - ``adam``: ``token_embed`` / ``router`` / ``router_bias`` / ``attn_gate``
      / 1-D norm weights.

    ``max_grad_norm`` defaults to ``None`` here (no clipping) for the 1pct-noclip
    schedule used by the May Recipe baseline.
    """

    adam_lr: float = 6e-4
    momentum: float = 0.95
    nesterov: bool = True
    backend_steps: int = 5
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    muon_epsilon: float = 1e-8
    max_grad_norm: float | None = None
    coefficient_type: CoefficientType = "quintic"
    rmsnorm_to_adam: bool = False
    """When True, force stacked-block ``rms_attn.weight`` / ``rms_mlp.weight``
    leaves into the 'adam' group instead of muonh. Stacking promotes those
    semantically-1D scale vectors to ndim=2, and the muonh fallback then runs
    NS + a single-Frobenius hyperball over the whole ``(num_layers, hidden_dim)``
    slab — which doesn't correspond to a meaningful update for RMSNorm scales.
    Defaults to False to keep behaviour bit-equivalent to the unstacked path."""
    schedule_num_train_steps_override: int | None = None
    """When set, the LR scheduler (warmup + decay span + min_lr_ratio anchor)
    is parameterized by this value instead of the trainer's ``num_train_steps``.
    Used for partial-schedule resumes where you want to stop training early
    (trainer's num_train_steps) while still following the original full
    schedule's LR trajectory up to the stop step. ``None`` preserves the
    default behavior (schedule tracks trainer)."""
    expert_normalization: ExpertNormalization = ExpertNormalization.ALL_EXPERTS
    """Frobenius sphere of the layer-stacked expert banks: one per layer (``all_experts``), as the June 67B run
    trained, or one per expert (``per_expert``), as each layer's expert bank gets without stacking."""
    dense_orthogonalization: DenseOrthogonalization = "replicated"
    """Newton-Schulz of the 2-D / 3-D MuonH leaves: on every device (``replicated``), or packed by shape and spread
    over the devices, each orthogonalizing whole matrices, with one 16-bit all-gather to return them (``packed``;
    ``packed_newton_schulz``)."""
    dense_ns_scope: PackedScope = "intra_node"
    """With ``packed``: spread within a node (``intra_node``: ``expert``, and ``context`` if node-local) or over every
    node too (``all``: adds ``replica_dcn``)."""
    dense_zero: bool = True
    """With ``packed``: also store and update the dense momentum sharded over the spread devices (ZeRO-dense). Only
    the shardings change; checkpoints restore across ``replicated`` and ``packed``."""
    dense_owner_tail: bool = False
    """With ``packed``: run the shape scale and hyperball on each matrix's owner and gather the f32 parameter delta
    (each device updates only its own matrices; a 32-bit gather) instead of running them replicated on the gathered
    bf16 directions. Not bitwise against ``replicated`` (the hyperball norms reduce in another order: a few ulps of the
    parameter). Off by default; for the GPU A/B."""
    expert_ns_fold_linear: bool = False
    """Newton-Schulz of the 4-D expert banks: compute each iteration's ``a * X + B @ X`` as ``(B + a * I) @ X``, so
    ``X`` stays bf16 between the products and the f32 elementwise update of ``X`` goes away (GPU: about 30 ms per
    step on June 67B, 16 experts per GPU). Rounds differently (not bitwise against the default); off by default."""

    def build(self, num_train_steps):
        n = self.schedule_num_train_steps_override or num_train_steps
        learning_rate_schedule = self.lr_scheduler(n)
        adam_lr_schedule = self.lr_scheduler(n, override_lr=self.adam_lr)

        def optimizer(learning_rate, adam_lr):
            def muonh_transform():
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                common = dict(
                    momentum=self.momentum,
                    nesterov=self.nesterov,
                    steps=self.backend_steps,
                    muon_eps=self.muon_epsilon,
                    learning_rate=learning_rate,
                    coefficient_type=self.coefficient_type,
                )
                generic = scale_with_grug_muonh(
                    **common,
                    dense_orthogonalization=self.dense_orthogonalization,
                    dense_ns_scope=self.dense_ns_scope,
                    dense_zero=self.dense_zero,
                    dense_owner_tail=self.dense_owner_tail,
                )
                # Levanter's generic Newton-Schulz passes 4-D directions through unorthogonalised.
                hero = scale_with_hero_muonh(
                    **common,
                    use_syrk=False,
                    expert_normalization=self.expert_normalization,
                    fold_linear=self.expert_ns_fold_linear,
                )
                # The same transform's two halves (scale_with_hero_muonh), for _dense_ns_first.
                hero_muon = _grug_scale_with_muon_hero(
                    momentum=self.momentum,
                    nesterov=self.nesterov,
                    steps=self.backend_steps,
                    muon_eps=self.muon_epsilon,
                    coefficient_type=self.coefficient_type,
                    use_syrk=False,
                    fold_linear=self.expert_ns_fold_linear,
                )

                def hero_hyperball(params, updates):
                    return _hero_hyperball_updates(
                        params, updates, learning_rate, ExpertNormalization(self.expert_normalization)
                    )

                def update_fn(updates, state, params=None):
                    if params is None:
                        raise ValueError("MuonH requires params for norm-preserving updates")

                    def select(tree, four_dimensional):
                        return jax.tree.map(
                            lambda x: x if (getattr(x, "ndim", None) == 4) == four_dimensional else None,
                            tree,
                            is_leaf=lambda x: x is None,
                        )

                    def apply(transform, four_dimensional):
                        substate = state._replace(momentum_buffer=select(state.momentum_buffer, four_dimensional))
                        return transform.update(
                            select(updates, four_dimensional), substate, select(params, four_dimensional)
                        )

                    if self.dense_orthogonalization == "packed" and DENSE_NS_FIRST:
                        generic_updates, generic_state, hero_updates, hero_state = _dense_ns_first(
                            generic, hero_muon, hero_hyperball, updates, state, params, select
                        )
                    else:
                        generic_updates, generic_state = apply(generic, False)
                        hero_updates, hero_state = apply(hero, True)

                    def merge(a, b):
                        return a if a is not None else b

                    result = jax.tree.map(merge, generic_updates, hero_updates, is_leaf=lambda x: x is None)
                    momentum = jax.tree.map(
                        merge, generic_state.momentum_buffer, hero_state.momentum_buffer, is_leaf=lambda x: x is None
                    )
                    return result, state._replace(momentum_buffer=momentum)

                components.append(optax.GradientTransformation(generic.init, update_fn))
                components.append(_match_named_update_sharding())
                return optax.chain(*components)

            def adamh_transform_at(lr):
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                components.append(scale_by_adamh(self.beta1, self.beta2, self.epsilon, lr))
                return optax.chain(*components)

            def adam_transform_at(lr):
                components = []
                if self.max_grad_norm:
                    components.append(optax.clip_by_global_norm(self.max_grad_norm))
                components.append(optax.scale_by_adam(self.beta1, self.beta2, self.epsilon))
                components.append(optax.scale(-lr))
                return optax.chain(*components)

            transforms = {
                "muonh": muonh_transform(),
                "adamh": adamh_transform_at(learning_rate),
                "adam": adam_transform_at(adam_lr),
            }
            return optax.multi_transform(transforms, self.create_mask)

        return optax.inject_hyperparams(optimizer)(
            learning_rate=learning_rate_schedule,
            adam_lr=adam_lr_schedule,
        )

    def create_mask(self, params):
        paths = leaf_key_paths(params)

        def mask_fn(param, path):
            path_str = ".".join(path) if isinstance(path, (list, tuple)) else str(path)
            path_lower = path_str.lower()
            if (
                "token_embed" in path_lower
                or "router_bias" in path_lower
                or path_lower.endswith(".attn_gate")
                or ".router" in path_lower
            ):
                return "adam"
            if "output_proj" in path_lower or "lm_head" in path_lower:
                return "adamh"
            # Optionally route stacked RMSNorm scales to adam instead of letting
            # them fall into the matrix bucket below.
            if self.rmsnorm_to_adam and ("rms_attn" in path_lower or "rms_mlp" in path_lower):
                return "adam"
            # GatedNorms route to muonh (NS + Frobenius hyperball), same as matrices.
            if "gated_norm" in path_lower:
                return "muonh"
            # Route any matrix-shaped param to muonh: 2D and 3D from the unstacked
            # path, plus 4D when use_array_stacked_blocks=True adds a leading
            # num_layers axis. Without including 4D, stacked expert weights fall
            # through to adam, whose update does not reshard the (unsharded)
            # gradient from shard_map transposition — XLA then aligns mu / nu
            # buffers to the unsharded shape and per-chip opt_state explodes.
            if hasattr(param, "ndim") and param.ndim in (2, 3, 4):
                return "muonh"
            return "adam"

        return jax.tree.map(mask_fn, params, paths)


__all__ = [
    "GrugMoeAdamHConfig",
    "GrugMoeMuonHConfig",
    "scale_with_grug_muonh",
]
