# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fork overlay: per-step diagnostics for loss-spike studies, behind ``MARIN_LOSSCHECK_LOGGING=1`` (default off).

With the switch on, the train step also returns, and the loop logs with the step's other metrics (one host transfer):

- ``losscheck/grad_norm``: the global norm of the gradients the optimizer gets (before its clip), and
  ``losscheck/clip_fired``: 1 when Adam's global-norm clip scaled them (``grad_norm >= max_grad_norm``, optax's rule).
  June's MuonH (``GrugMoeMuonHConfig``) clips each optimizer group (``muonh``, ``adamh``, ``adam``) by its own norm,
  so with its ``max_grad_norm`` set it logs ``losscheck/grad_norm/<opt group>`` and ``losscheck/clip_fired/<opt
  group>`` as well;
- per parameter group (``parameter_group``) and over all parameters but the router bias (``all``),
  ``losscheck/adam/<group>/<stat>``: ``grad_rms``, ``update_rms`` (the update applied, weight decay and learning rate
  included), ``param_rms`` (the parameters it was applied to) and ``update_over_param``; over the group's leaves an
  Adam or AdamH state updates, from that state after the step's update, bias-corrected as the update used it
  (``m_hat = mu / (1 - b1^t)``, ``v_hat = nu / (1 - b2^t)``): ``mu_rms`` (of ``m_hat``), ``sqrt_nu_rms`` (RMS of
  ``sqrt(v_hat)``), ``denom_min`` (the smallest ``sqrt(v_hat) + eps``), ``ratio_rms`` and ``ratio_max`` (RMS and
  largest magnitude of Adam's direction ``m_hat / (sqrt(v_hat) + eps)``), and over the plain-Adam leaves
  ``effective_step`` (their learning rate x the direction, RMS); over the leaves MuonH updates, ``momentum_rms`` (RMS
  of its momentum buffer after the step). The prefix stays ``adam/`` for every optimizer, so dashboards keep their
  keys;
- per MoE layer, ``losscheck/moe/layer_<i>/dropped_assignments`` (capacity drops summed over shards and microbatches,
  the step's existing ``moe/dropped_assignments``) and ``losscheck/moe/layer_<i>/load_max_over_mean`` and
  ``load_cv`` (the busiest expert's routed assignments over the mean, and the coefficient of variation, of the
  router's top-k choices before capacity), plus their sum and maxima over the layers.

Everything is computed inside the jitted step from values it already holds; the training math is unchanged (the
step's outputs gain entries; parameters, optimizer state and loss are the same). With the switch off the step's
program is the one without this module.
"""

from __future__ import annotations

import dataclasses
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
from levanter.optim.config import AdamConfig, OptimizerConfig
from levanter.optim.muon import ScaleByMuonState

from experiments.june_tpu_67b_a2b.moe.adamh import ScaleByAdamHState

LOSSCHECK_LOGGING_ENV = "MARIN_LOSSCHECK_LOGGING"
_JUNE_OPTIMIZER_MODULE = "experiments.june_tpu_67b_a2b.moe.optimizer"
PREFIX = "losscheck/"
GRAD_NORM_KEY = f"{PREFIX}grad_norm"
CLIP_FIRED_KEY = f"{PREFIX}clip_fired"
DROPPED_PER_LAYER_KEY = f"{PREFIX}moe/dropped_assignments_per_layer"
LOAD_MAX_OVER_MEAN_PER_LAYER_KEY = f"{PREFIX}moe/load_max_over_mean_per_layer"
LOAD_CV_PER_LAYER_KEY = f"{PREFIX}moe/load_cv_per_layer"
# The router metric (``Transformer._forward``) and per-shard layer statistic (``MoEMLP``) the switch adds.
EXPERT_COUNTS_METRIC = "expert_counts_per_layer"
EXPERT_COUNTS_LOCAL_STAT = "expert_counts_local"
ALL_GROUP = "all"
# Set from the QB thresholds, not by its (zero) gradient: kept out of ``all``, whose ``denom_min`` it would pin at eps.
ROUTER_BIAS_GROUP = "router_bias"


def losscheck_logging() -> bool:
    """``MARIN_LOSSCHECK_LOGGING`` (unset or empty: off), read when the train step is built and when the model traces."""
    flag = os.environ.get(LOSSCHECK_LOGGING_ENV) or "0"
    if flag not in ("0", "1"):
        raise ValueError(f"{LOSSCHECK_LOGGING_ENV} must be 0 or 1, got {flag!r}")
    return flag == "1"


def parameter_group(path: tuple) -> str:
    """The group of a ``Transformer`` leaf by its attribute path: embed, output_proj, norm (RMS norms), gated_norm,
    attn, router, router_bias (set from the QB thresholds, not by its gradient), experts, shared or other."""
    names = [str(getattr(k, "name", getattr(k, "key", k))) for k in path]
    if names[0] == "token_embed":
        return "embed"
    if names[0] == "output_proj":
        return "output_proj"
    if any("gated_norm" in n for n in names):
        return "gated_norm"
    if any(n.endswith("norm") or n.startswith("rms_") for n in names):
        return "norm"
    for group in ("expert_mlp", "router_bias", "router", "shared", "attn"):
        if group in names:
            return "experts" if group == "expert_mlp" else group
    return "other"


def _hyperparams(opt_state) -> dict:
    if isinstance(opt_state, optax.MultiStepsState):
        opt_state = opt_state.inner_opt_state
    return dict(getattr(opt_state, "hyperparams", {}))


_MOMENT_STATES = (optax.ScaleByAdamState, ScaleByAdamHState, ScaleByMuonState)
# The optimizer group of the leaves each state updates in June's MuonH (``GrugMoeMuonHConfig``).
_OPTIMIZER_GROUP = {optax.ScaleByAdamState: "adam", ScaleByAdamHState: "adamh", ScaleByMuonState: "muonh"}


@dataclasses.dataclass(frozen=True)
class _MomentsLeaf:
    """Adam's or AdamH's moments of one parameter leaf (``kind``: the state's type)."""

    kind: type
    mu: jax.Array
    nu: jax.Array
    count: jax.Array


@dataclasses.dataclass(frozen=True)
class _MomentumLeaf:
    """MuonH's momentum buffer of one parameter leaf."""

    momentum: jax.Array
    kind: type = ScaleByMuonState


def _leaf_states(params, opt_state) -> list[_MomentsLeaf | _MomentumLeaf]:
    """Per leaf of ``params``, the one state that updates it. Masked optimizer groups (``optax.multi_transform``)
    hold ``MaskedNode`` where another group's state does."""
    treedef = jax.tree.structure(params)
    found: dict[int, _MomentsLeaf | _MomentumLeaf] = {}
    states = jax.tree.leaves(opt_state, is_leaf=lambda x: isinstance(x, _MOMENT_STATES))
    for state in (s for s in states if isinstance(s, _MOMENT_STATES)):
        if isinstance(state, ScaleByMuonState):
            columns = [treedef.flatten_up_to(state.momentum_buffer)]
        else:
            columns = [treedef.flatten_up_to(state.mu), treedef.flatten_up_to(state.nu)]
        for i, values in enumerate(zip(*columns, strict=True)):
            if not isinstance(values[0], jax.Array | np.ndarray):
                continue
            if i in found:
                raise ValueError(f"{LOSSCHECK_LOGGING_ENV}=1: two optimizer states update parameter leaf {i}")
            if isinstance(state, ScaleByMuonState):
                found[i] = _MomentumLeaf(values[0])
            else:
                found[i] = _MomentsLeaf(type(state), values[0], values[1], state.count)
    missing = [i for i in range(treedef.num_leaves) if i not in found]
    if missing:
        raise ValueError(f"{LOSSCHECK_LOGGING_ENV}=1: no optimizer state updates parameter leaves {missing}")
    return [found[i] for i in range(treedef.num_leaves)]


@dataclasses.dataclass(frozen=True)
class LosscheckLogging:
    """What the in-step statistics need from the optimizer's configuration."""

    beta1: float
    beta2: float
    epsilon: float
    max_grad_norm: float | None
    clip_per_optimizer_group: bool = False
    """June's MuonH clips each optimizer group by its own global norm; Adam clips all gradients together."""

    @staticmethod
    def from_optimizer_config(config: OptimizerConfig) -> LosscheckLogging:
        # Not imported at module level: the June optimizer module registers optimizer names that
        # experiments.grug.moe.optimizer also registers, and the model and train step import this module. A
        # GrugMoeMuonHConfig instance means its module is loaded.
        june_optimizer = sys.modules.get(_JUNE_OPTIMIZER_MODULE)
        if june_optimizer is not None and isinstance(config, june_optimizer.GrugMoeMuonHConfig):
            return LosscheckLogging(
                config.beta1, config.beta2, config.epsilon, config.max_grad_norm, clip_per_optimizer_group=True
            )
        if not isinstance(config, AdamConfig) or config.nesterov:
            raise ValueError(
                f"{LOSSCHECK_LOGGING_ENV}=1 needs Levanter's AdamConfig without nesterov or June's GrugMoeMuonHConfig, "
                f"got {config!r}"
            )
        return LosscheckLogging(config.beta1, config.beta2, config.epsilon, config.max_grad_norm)

    def step_metrics(self, *, grads, params, updates, opt_state) -> dict[str, jax.Array]:
        """The gradient-norm and optimizer statistics of a step, inside the jitted step. ``params`` are the parameters
        the update was computed for, ``updates`` the update applied to them, ``opt_state`` the state the update
        returned."""
        grad_norm = optax.global_norm(grads)
        out: dict[str, jax.Array] = {GRAD_NORM_KEY: grad_norm}
        if self.max_grad_norm and not self.clip_per_optimizer_group:
            # optax.clip_by_global_norm scales unless grad_norm < max_grad_norm.
            out[CLIP_FIRED_KEY] = (grad_norm >= self.max_grad_norm).astype(jnp.float32)
        structure = jax.tree.structure(params)
        for name, tree in (("grads", grads), ("updates", updates)):
            if jax.tree.structure(tree) != structure:
                raise ValueError(f"{LOSSCHECK_LOGGING_ENV}=1: the {name} tree differs from the parameters'")
        states = _leaf_states(params, opt_state)
        if self.max_grad_norm and self.clip_per_optimizer_group:
            for kind, group in _OPTIMIZER_GROUP.items():
                group_grads = [g for g, s in zip(jax.tree.leaves(grads), states, strict=True) if s.kind is kind]
                if group_grads:
                    norm = optax.global_norm(group_grads)
                    out[f"{GRAD_NORM_KEY}/{group}"] = norm
                    out[f"{CLIP_FIRED_KEY}/{group}"] = (norm >= self.max_grad_norm).astype(jnp.float32)
        hyperparams = _hyperparams(opt_state)
        # Plain Adam's learning rate: June's MuonH names it adam_lr, Levanter's Adam learning_rate.
        adam_lr = hyperparams.get("adam_lr", hyperparams.get("learning_rate"))
        eps = jnp.float32(self.epsilon)

        sums: dict[str, dict[str, list]] = {}
        leaves = zip(
            jax.tree_util.tree_leaves_with_path(params),
            jax.tree.leaves(grads),
            jax.tree.leaves(updates),
            states,
            strict=True,
        )
        for (path, p), g, u, state in leaves:
            f32 = jnp.float32
            p, g, u = p.astype(f32), g.astype(f32), u.astype(f32)
            leaf = {
                "count": jnp.float32(p.size),
                "grad_sq": jnp.sum(g * g),
                "update_sq": jnp.sum(u * u),
                "param_sq": jnp.sum(p * p),
            }
            if isinstance(state, _MomentumLeaf):
                leaf["muon_count"] = jnp.float32(p.size)
                leaf["momentum_sq"] = jnp.sum(jnp.square(state.momentum.astype(f32)))
            else:
                t = state.count.astype(f32)
                m_hat = state.mu.astype(f32) / (1.0 - jnp.float32(self.beta1) ** t)
                v_hat = state.nu.astype(f32) / (1.0 - jnp.float32(self.beta2) ** t)
                denom = jnp.sqrt(v_hat) + eps
                ratio = m_hat / denom
                leaf.update(
                    {
                        "adam_count": jnp.float32(p.size),
                        "mu_sq": jnp.sum(m_hat * m_hat),
                        "nu_sum": jnp.sum(v_hat),
                        "denom_min": jnp.min(denom),
                        "ratio_sq": jnp.sum(ratio * ratio),
                        "ratio_max": jnp.max(jnp.abs(ratio)),
                    }
                )
                if state.kind is optax.ScaleByAdamState:
                    leaf["plain_adam_count"] = jnp.float32(p.size)
                    leaf["ratio_sq_plain"] = leaf["ratio_sq"]
            own = parameter_group(path)
            for group in (own,) if own == ROUTER_BIAS_GROUP else (own, ALL_GROUP):
                acc = sums.setdefault(group, {})
                for key, value in leaf.items():
                    acc.setdefault(key, []).append(value)

        for group, acc in sums.items():
            count = sum(acc["count"])
            stats = {
                "grad_rms": jnp.sqrt(sum(acc["grad_sq"]) / count),
                "update_rms": jnp.sqrt(sum(acc["update_sq"]) / count),
                "param_rms": jnp.sqrt(sum(acc["param_sq"]) / count),
            }
            stats["update_over_param"] = stats["update_rms"] / jnp.maximum(stats["param_rms"], 1e-30)
            if "adam_count" in acc:
                adam_count = sum(acc["adam_count"])
                stats.update(
                    {
                        "mu_rms": jnp.sqrt(sum(acc["mu_sq"]) / adam_count),
                        "sqrt_nu_rms": jnp.sqrt(sum(acc["nu_sum"]) / adam_count),
                        "denom_min": jnp.min(jnp.stack(acc["denom_min"])),
                        "ratio_rms": jnp.sqrt(sum(acc["ratio_sq"]) / adam_count),
                        "ratio_max": jnp.max(jnp.stack(acc["ratio_max"])),
                    }
                )
            if "plain_adam_count" in acc and adam_lr is not None:
                plain_rms = jnp.sqrt(sum(acc["ratio_sq_plain"]) / sum(acc["plain_adam_count"]))
                stats["effective_step"] = jnp.asarray(adam_lr, jnp.float32) * plain_rms
            if "muon_count" in acc:
                stats["momentum_rms"] = jnp.sqrt(sum(acc["momentum_sq"]) / sum(acc["muon_count"]))
            out.update({f"{PREFIX}adam/{group}/{key}": value for key, value in stats.items()})
        return out


def load_imbalance(expert_counts: jax.Array) -> dict[str, jax.Array]:
    """Per layer, from the routed assignments per expert [L, E]: the busiest expert over the mean, and the
    coefficient of variation."""
    mean = jnp.maximum(jnp.mean(expert_counts, axis=-1), 1.0)
    return {
        LOAD_MAX_OVER_MEAN_PER_LAYER_KEY: jnp.max(expert_counts, axis=-1) / mean,
        LOAD_CV_PER_LAYER_KEY: jnp.std(expert_counts, axis=-1) / mean,
    }


def host_metrics(host: dict) -> dict[str, float]:
    """The logged form of a step's fetched ``losscheck/`` metrics: scalars as they are, the per-layer arrays one entry
    per layer (``losscheck/moe/layer_<i>/<name>``) plus the sum of the drops and the maxima of the imbalance."""
    out: dict[str, float] = {}
    for key, value in host.items():
        if not key.startswith(PREFIX):
            continue
        array = np.asarray(value, dtype=np.float64)
        if not key.endswith("_per_layer"):
            out[key] = float(array)
            continue
        name = key.removeprefix(f"{PREFIX}moe/").removesuffix("_per_layer")
        for i, x in enumerate(array):
            out[f"{PREFIX}moe/layer_{i}/{name}"] = float(x)
        aggregate = float(array.sum()) if key == DROPPED_PER_LAYER_KEY else float(array.max())
        out[f"{PREFIX}moe/{name}" if key == DROPPED_PER_LAYER_KEY else f"{PREFIX}moe/{name}_max"] = aggregate
    return out
