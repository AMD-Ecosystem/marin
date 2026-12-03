# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fork overlay: per-step diagnostics for loss-spike studies, behind ``MARIN_LOSSCHECK_LOGGING=1`` (default off).

With the switch on, the train step also returns, and the loop logs with the step's other metrics (one host transfer):

- ``losscheck/grad_norm``: the global norm of the gradients the optimizer gets (before its clip), and
  ``losscheck/clip_fired``: 1 when Adam's global-norm clip scaled them (``grad_norm >= max_grad_norm``, optax's rule);
- per parameter group (``parameter_group``) and over all parameters but the router bias (``all``),
  ``losscheck/adam/<group>/<stat>``, from Adam's state after the step's update, bias-corrected as the update used it
  (``m_hat = mu / (1 - b1^t)``, ``v_hat = nu / (1 - b2^t)``): ``grad_rms``, ``mu_rms`` (of ``m_hat``), ``sqrt_nu_rms``
  (RMS of ``sqrt(v_hat)``), ``denom_min`` (the smallest ``sqrt(v_hat) + eps``), ``ratio_rms`` and ``ratio_max`` (RMS
  and largest magnitude of Adam's direction ``m_hat / (sqrt(v_hat) + eps)``), ``effective_step`` (learning rate x
  ``ratio_rms``), ``update_rms`` (the update applied, weight decay and learning rate included), ``param_rms`` (the
  parameters it was applied to) and ``update_over_param``;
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

import jax
import jax.numpy as jnp
import numpy as np
import optax
from levanter.optim.config import AdamConfig, OptimizerConfig

LOSSCHECK_LOGGING_ENV = "MARIN_LOSSCHECK_LOGGING"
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


def _adam_state(opt_state) -> optax.ScaleByAdamState:
    found = [
        s
        for s in jax.tree.leaves(opt_state, is_leaf=lambda x: isinstance(x, optax.ScaleByAdamState))
        if isinstance(s, optax.ScaleByAdamState)
    ]
    if len(found) != 1:
        raise ValueError(f"{LOSSCHECK_LOGGING_ENV}=1 expects one Adam state in the optimizer state, found {len(found)}")
    return found[0]


def _learning_rate(opt_state) -> jax.Array | None:
    if isinstance(opt_state, optax.MultiStepsState):
        opt_state = opt_state.inner_opt_state
    return dict(getattr(opt_state, "hyperparams", {})).get("learning_rate")


@dataclasses.dataclass(frozen=True)
class LosscheckLogging:
    """What the in-step statistics need from the optimizer's configuration."""

    beta1: float
    beta2: float
    epsilon: float
    max_grad_norm: float | None

    @staticmethod
    def from_optimizer_config(config: OptimizerConfig) -> LosscheckLogging:
        if not isinstance(config, AdamConfig) or config.nesterov:
            raise ValueError(f"{LOSSCHECK_LOGGING_ENV}=1 needs Levanter's AdamConfig without nesterov, got {config!r}")
        return LosscheckLogging(config.beta1, config.beta2, config.epsilon, config.max_grad_norm)

    def step_metrics(self, *, grads, params, updates, opt_state) -> dict[str, jax.Array]:
        """The gradient-norm and Adam statistics of a step, inside the jitted step. ``params`` are the parameters the
        update was computed for, ``updates`` the update applied to them, ``opt_state`` the state the update returned."""
        grad_norm = optax.global_norm(grads)
        out: dict[str, jax.Array] = {GRAD_NORM_KEY: grad_norm}
        if self.max_grad_norm:
            # optax.clip_by_global_norm scales unless grad_norm < max_grad_norm.
            out[CLIP_FIRED_KEY] = (grad_norm >= self.max_grad_norm).astype(jnp.float32)
        adam = _adam_state(opt_state)
        structure = jax.tree.structure(params)
        for name, tree in (("grads", grads), ("updates", updates), ("mu", adam.mu), ("nu", adam.nu)):
            if jax.tree.structure(tree) != structure:
                raise ValueError(f"{LOSSCHECK_LOGGING_ENV}=1: the {name} tree differs from the parameters'")
        t = adam.count.astype(jnp.float32)
        mu_scale = 1.0 / (1.0 - jnp.float32(self.beta1) ** t)
        nu_scale = 1.0 / (1.0 - jnp.float32(self.beta2) ** t)
        eps = jnp.float32(self.epsilon)

        sums: dict[str, dict[str, list]] = {}
        leaves = zip(
            jax.tree_util.tree_leaves_with_path(params),
            jax.tree.leaves(grads),
            jax.tree.leaves(updates),
            jax.tree.leaves(adam.mu),
            jax.tree.leaves(adam.nu),
            strict=True,
        )
        for (path, p), g, u, mu, nu in leaves:
            f32 = jnp.float32
            p, g, u = p.astype(f32), g.astype(f32), u.astype(f32)
            m_hat = mu.astype(f32) * mu_scale
            v_hat = nu.astype(f32) * nu_scale
            denom = jnp.sqrt(v_hat) + eps
            ratio = m_hat / denom
            leaf = {
                "count": jnp.float32(p.size),
                "grad_sq": jnp.sum(g * g),
                "mu_sq": jnp.sum(m_hat * m_hat),
                "nu_sum": jnp.sum(v_hat),
                "denom_min": jnp.min(denom),
                "ratio_sq": jnp.sum(ratio * ratio),
                "ratio_max": jnp.max(jnp.abs(ratio)),
                "update_sq": jnp.sum(u * u),
                "param_sq": jnp.sum(p * p),
            }
            own = parameter_group(path)
            for group in (own,) if own == ROUTER_BIAS_GROUP else (own, ALL_GROUP):
                acc = sums.setdefault(group, {})
                for key, value in leaf.items():
                    acc.setdefault(key, []).append(value)

        lr = _learning_rate(opt_state)
        for group, acc in sums.items():
            count = sum(acc["count"])
            stats = {
                "grad_rms": jnp.sqrt(sum(acc["grad_sq"]) / count),
                "mu_rms": jnp.sqrt(sum(acc["mu_sq"]) / count),
                "sqrt_nu_rms": jnp.sqrt(sum(acc["nu_sum"]) / count),
                "denom_min": jnp.min(jnp.stack(acc["denom_min"])),
                "ratio_rms": jnp.sqrt(sum(acc["ratio_sq"]) / count),
                "ratio_max": jnp.max(jnp.stack(acc["ratio_max"])),
                "update_rms": jnp.sqrt(sum(acc["update_sq"]) / count),
                "param_rms": jnp.sqrt(sum(acc["param_sq"]) / count),
            }
            stats["update_over_param"] = stats["update_rms"] / jnp.maximum(stats["param_rms"], 1e-30)
            if lr is not None:
                stats["effective_step"] = jnp.asarray(lr, jnp.float32) * stats["ratio_rms"]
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
