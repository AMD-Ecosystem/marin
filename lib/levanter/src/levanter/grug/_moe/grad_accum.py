# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Expert weight gradients summed inside the expert weight-gradient kernel.

Gradient accumulation over microbatches keeps a float32 sum of every weight's gradient. For the stacked expert weights
each layer's bf16 gradient would otherwise be written out and then added into its layer of the sums by a separate
float32 pass. ``ExpertGradAccumulator`` carries the sums into ``ring_filtered`` instead: with the FlyDSL expert kernels
(``flydsl_expert``) each layer's expert matmuls fold their weight gradients into that layer of the sums in the
backward, inside jax-flydsl's ``grouped_gemm_bf16_wgrad_accum``.
"""

import dataclasses
from typing import Any, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp

GradAccumulation: TypeAlias = Literal["init", "accum", "final"]
"""How a weight gradient goes into layer ``layer`` of a float32 accumulator: "init" sets it, "accum" adds it (both
return the updated accumulator as the cotangent of the one passed in), "final" only reads it and gives the weight the
bf16 running sum including this gradient as its cotangent."""


class ExpertGradAccumulator(eqx.Module):
    """Float32 sums of the stacked expert weight gradients, threaded through a layer scan and its MoE layers.

    Each sum is ``[L, S, E, ...]``: L layers, then one row per batch shard holding that device's partial sum (the
    ``unreduced`` gradient as an ordinary array, so it can cross a ``shard_map``), then the weight's own expert-sharded
    shape. ``w_gate`` and ``w_up`` are ``[L, S, E, D, I]`` and ``w_down`` is ``[L, S, E, I, D]``; for a fused expert
    gate|up weight (``MoEExpertMlp.w_gate_up``) both are None and ``w_gate_up`` is ``[L, S, E, D, 2I]`` (fork overlay).

    ``layer`` is the scan's layer index, set per layer. ``mode`` (``GradAccumulation``): with "init" and "accum" the MoE
    returns the sums and its backward sets or adds each weight gradient into the cotangent of those returned sums, which
    becomes theirs; differentiate with ``jax.vjp`` and seed that cotangent with the running sums. With "final" the sums
    are only read: each expert weight's own cotangent is the bf16 sum including this gradient.
    """

    w_gate: jax.Array | None
    w_up: jax.Array | None
    w_down: jax.Array
    layer: jax.Array | None = None
    mode: GradAccumulation = eqx.field(static=True, default="accum")
    w_gate_up: jax.Array | None = None

    def __check_init__(self):
        if (self.w_gate_up is None) == (self.w_gate is None or self.w_up is None):
            raise ValueError("an ExpertGradAccumulator holds w_gate and w_up, or w_gate_up")

    def at_layer(self, layer: jax.Array) -> "ExpertGradAccumulator":
        return dataclasses.replace(self, layer=layer)

    def without_layer(self) -> "ExpertGradAccumulator":
        return dataclasses.replace(self, layer=None)


def local_view(x: jax.Array) -> jax.Array:
    """One device's block of a sum inside a ``shard_map``, ``[L, 1, E_local, ...]``, as the kernel's ``[L, E_local, ...]``."""
    return x.reshape(x.shape[0], *x.shape[2:])


def from_local_view(x: jax.Array) -> jax.Array:
    return x.reshape(x.shape[0], 1, *x.shape[1:])


def accumulate_reference(dw: jax.Array, acc: Any, layer: jax.Array, mode: GradAccumulation) -> Any:
    """jax-flydsl's ``grouped_gemm_bf16_wgrad_accum`` contract in XLA, for a weight gradient ``dw`` computed elsewhere:
    "init"/"accum" set/add ``f32(dw)`` to layer ``layer`` of ``acc`` (one float32 array or two column halves) and
    return it, "final" returns ``acc[layer] + f32(dw)`` rounded to ``dw``'s dtype (bf16 for the kernel)."""
    dtype = dw.dtype
    # The kernel rounds the gradient to its dtype before the float32 add; the barrier keeps XLA from eliding that
    # rounding (it drops a convert to bf16 and back as a no-op).
    dw = jax.lax.optimization_barrier(dw).astype(jnp.float32)
    parts = tuple(acc) if isinstance(acc, (tuple, list)) else (acc,)
    if mode == "final":
        return (jnp.concatenate([p[layer] for p in parts], axis=-1) + dw).astype(dtype)
    pieces = jnp.split(dw, len(parts), axis=-1)
    new = tuple(
        p.at[layer].set(d) if mode == "init" else p.at[layer].add(d) for p, d in zip(parts, pieces, strict=True)
    )
    return new if isinstance(acc, (tuple, list)) else new[0]
