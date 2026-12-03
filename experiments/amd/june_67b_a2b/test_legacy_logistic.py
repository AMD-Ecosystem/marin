# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""``MARIN_LEGACY_LOGISTIC``: the ROCm lowering of ``logistic`` with the switch on and off, lowered on CPU."""

import re

import jax
import jax.numpy as jnp
import pytest
from jax._src.interpreters import mlir
from jax._src.lax import lax as lax_internal

from experiments.amd.june_67b_a2b import legacy_logistic
from experiments.amd.june_67b_a2b import model as amd


def _lowered(fn, x, platform: str) -> str:
    # JAX caches the lowering of jitted callees (jax.nn.silu) per process, whatever the switch says.
    jax.clear_caches()
    return jax.jit(fn).trace(x).lower(lowering_platforms=(platform,)).as_text()


def _ops(text: str) -> list[str]:
    """The StableHLO op sequence without constants and their broadcasts: newer JAX's CPU rule shares one broadcast 1
    (``full_like``) where the pre-4905dd009162 rule builds two (``_const``), which XLA's CSE makes the same HLO."""
    return [op for op in re.findall(r"stablehlo\.(\w+)", text) if op not in ("constant", "broadcast_in_dim")]


def _subnormal_preserving(x, accuracy):
    """JAX's GPU lowering since 4905dd009162: ``select(x >= 0, 1, e) / (1 + e)``, ``e = exp(-|x|)``."""
    del accuracy
    one = jnp.ones_like(x)
    e = jnp.exp(-jnp.abs(x))
    return jnp.where(x >= 0, one, e) / (one + e)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("fn", [jax.nn.silu, jax.nn.sigmoid])
def test_switch_lowers_logistic_on_rocm_as_jax_does_on_cpu(fn, dtype, monkeypatch):
    # The model module installs the rule; the CPU lowering is JAX's 1 / (1 + exp(-x)), the pre-4905dd009162 GPU one.
    assert legacy_logistic._jax_rule is not None and amd.install_legacy_logistic is legacy_logistic.install
    x = jnp.linspace(-100, 100, 64, dtype=dtype)
    monkeypatch.setenv(legacy_logistic.LEGACY_LOGISTIC_ENV, "1")
    rocm = _lowered(fn, x, "rocm")
    assert "select" not in rocm
    assert _ops(rocm) == _ops(_lowered(fn, x, "cpu"))


def test_switch_off_keeps_jax_rocm_lowering(monkeypatch):
    # Stand in a subnormal-preserving JAX rule (what the pinned JAX registers for GPU) behind the installed one.
    monkeypatch.setattr(legacy_logistic, "_jax_rule", mlir.lower_fun(_subnormal_preserving, multiple_results=False))
    x = jnp.linspace(-100, 100, 64, dtype=jnp.bfloat16)
    monkeypatch.delenv(legacy_logistic.LEGACY_LOGISTIC_ENV, raising=False)
    off = _lowered(jax.nn.silu, x, "rocm")
    assert "select" in off
    monkeypatch.setenv(legacy_logistic.LEGACY_LOGISTIC_ENV, "0")
    assert _lowered(jax.nn.silu, x, "rocm") == off
    monkeypatch.setenv(legacy_logistic.LEGACY_LOGISTIC_ENV, "1")
    assert _ops(_lowered(jax.nn.silu, x, "rocm")) == _ops(_lowered(jax.nn.silu, x, "cpu"))


def test_backward_is_jax_jvp_rule(monkeypatch):
    # Only the lowering changes: the gradient's jaxpr is JAX's own.
    x = jnp.linspace(-4, 4, 16, dtype=jnp.float32)
    want = str(jax.make_jaxpr(jax.grad(lambda v: jnp.sum(jax.nn.silu(v))))(x))
    monkeypatch.setenv(legacy_logistic.LEGACY_LOGISTIC_ENV, "1")
    assert str(jax.make_jaxpr(jax.grad(lambda v: jnp.sum(jax.nn.silu(v))))(x)) == want
    assert lax_internal.logistic_p.name in want


def test_rejects_other_values(monkeypatch):
    monkeypatch.setenv(legacy_logistic.LEGACY_LOGISTIC_ENV, "on")
    with pytest.raises(ValueError):
        legacy_logistic.legacy_logistic_enabled()
