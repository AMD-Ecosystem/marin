# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""``MARIN_LEGACY_LOGISTIC=1`` (fork overlay): lower ``lax.logistic`` on ROCm as JAX did before 4905dd009162.

That JAX commit made the GPU lowering of ``logistic_p`` (``jax.nn.sigmoid``, hence ``jax.nn.silu``) preserve subnormal
outputs: ``select(x >= 0, 1, e) / (1 + e)`` with ``e = exp(-|x|)``, instead of ``1 / (1 + exp(-x))``. On MI355X XLA then
writes the select's ``pred`` mask from each forward SwiGLU fusion and reads it back in the backward (about 5 ms per
step of the June model). Before that commit, and on CPU and TPU still, the default lowering is ``1 / (1 + exp(-x))``.

``install()`` puts a ROCm lowering rule for ``logistic_p`` in front of whatever JAX registered. It reads the switch
when it lowers: with ``MARIN_LEGACY_LOGISTIC=1`` it lowers the pre-4905dd009162 ``logistic_impl`` (copied below), so
the program is the one a JAX with that commit reverted would give, otherwise it calls JAX's own rule unchanged. JAX
caches lowerings within a process, so set the switch before the first lowering. Only
the lowering changes: the JVP rule (``g * ans * (1 - ans)``) is JAX's, so the backward keeps its form. Pallas kernels
lower ``logistic`` with their own rules and are unaffected.

Numerics: for ``x >= 0`` both forms are ``1 / (1 + exp(-x))``. For ``x < 0`` the result is ``1 / (1 + exp(-x))``
instead of ``exp(x) / (1 + exp(x))``, rounded differently, and 0 instead of a subnormal below about -88 (float32).

This uses JAX's private lowering registry (``jax._src``); ``install()`` raises if it does not look as expected.
"""

import os

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import config as jax_config
from jax._src.interpreters import mlir
from jax._src.lax import lax as lax_internal

LEGACY_LOGISTIC_ENV = "MARIN_LEGACY_LOGISTIC"
_PLATFORM = "rocm"


def legacy_logistic_enabled() -> bool:
    """``MARIN_LEGACY_LOGISTIC`` (unset or empty: off), read when ``logistic`` is lowered."""
    flag = os.environ.get(LEGACY_LOGISTIC_ENV) or "0"
    if flag not in ("0", "1"):
        raise ValueError(f"{LEGACY_LOGISTIC_ENV} must be 0 or 1, got {flag!r}")
    return flag == "1"


def legacy_logistic_impl(x, accuracy):
    """``jax._src.lax.lax.logistic_impl`` as of 4905dd009162's parent, verbatim but for the imports."""
    one = lax_internal._const(x, 1)
    accurate = getattr(jax_config, "jax_accurate_logistic", None)
    if (
        accuracy is lax_internal.AccuracyMode.HIGHEST
        and accurate is not None
        and accurate.value
        and jnp.issubdtype(x.dtype, np.floating)
    ):
        e = lax.exp(lax.neg(lax.abs(x)), accuracy=accuracy)
        one_plus_e = lax.add(one, e)
        return lax.select(lax.ge(x, lax_internal._const(x, 0)), lax.div(one, one_plus_e), lax.div(e, one_plus_e))
    return lax.div(one, lax.add(one, lax.exp(lax.neg(x))))


_legacy_lowering = mlir.lower_fun(legacy_logistic_impl, multiple_results=False)
# JAX's own ROCm (or default) lowering rule for logistic_p, as install() found it.
_jax_rule = None


def install() -> None:
    """Register the switchable ROCm rule; idempotent."""
    global _jax_rule
    if _jax_rule is not None:
        return
    prim = lax_internal.logistic_p
    if prim.name != "logistic":
        raise RuntimeError(f"jax._src.lax.lax.logistic_p is {prim.name!r}; check the JAX version")
    entry = mlir._platform_specific_lowerings[_PLATFORM].get(prim) or mlir._lowerings.get(prim)
    if entry is None:
        raise RuntimeError("JAX has no lowering rule for logistic_p")

    def rule(ctx, x, *, accuracy):
        if legacy_logistic_enabled():
            return _legacy_lowering(ctx, x, accuracy=accuracy)
        return _jax_rule(ctx, x, accuracy=accuracy)

    _jax_rule = entry.rule
    mlir.register_lowering(prim, rule, platform=_PLATFORM, inline=entry.inline)
