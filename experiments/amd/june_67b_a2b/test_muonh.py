# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""June MuonH on the AMD copy's parameter tree: the layer-stacked expert banks get Newton-Schulz per expert, as each
layer's unstacked bank does, ZeRO-1's expert sharding changes neither the step nor the optimizer's collectives, and
the W13 compute layout (``MARIN_W13_PARAM``) leaves the train step bit for bit as it is."""

import subprocess
import sys
import textwrap

import pytest

# experiments.grug.moe.optimizer registers the same optimizer names as the June module, and a test session can import
# both, so each check runs in its own interpreter (as experiments/june_tpu_67b_a2b/moe/test_optimizer.py does).
_PRELUDE = textwrap.dedent(
    """
    import os

    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

    import dataclasses

    import jax
    import jax.numpy as jnp
    import numpy as np
    from levanter.grug.sharding import compact_grug_mesh

    from experiments.amd.june_67b_a2b import model as amd
    from experiments.amd.june_67b_a2b.parallel import zero1_sharded
    from experiments.amd.june_67b_a2b.test_train import CONFIG
    from experiments.grug.moe_hero_ep.optimizer import ExpertNormalization
    from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

    MESH = compact_grug_mesh(expert_axis_size=2, replica_axis_size=2)
    with jax.set_mesh(MESH):
        MODEL = amd.Transformer.init(CONFIG, key=jax.random.PRNGKey(0))


    def host(tree):
        return jax.tree.map(lambda x: np.asarray(jax.device_get(x)) if isinstance(x, jax.Array) else x, tree)


    PARAMS = host(MODEL)
    GRADS = jax.tree.map(
        lambda x: np.asarray(jax.random.normal(jax.random.key(7), x.shape, x.dtype)) if isinstance(x, np.ndarray) else x,
        PARAMS,
    )


    def one_step(params, grads, expert_normalization):
        params, grads = (
            jax.tree.map(lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x, t) for t in (params, grads)
        )
        config = GrugMoeMuonHConfig(
            learning_rate=0.02, warmup=0.0, rmsnorm_to_adam=True, expert_normalization=expert_normalization
        )
        transform = config.build(num_train_steps=10)
        updates, _ = transform.update(grads, transform.init(params), params)
        return updates


    def with_stacked(tree, stacked):
        return dataclasses.replace(tree, stacked_blocks=dataclasses.replace(tree.stacked_blocks, stacked=stacked))
    """
)


def _run(check: str) -> None:
    result = subprocess.run([sys.executable, "-c", _PRELUDE + textwrap.dedent(check)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_stacked_expert_banks_step_like_each_unstacked_layer_with_per_expert_normalization():
    # The AMD copy stacks the layers (use_array_stacked_blocks), so its expert banks are 4-D [L, E, D, I]. Each layer's
    # unstacked 3-D bank gets Newton-Schulz per expert; the stacked bank must step the same, not move by raw momentum.
    _run(
        """
        experts = PARAMS.stacked_blocks.stacked.mlp.expert_mlp
        assert experts.w_gate.ndim == 4 and experts.w_down.ndim == 4, (experts.w_gate.shape, experts.w_down.shape)
        stacked = host(one_step(PARAMS, GRADS, ExpertNormalization.PER_EXPERT)).stacked_blocks.stacked.mlp.expert_mlp
        for layer in range(experts.w_gate.shape[0]):
            params_l = with_stacked(PARAMS, jax.tree.map(lambda x: x[layer], PARAMS.stacked_blocks.stacked))
            grads_l = with_stacked(GRADS, jax.tree.map(lambda x: x[layer], GRADS.stacked_blocks.stacked))
            unstacked = host(one_step(params_l, grads_l, ExpertNormalization.PER_EXPERT)).stacked_blocks.stacked
            for name in ("w_gate", "w_up", "w_down"):
                a, b = getattr(stacked, name)[layer], getattr(unstacked.mlp.expert_mlp, name)
                assert np.allclose(a, b, atol=1e-6, rtol=1e-5), (layer, name, float(np.max(np.abs(a - b))))
        """
    )


@pytest.mark.parametrize("expert_normalization", ["all_experts", "per_expert"])
def test_zero1_step_matches_the_unsharded_step_without_gathers(expert_normalization):
    # ZeRO-1 shards the expert banks over expert x replica_dcn. Newton-Schulz runs per expert, so the sharded step
    # must equal the unsharded one and its program must not gather or all-to-all any optimizer input.
    _run(
        f"""
        norm = ExpertNormalization({expert_normalization!r})
        reference = host(one_step(PARAMS, GRADS, norm))
        with jax.set_mesh(MESH):
            params = zero1_sharded(MODEL)
            grads = jax.tree.map(
                lambda p, g: jax.device_put(g, p.sharding) if isinstance(p, jax.Array) else g, params, GRADS
            )
            step = jax.jit(lambda p, g: one_step(p, g, norm))
            hlo = step.lower(params, grads).compile().as_text()
            sharded = host(step(params, grads))
        for a, b in zip(jax.tree.leaves(sharded), jax.tree.leaves(reference)):
            if isinstance(a, np.ndarray):
                assert np.allclose(a, b, atol=1e-6, rtol=1e-5), float(np.max(np.abs(a - b)))
        assert "all-gather" not in hlo and "all-to-all" not in hlo
        """
    )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("expert_normalization", "zero1", "in_kernel", "ema_beta", "microbatches"),
    [
        ("all_experts", False, True, 0.9, 2),
        ("all_experts", True, False, None, 2),
        ("per_expert", False, False, None, 2),
        ("per_expert", True, True, 0.9, 2),
        ("per_expert", True, False, 0.9, 4),
    ],
)
def test_w13_compute_layout_steps_like_the_split_one(expert_normalization, zero1, in_kernel, ema_beta, microbatches):
    # MARIN_W13_PARAM fuses the expert gate|up weights only in the compute layout: MuonH still gets the split leaves
    # and orthogonalizes each half on its own, so two train steps (losses, parameters, momentum, EMA) match the split
    # run bit for bit, with ZeRO-1, the in-kernel expert sums (XLA reference form), the EMA on or off and, at K=4,
    # the middle microbatches' scan.
    _run(
        f"""
        from experiments.amd.june_67b_a2b.test_train import assert_w13_matches_split

        def optimizer():
            return GrugMoeMuonHConfig(
                learning_rate=0.02,
                warmup=0.0,
                rmsnorm_to_adam=True,
                expert_normalization=ExpertNormalization({expert_normalization!r}),
            ).build(10)

        assert_w13_matches_split(
            optimizer, zero1={zero1}, in_kernel={in_kernel}, ema_beta={ema_beta}, microbatches={microbatches}
        )
        """
    )
