# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""June MuonH on the AMD copy's parameter tree: the layer-stacked expert banks get Newton-Schulz per expert, as each
layer's unstacked bank does, ZeRO-1's expert sharding changes neither the step nor the optimizer's collectives, and
the W13 compute layout (``MARIN_W13_PARAM``) leaves the train step bit for bit as it is."""

import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from levanter.optim.util import NEWTON_SCHULZ_COEFFICIENTS

from experiments.grug.moe_hero_ep.grugmuon_hero import _zeropower_via_newtonschulz_local
from experiments.june_tpu_67b_a2b.moe.packed_newton_schulz import plan_layout, spread_axes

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


# ---------------------------------------------------------------------------------------------------------------------
# Packed dense Newton-Schulz (dense_orthogonalization="packed", experiments/june_tpu_67b_a2b/moe/packed_newton_schulz.py)

_PACKED_PRELUDE = textwrap.dedent(
    """
    import logging
    import re

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import PartitionSpec as P
    from jax.sharding import reshard
    from levanter.grug.sharding import compact_grug_mesh
    from levanter.optim.grugmuon import _grug_scale_with_muon, _zeropower_via_newtonschulz_replicated

    from experiments.june_tpu_67b_a2b.moe import packed_newton_schulz as packed_ns
    from experiments.june_tpu_67b_a2b.moe.optimizer import scale_with_grug_muonh

    D = 128


    def synthetic_tree(layers, offset, small_integers=False):
        # June's dense MuonH shapes at a small width: square attention / shared-expert stacks, a k/v stack with the
        # long side first, GatedNorm stacks in both orientations, top-level 2-D GatedNorms, a 2-D square leaf, and a
        # None-padded slot where the wrapper leaves out the 4-D expert banks.
        #
        # XLA:CPU picks a reduction order per program (batch count, the producer's fusion), and the Frobenius
        # normalization that starts Newton-Schulz rounds to bf16, where one flipped bit grows to about 1e-2 through
        # the iterations. ``small_integers`` draws -1, 0 or 1, whose sums of squares are exact in any order (so are
        # those of the momentum-0.5 directions built from them), which makes bitwise comparisons well defined.
        shapes = {
            "q": (layers, D, D), "o": (layers, D, D), "k": (layers, D, 32), "v": (layers, D, 32),
            "gn_down": (layers, D, 8), "gn_up": (layers, 8, D), "top_down": (D, 8), "top_up": (8, D),
            "square": (D, D),
        }
        key = jax.random.key(offset)
        def draw(i, shape):
            if small_integers:
                return jax.random.randint(jax.random.fold_in(key, i), shape, -1, 2).astype(jnp.float32)
            return jax.random.normal(jax.random.fold_in(key, i), shape)

        tree = {k: draw(i, s) for i, (k, s) in enumerate(sorted(shapes.items()))}
        tree["experts"] = None
        return tree


    def replicated(tree):
        return jax.tree.map(lambda x: reshard(x, P()), tree)


    def host(tree):
        return jax.tree.map(lambda x: np.asarray(jax.device_get(x)), tree)


    def run_steps(transform, grads, params, steps=3):
        # ``steps`` updates, each applied before the next; the gradient changes every step. Returns the host
        # (updates, momentum) of each step, the final momentum's shardings and the step's compiled HLO.
        params, grads = replicated(params), replicated(grads)
        state = jax.jit(transform.init)(params)
        step = jax.jit(transform.update)
        hlo = step.lower(grads, state, params).compile().as_text()
        out = []
        for i in range(steps):
            g = jax.tree.map(lambda x: x * (1.0 + i), grads)
            updates, state = step(g, state, params)
            out.append((host(updates), host(state.momentum_buffer)))
            params = jax.tree.map(lambda p, u: p + u, params, updates)
        shardings = jax.tree.map(lambda x: x.sharding.spec, state.momentum_buffer)
        return out, shardings, hlo


    def assert_bitwise(a, b, what):
        for (path, x), y in zip(jax.tree_util.tree_leaves_with_path(a), jax.tree.leaves(b), strict=True):
            assert np.array_equal(x, y), (what, jax.tree_util.keystr(path), float(np.max(np.abs(x - y))))


    THIN = 8


    def relative_distance(x, y):
        return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30))


    def assert_close(a, b, what, tolerance=1e-4, thin_tolerance=0.1):
        # Relative Frobenius distance per leaf, on normal draws. XLA:CPU picks the Newton-Schulz normalization's
        # reduction order per program and one bf16 bit of it moves a thin matrix's small singular values through the
        # quintic's steep part five times: the replicated reference's own 8 x 128 GatedNorm matrices move by a few
        # percent with the surrounding program, the other leaves by about 1e-5. So only the thin leaves get the
        # loose bound; a wrong matrix or orientation moves any leaf by ~1.
        for (path, x), y in zip(jax.tree_util.tree_leaves_with_path(a), jax.tree.leaves(b), strict=True):
            bound = thin_tolerance if min(x.shape[-2:]) <= THIN else tolerance
            distance = relative_distance(x, y)
            assert distance <= bound, (what, jax.tree_util.keystr(path), distance)


    def assert_ulps(a, b, params, what, ulps=4, owner_tail=False):
        # The hyperball's norms may reduce in another order (see packed_newton_schulz: the replicated path reads a
        # tall leaf's update through Newton-Schulz's transpose), which its cancelling ``new / |new| * |param| - param``
        # turns into a few ulps of the parameter: bound a tall stack's update by that, and require the other leaves
        # bitwise. The owner-side hyperball (``owner_tail``) reduces over the owner's slot stack: on CPU the square
        # stacks and the 2-D leaves stay bitwise and the other stacks, tall or wide, get the ulp bound.
        for (path, x), y, p in zip(jax.tree_util.tree_leaves_with_path(a), jax.tree.leaves(b), jax.tree.leaves(params)):
            if owner_tail:
                reordered = x.ndim == 3 and x.shape[1] != x.shape[2]
            else:
                reordered = x.ndim == 3 and x.shape[1] > x.shape[2]
            bound = ulps * np.spacing(np.float32(np.max(np.abs(p), initial=0.0))) if reordered else 0.0
            assert np.max(np.abs(x - y), initial=0.0) <= bound, (
                what, jax.tree_util.keystr(path), float(np.max(np.abs(x - y), initial=0.0)), float(bound)
            )


    def assert_no_conditional(hlo):
        # A device-dependent ``switch`` compiles to a runtime ``conditional``, which syncs the host on GPU.
        assert "conditional(" not in hlo, [l for l in hlo.splitlines() if "conditional(" in l][:3]


    def assert_gathers_split_per_leaf(hlo, largest_leaf):
        # Every instruction reading a gathered buffer outputs at most one leaf: no group-wide copy of the gathered
        # update (a concatenation of a group that every leaf of it reads, which XLA writes out as a buffer).
        gathered = set(re.findall(r"^\\s*(%[\\w.-]+) = .*? all-gather(?:-done)?\\(", hlo, flags=re.M))
        assert gathered, "no all-gather"
        for line in hlo.splitlines():
            m = re.match(r"\\s*(%[\\w.-]+) = (.*?) [\\w-]+\\((.*?)\\)", line)
            if not m or m.group(1) in gathered or not gathered & set(re.findall(r"%[\\w.-]+", m.group(3))):
                continue
            for dims in re.findall(r"\\w+\\[([\\d,]*)\\]", m.group(2)):
                assert int(np.prod([int(d) for d in dims.split(",") if d])) <= largest_leaf, line.strip()[:200]


    def collectives(hlo):
        # (kind, element type, group size) of every all-gather / all-to-all / all-reduce in ``hlo``, whose replica
        # groups XLA:CPU prints as the mesh and the axes each group spans.
        found = []
        for line in hlo.splitlines():
            m = re.search(r"= \\(?(\\w+)\\[.*? (all-gather|all-to-all|all-reduce)(?:-start)?\\(", line)
            if not m:
                continue
            groups = re.search(r"replica_groups=mesh\\[([^\\]]*)\\] \\{([^}]*)\\}", line)
            size = None
            if groups:
                sizes = {k.strip("'"): int(v) for k, v in (item.split("=") for item in groups.group(1).split(","))}
                size = int(np.prod([sizes[a.strip("'")] for a in groups.group(2).split(",")]))
            found.append((m.group(2), m.group(1), size))
        return found
    """
)


def _run_on(devices: int, check: str) -> str:
    env = (
        'import os\nos.environ["JAX_PLATFORMS"] = "cpu"\n'
        f'os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count={devices}"\n'
    )
    result = subprocess.run(
        [sys.executable, "-c", env + _PACKED_PRELUDE + textwrap.dedent(check)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_split_remainder_layout_puts_no_pad_slot_across_nodes():
    # June's dense MuonH groups at 2, 8 and 16 nodes of 8: the 130 square matrices split into floor(130 / S) per
    # device over every node and a remainder over the node's 8 GPUs; k/v and GatedNorm stay in the node.
    layers, d = 26, 2560
    shapes = [(layers, d, d)] * 5 + [(layers, d, 640)] * 2 + [(layers, d, 128), (layers, 128, d)] * 2
    shapes += [(d, 128), (128, d)] * 2
    for replicas, square_slots in ((2, 9), (8, 3), (16, 2)):
        mesh = {"replica_dcn": replicas, "data": 1, "expert": 8, "context": 1, "model": 1}
        layout = plan_layout(shapes, ("replica_dcn", "expert"), ("expert",), mesh)
        assert layout.size == 8 * replicas and layout.local_size == 8
        square, kv, down, up = layout.groups
        assert (square.n, kv.n, down.n, up.n) == (130, 52, 54, 54)
        assert square.slots == square_slots and square.k_main == 130 // layout.size
        assert kv.k_main == down.k_main == up.k_main == 0
        for g in layout.groups:
            table = layout.slot_table(g)
            main, rest = table[:, : g.k_main], table[:, g.k_main :]
            # Every matrix spread over the nodes is real, and owned once.
            assert (main >= 0).all() and sorted(main.ravel()) == list(range(g.k_main * layout.size))
            # Each node holds the remainder once; pad slots (-1) only in this node-local part.
            for node in range(replicas):
                owned = rest[node * 8 : (node + 1) * 8].ravel()
                assert sorted(owned[owned >= 0]) == list(range(g.k_main * layout.size, g.n))
    # Within the node everything is node-local, padded to 17 square matrices per GPU.
    layout = plan_layout(shapes, ("expert",), ("expert",), {"replica_dcn": 2, "expert": 8})
    assert [g.slots for g in layout.groups] == [17, 7, 7, 7]


def test_spread_axes_follow_the_device_placement():
    names = ("replica_dcn", "data", "expert", "context", "model")
    devices = np.arange(16).reshape(2, 1, 8, 1, 1)
    mesh = dict(zip(names, devices.shape, strict=True))
    by_node = {d: d // 8 for d in range(16)}.__getitem__
    assert spread_axes(mesh, "intra_node", devices, by_node) == (("expert",), ("expert",))
    assert spread_axes(mesh, "all", devices, by_node) == (("replica_dcn", "expert"), ("expert",))
    # A layout whose expert groups straddle two hosts: intra_node refuses it, all spreads over the replicas only.
    straddling = {d: d % 2 for d in range(16)}.__getitem__
    with pytest.raises(ValueError, match="span hosts"):
        spread_axes(mesh, "intra_node", devices, straddling)
    assert spread_axes(mesh, "all", devices, straddling) == (("replica_dcn",), ())
    # A context axis whose groups span hosts is left out; a node-local one is spread over.
    devices = np.arange(16).reshape(1, 1, 4, 4, 1)
    mesh = dict(zip(names, devices.shape, strict=True))
    context_across = {d: d % 4 // 2 for d in range(16)}.__getitem__
    assert spread_axes(mesh, "intra_node", devices, context_across) == (("expert",), ("expert",))
    assert spread_axes(mesh, "intra_node", devices, lambda d: 0) == (("expert", "context"), ("expert", "context"))


@pytest.mark.timeout(900)
@pytest.mark.parametrize("replicas", [2, 8])
@pytest.mark.parametrize("scope", ["intra_node", "all"])
def test_packed_newton_schulz_matches_each_matrix_bitwise(replicas, scope):
    # Every packed matrix's Newton-Schulz output is the replicated path's, bit for bit, with remainders on both
    # parts (2L + 1 square matrices over S = 8 or 8R devices), a zero-gradient layer and every orientation. Small
    # integer inputs keep the normalization's reduction order out of it (``synthetic_tree``).
    _run_on(
        8 * replicas,
        f"""
        mesh = compact_grug_mesh(expert_axis_size=8, replica_axis_size={replicas})
        layers = 4 * {replicas} + 1
        grads, params = synthetic_tree(layers, 0, small_integers=True), synthetic_tree(layers, 1, small_integers=True)
        grads["q"] = grads["q"].at[1].set(0.0)
        with jax.set_mesh(mesh):
            grads, params = replicated(grads), replicated(params)
            names = [k for k in sorted(grads) if grads[k] is not None]
            plan = packed_ns.make_plan([grads[k] for k in names], {scope!r}, False)
            square = plan.layout.groups[[g.shape for g in plan.layout.groups].index((D, D))]
            assert square.n == 2 * layers + 1 and square.k_rest == 1, square
            packed = jax.jit(
                lambda g: packed_ns.packed_directions(plan, g, steps=5, eps=1e-8, coefficient_type="quintic")
            )
            out = packed([grads[k] for k in names])
            muon = _grug_scale_with_muon(momentum=0.0, nesterov=False, muon_eps=1e-8)
            reference = jax.jit(lambda g, p: muon.update(g, muon.init(p), p)[0])(grads, params)
            assert_no_conditional(packed.lower([grads[k] for k in names]).compile().as_text())
        for name, u in zip(names, out):
            scaled = np.asarray(u.astype(jnp.float32) * packed_ns.shape_scale(grads[name].shape[-2:]))
            assert np.array_equal(scaled, np.asarray(reference[name])), name
        assert np.all(np.asarray(out[names.index("q")][1]) == 0)

        # On normal draws the normalization may reduce in another order in each program (``synthetic_tree``): each
        # packed matrix is the per-matrix Newton-Schulz jitted on its own within that sensitivity (``assert_close``).
        normal = synthetic_tree(layers, 2)
        with jax.set_mesh(mesh):
            normal = replicated(normal)
            out = packed([normal[k] for k in names])
            alone = jax.jit(lambda x: _zeropower_via_newtonschulz_replicated(x, 5, 1e-8, "quintic"))
        for name, u in zip(names, out):
            x, u = np.asarray(normal[name]), np.asarray(u.astype(jnp.float32))
            for i, matrix in enumerate(x if x.ndim == 3 else x[None]):
                got = u[i] if x.ndim == 3 else u
                expected = np.asarray(alone(jnp.asarray(matrix)))
                assert_close({{(name, i): got}}, {{(name, i): expected}}, "normal draws", tolerance=1e-3)
        """,
    )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("replicas", "scope", "zero", "layers"),
    [
        (2, "intra_node", True, None),
        (2, "all", True, None),
        (2, "all", False, None),
        (8, "intra_node", True, None),
        (8, "all", True, None),
        # Fewer matrices per group than spread devices: no group spreads over the nodes (k_main = 0).
        (2, "all", True, 2),
        (2, "intra_node", False, 2),
    ],
)
def test_packed_muonh_steps_match_the_replicated_steps(replicas, scope, zero, layers):
    # Three MuonH steps (momentum, Nesterov, Newton-Schulz, shape scale, hyperball), applied in turn. The momentum is
    # bitwise the replicated path's, sharded over the spread devices with ZeRO-dense. With small integer inputs and
    # momentum 0.5 (exact Newton-Schulz inputs, ``synthetic_tree``) the updates are bitwise but for a few ulps on the
    # tall stacks (``assert_ulps``); with June's momentum on normal draws, within the reference's own reduction-order
    # sensitivity (``assert_close``).
    layers = layers or 4 * replicas + 1
    _run_on(
        8 * replicas,
        f"""
        mesh = compact_grug_mesh(expert_axis_size=8, replica_axis_size={replicas})
        layers = {layers}
        packed_settings = dict(dense_orthogonalization="packed", dense_ns_scope={scope!r}, dense_zero={zero})
        # At 2 layers the bf16 Newton-Schulz's reduction-order sensitivity on normal draws reaches ~1e-2 on the k/v
        # stacks, so the normal-draw comparison (``assert_close``) runs on the larger trees only.
        variants = ((True, 0.5), (False, 0.95)) if layers > 2 else ((True, 0.5),)
        for small_integers, momentum in variants:
            grads = synthetic_tree(layers, 0, small_integers)
            params = synthetic_tree(layers, 1, small_integers)
            grads["q"] = grads["q"].at[1].set(0.0)
            with jax.set_mesh(mesh):
                reference, _, reference_hlo = run_steps(
                    scale_with_grug_muonh(momentum=momentum, learning_rate=0.02), grads, params
                )
                transform = scale_with_grug_muonh(momentum=momentum, learning_rate=0.02, **packed_settings)
                packed, momentum_specs, hlo = run_steps(transform, grads, params)
            for (ref_updates, ref_momentum), (updates, momentum_buffer) in zip(reference, packed, strict=True):
                assert_bitwise(momentum_buffer, ref_momentum, "momentum")
                if small_integers:
                    assert_ulps(updates, ref_updates, params, "update")
                else:
                    assert_close(updates, ref_updates, "update")
        axes = ("replica_dcn", "expert") if {scope!r} == "all" else "expert"
        if {zero}:
            assert momentum_specs["q"] == P(None, None, axes) and momentum_specs["k"] == P(None, axes, None)
        else:
            assert all(e is None for e in momentum_specs["q"]) and all(e is None for e in momentum_specs["k"])
        assert momentum_specs["experts"] is None

        assert_no_conditional(hlo)
        assert_gathers_split_per_leaf(hlo, layers * D * D)
        # Only 16-bit collectives: no f32 gather.
        found = collectives(hlo)
        assert not collectives(reference_hlo), collectives(reference_hlo)
        gathers = [c for c in found if c[0] == "all-gather"]
        assert all(c[1] == "u16" for c in found), found
        local, spread = 8, 8 * {replicas}
        if {scope!r} == "intra_node":
            # One gather inside each node.
            assert [c[2] for c in gathers] == [local], found
        else:
            # The square group's main part over every device (when it has a matrix per device), the rest in the node.
            expected = [local, spread] if 2 * layers + 1 >= spread else [local]
            assert sorted(c[2] for c in gathers) == expected, found
        to_all = [c for c in found if c[0] == "all-to-all"]
        # ZeRO-dense hands each owner its matrices with one all-to-all per group, over all the spread devices.
        assert len(to_all) == (4 if {zero} else 0), found
        assert all(c[2] == (local if {scope!r} == "intra_node" else spread) for c in to_all), found
        """,
    )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(("scope", "zero"), [("intra_node", True), ("all", True), ("all", False)])
def test_packed_owner_tail_runs_the_hyperball_on_the_owner(scope, zero):
    # ``dense_owner_tail``: each owner applies the shape scale and hyperball to its own matrices and the f32 delta is
    # gathered (32-bit), so no device runs the tail over every dense parameter. The momentum stays bitwise the
    # replicated path's; the updates are bitwise on the square stacks and 2-D leaves and within a few ulps of the
    # parameter on the other stacks (the hyperball norms reduce over the owner's slot stack), and within the
    # reference's own sensitivity on normal draws.
    _run_on(
        16,
        f"""
        mesh = compact_grug_mesh(expert_axis_size=8, replica_axis_size=2)
        layers = 9
        settings = dict(
            dense_orthogonalization="packed", dense_ns_scope={scope!r}, dense_zero={zero}, dense_owner_tail=True
        )
        for small_integers, momentum in ((True, 0.5), (False, 0.95)):
            grads = synthetic_tree(layers, 0, small_integers)
            params = synthetic_tree(layers, 1, small_integers)
            grads["q"] = grads["q"].at[1].set(0.0)
            with jax.set_mesh(mesh):
                reference, _, _ = run_steps(scale_with_grug_muonh(momentum=momentum, learning_rate=0.02), grads, params)
                transform = scale_with_grug_muonh(momentum=momentum, learning_rate=0.02, **settings)
                owner, momentum_specs, hlo = run_steps(transform, grads, params)
            for (ref_updates, ref_momentum), (updates, momentum_buffer) in zip(reference, owner, strict=True):
                assert_bitwise(momentum_buffer, ref_momentum, "momentum")
                if small_integers:
                    assert_ulps(updates, ref_updates, params, "update", owner_tail=True)
                else:
                    assert_close(updates, ref_updates, "update")
            # The zeroed matrix stays a zero update (as on the replicated path).
            assert np.all(owner[0][0]["q"][1] == reference[0][0]["q"][1])

        assert_no_conditional(hlo)
        assert_gathers_split_per_leaf(hlo, layers * D * D)
        found = collectives(hlo)
        # The gathers carry the f32 delta (32 bits); ZeRO-dense's all-to-alls still carry the bf16 direction.
        gathers = [c for c in found if c[0] == "all-gather"]
        assert gathers and all(c[1] == "u32" for c in gathers), found
        to_all = [c for c in found if c[0] == "all-to-all"]
        assert len(to_all) == (4 if {zero} else 0) and all(c[1] == "u16" for c in to_all), found
        assert not [c for c in found if c[0] == "all-reduce"], found
        """,
    )


@pytest.mark.timeout(600)
def test_packed_falls_back_to_replicated_with_a_data_axis():
    # FSDP (data > 1) shards the dense leaves; the packed layout is not designed for that, so the replicated path
    # runs, bit for bit, and a warning says so.
    out = _run_on(
        4,
        """
        mesh = compact_grug_mesh(expert_axis_size=2, replica_axis_size=1)
        assert mesh.shape["data"] == 2
        grads, params = synthetic_tree(3, 0), synthetic_tree(3, 1)
        records = []
        handler = logging.Handler()
        handler.emit = records.append
        logging.getLogger(packed_ns.__name__).addHandler(handler)
        with jax.set_mesh(mesh):
            reference, _, _ = run_steps(scale_with_grug_muonh(learning_rate=0.02), grads, params, steps=2)
            transform = scale_with_grug_muonh(learning_rate=0.02, dense_orthogonalization="packed")
            packed, specs, hlo = run_steps(transform, grads, params, steps=2)
        for (ref_updates, ref_momentum), (updates, momentum) in zip(reference, packed, strict=True):
            assert_bitwise(momentum, ref_momentum, "momentum")
            assert_bitwise(updates, ref_updates, "update")
        assert not any(c[1] == "u16" for c in collectives(hlo))
        assert any("data axis > 1" in r.getMessage() for r in records), [r.getMessage() for r in records]
        print("ok")
        """,
    )
    assert "ok" in out


@pytest.mark.timeout(900)
@pytest.mark.parametrize("scope", ["intra_node", "all"])
def test_june_muonh_step_with_packed_dense_newton_schulz(scope):
    # Three steps of June's MuonH (GrugMoeMuonHConfig) on the AMD copy's tree with ZeRO-1: the 4-D expert banks
    # (hero path), every optimizer state and every update (normal draws) are bitwise those of the replicated dense
    # path, and the dense momentum is sharded over the spread devices. With ``dense_owner_tail`` the first step's
    # optimizer state is bitwise and the updates are bitwise but on the non-square dense stacks (``assert_ulps``).
    _run_on(
        4,
        f"""
        import optax

        from experiments.amd.june_67b_a2b import model as amd
        from experiments.amd.june_67b_a2b.parallel import zero1_sharded
        from experiments.amd.june_67b_a2b.test_train import CONFIG
        from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

        mesh = compact_grug_mesh(expert_axis_size=2, replica_axis_size=2)


        def run(dense, owner_tail=False):
            config = GrugMoeMuonHConfig(
                learning_rate=0.02, warmup=0.0, rmsnorm_to_adam=True, dense_orthogonalization=dense,
                dense_ns_scope={scope!r}, dense_owner_tail=owner_tail,
            )
            transform = config.build(num_train_steps=10)
            with jax.set_mesh(mesh):
                params = zero1_sharded(amd.Transformer.init(CONFIG, key=jax.random.PRNGKey(0)))
                mask = config.create_mask(params)
                state = jax.jit(transform.init)(params)
                step = jax.jit(transform.update)
                out = []
                for i in range(3):
                    grads = jax.tree.map(
                        lambda p: jax.random.normal(jax.random.key(i), p.shape, p.dtype, out_sharding=p.sharding), params
                    )
                    out_params = host(params)
                    updates, state = step(grads, state, params)
                    out.append((host(updates), host(state), out_params))
                    params = optax.apply_updates(params, updates)
                specs = [x.sharding.spec for x in jax.tree.leaves(state)]
            return out, mask, specs


        reference, mask, reference_specs = run("replicated")
        packed, _, packed_specs = run("packed")
        assert any(m == "muonh" for m in jax.tree.leaves(mask))
        for (ref_updates, ref_state, _), (updates, state, _) in zip(reference, packed, strict=True):
            assert_bitwise(state, ref_state, "optimizer state")
            assert_bitwise(updates, ref_updates, "update")
        axes = ("replica_dcn", "expert") if {scope!r} == "all" else ("expert",)
        changed = [(a, b) for a, b in zip(reference_specs, packed_specs) if a != b]
        assert changed and all(any(e in (axes, axes[0]) for e in b) for _, b in changed), changed

        # The owner-side tail: the first step's state is bitwise (same momentum); the hyperball norms reduce over the
        # owner's slots, so the non-square stacks' updates differ by a few ulps of their parameter (``assert_ulps``),
        # against the parameters each step was applied to. The later steps start from parameters that already
        # differ by those ulps, so the bound is twice the synthetic test's.
        owner, _, owner_specs = run("packed", owner_tail=True)
        assert owner_specs == packed_specs
        assert_bitwise(owner[0][1], reference[0][1], "optimizer state")
        for (ref_updates, _, _), (updates, _, params) in zip(reference, owner, strict=True):
            assert_ulps(updates, ref_updates, params, "owner-tail update", ulps=8, owner_tail=True)
        """,
    )


@pytest.mark.timeout(900)
def test_checkpoints_restore_across_dense_orthogonalizations(tmp_path):
    # The packed path changes only the dense momentum's sharding (ZeRO-dense): a checkpoint saved with either
    # setting restores with the other, into the restoring run's shardings, with the saved values, and trains on.
    _run_on(
        4,
        f"""
        from levanter.checkpoint import load_checkpoint, save_checkpoint

        from experiments.amd.june_67b_a2b import train
        from experiments.amd.june_67b_a2b.test_train import ACCUMULATION_CONFIG, MIXED_POLICY, PADDED_BATCH
        from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

        mesh = compact_grug_mesh(expert_axis_size=2, replica_axis_size=2)


        def build(dense):
            optimizer = GrugMoeMuonHConfig(
                learning_rate=0.02, warmup=0.0, rmsnorm_to_adam=True, dense_orthogonalization=dense,
                dense_ns_scope="all",
            ).build(10)
            initial = jax.jit(
                lambda k: train.initial_state(
                    ACCUMULATION_CONFIG, optimizer=optimizer, mp=MIXED_POLICY, key=k, ema_beta=None, zero1=True
                )
            )
            step = train._make_train_step(
                optimizer, MIXED_POLICY, z_loss_weight=1e-3, ema_beta=None, microbatches=2, zero1=True
            )
            return initial, step


        def shardings(state):
            return [x.sharding for x in jax.tree.leaves(train._checkpointed(state).opt_state)]


        with jax.set_mesh(mesh):
            runs = {{dense: build(dense) for dense in ("replicated", "packed")}}
            exemplars = {{dense: initial(jax.random.key(0)) for dense, (initial, _) in runs.items()}}
            assert shardings(exemplars["replicated"]) != shardings(exemplars["packed"])
            for saved_with, restored_with in (("replicated", "packed"), ("packed", "replicated")):
                _, step = runs[saved_with]
                state = runs[saved_with][0](jax.random.key(0))
                for _ in range(2):
                    state, _, _ = step(state, PADDED_BATCH)
                path = str({str(tmp_path)!r}) + "/" + saved_with
                save_checkpoint(train._checkpointed(state), step=2, checkpoint_path=path)
                saved = host(train._checkpointed(state))
                exemplar = exemplars[restored_with]
                restored = load_checkpoint(train._checkpointed(exemplar), path, mesh=mesh)
                assert jax.tree.structure(restored) == jax.tree.structure(train._checkpointed(exemplar))
                assert shardings(restored) == shardings(exemplar)
                assert_bitwise(host(restored), saved, "restored state")
                restored = train.rebuilt_compute_params(restored, MIXED_POLICY, train.compute_shardings(exemplar))
                # The next step's loss reads the restored parameters only; the step after reads the restored run's
                # update.
                losses = {{}}
                for name, (s, run_step) in (("saved", (state, step)), ("restored", (restored, runs[restored_with][1]))):
                    losses[name] = []
                    for _ in range(2):
                        s, metrics, _ = run_step(s, PADDED_BATCH)
                        losses[name].append(float(metrics["train/loss"]))
                assert losses["saved"][0] == losses["restored"][0], losses
                assert abs(losses["saved"][1] - losses["restored"][1]) <= 1e-3 * abs(losses["saved"][1]), losses
        """,
    )


# ---------------------------------------------------------------------------------------------------------------------
# Both at once: the W13 compute layout (MARIN_W13_PARAM) and the packed dense Newton-Schulz.


@pytest.mark.timeout(900)
@pytest.mark.parametrize("scope", ["intra_node", "all"])
def test_w13_with_packed_dense_newton_schulz_steps_like_neither(scope):
    # MARIN_W13_PARAM=1 with dense_orthogonalization="packed" (ZeRO-dense), ZeRO-1 and EMA, two train steps. W13
    # changes only the compute layout and packing only where the dense Newton-Schulz runs, so neither sees the other:
    # against W13 off with the same packed path, the losses, parameters, optimizer state, EMA and hyperparameters are
    # bitwise. Against W13 off with the replicated dense path, the losses, optimizer state and hyperparameters are
    # bitwise, and so are the parameters and EMA but on the tall 3-D dense stacks (attention w_v, the shared expert's
    # w_up), whose hyperball reduces in another order in the packed program (``assert_ulps``, packed_newton_schulz):
    # those move by at most a few ulps of the parameter.
    _run_on(
        4,
        f"""
        from experiments.amd.june_67b_a2b.test_train import _assert_trees_equal, _w13_run
        from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig


        def optimizer(dense):
            return GrugMoeMuonHConfig(
                learning_rate=0.02, warmup=0.0, rmsnorm_to_adam=True, dense_orthogonalization=dense,
                dense_ns_scope={scope!r},
            ).build(10)


        replicated = _w13_run(optimizer("replicated"), w13=False, zero1=True, ema_beta=0.9)
        split = _w13_run(optimizer("packed"), w13=False, zero1=True, ema_beta=0.9)
        both = _w13_run(optimizer("packed"), w13=True, zero1=True, ema_beta=0.9)
        assert both.compute[-1].stacked_blocks.stacked.mlp.expert_mlp.w_gate is None
        assert split.compute[-1].stacked_blocks.stacked.mlp.expert_mlp.w_gate is not None
        for reference in (split, replicated):
            assert both.losses == reference.losses, (both.losses, reference.losses)
            for got, want in zip(both.hyperparams, reference.hyperparams, strict=True):
                _assert_trees_equal(got, want)
        for got, want in zip(both.states, split.states, strict=True):
            _assert_trees_equal(got, want)
        reordered = []
        for (params, opt_state, ema), (ref_params, ref_opt_state, ref_ema) in zip(
            both.states, replicated.states, strict=True
        ):
            _assert_trees_equal(opt_state, ref_opt_state)
            assert_ulps(params, ref_params, ref_params, "parameters")
            assert_ulps(ema, ref_ema, ref_params, "EMA")
            reordered += [
                jax.tree_util.keystr(path)
                for (path, a), b in zip(jax.tree_util.tree_leaves_with_path(params), jax.tree.leaves(ref_params))
                if not np.array_equal(a, b)
            ]
        # The bound is live: the packed program does reorder some tall stack's hyperball here.
        assert reordered, "packed and replicated parameters are bitwise; tighten assert_ulps to assert_bitwise"
        """,
    )


@pytest.mark.timeout(900)
def test_checkpoints_restore_across_w13_and_dense_orthogonalization_at_once(tmp_path):
    # A checkpoint saved with (MARIN_W13_PARAM=0, replicated) restores into a (MARIN_W13_PARAM=1, packed) run and the
    # other way round: the checkpoint holds the split leaves either way, the restored state has the restoring run's
    # shardings and the saved values, its compute copy is rebuilt in the restoring run's layout, and it trains on
    # with the saved run's losses.
    _run_on(
        4,
        f"""
        from levanter.checkpoint import load_checkpoint, save_checkpoint

        from experiments.amd.june_67b_a2b import train
        from experiments.amd.june_67b_a2b.test_train import ACCUMULATION_CONFIG, MIXED_POLICY, PADDED_BATCH, _w13
        from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

        mesh = compact_grug_mesh(expert_axis_size=2, replica_axis_size=2)
        SETTINGS = {{"split_replicated": (False, "replicated"), "w13_packed": (True, "packed")}}


        def build(name):
            w13, dense = SETTINGS[name]
            optimizer = GrugMoeMuonHConfig(
                learning_rate=0.02, warmup=0.0, rmsnorm_to_adam=True, dense_orthogonalization=dense,
                dense_ns_scope="all",
            ).build(10)
            with _w13(w13):
                initial = jax.jit(
                    lambda k: train.initial_state(
                        ACCUMULATION_CONFIG, optimizer=optimizer, mp=MIXED_POLICY, key=k, ema_beta=0.9, zero1=True
                    )
                )
                exemplar = initial(jax.random.key(0))
                step = train._make_train_step(
                    optimizer, MIXED_POLICY, z_loss_weight=1e-3, ema_beta=0.9, microbatches=2, zero1=True
                )
                # Trace the step under its own MARIN_W13_PARAM setting.
                step = step.lower(exemplar, PADDED_BATCH).compile()
            return exemplar, step


        def shardings(state):
            return [x.sharding for x in jax.tree.leaves(train._checkpointed(state))]


        with jax.set_mesh(mesh):
            runs = {{name: build(name) for name in SETTINGS}}
            exemplars = {{name: exemplar for name, (exemplar, _) in runs.items()}}
            assert jax.tree.structure(train._checkpointed(exemplars["split_replicated"])) == jax.tree.structure(
                train._checkpointed(exemplars["w13_packed"])
            )
            assert shardings(exemplars["split_replicated"]) != shardings(exemplars["w13_packed"])
            assert exemplars["w13_packed"].compute_params.stacked_blocks.stacked.mlp.expert_mlp.w_gate is None
            for saved_with, restored_with in (("split_replicated", "w13_packed"), ("w13_packed", "split_replicated")):
                state, step = runs[saved_with]
                for _ in range(2):
                    state, _, _ = step(state, PADDED_BATCH)
                path = str({str(tmp_path)!r}) + "/" + saved_with
                save_checkpoint(train._checkpointed(state), step=2, checkpoint_path=path)
                saved = host(train._checkpointed(state))
                exemplar = exemplars[restored_with]
                restored = load_checkpoint(train._checkpointed(exemplar), path, mesh=mesh)
                assert jax.tree.structure(restored) == jax.tree.structure(train._checkpointed(exemplar))
                assert shardings(restored) == shardings(exemplar)
                assert_bitwise(host(restored), saved, "restored state")
                with _w13(SETTINGS[restored_with][0]):
                    restored = train.rebuilt_compute_params(restored, MIXED_POLICY, train.compute_shardings(exemplar))
                assert jax.tree.structure(restored.compute_params) == jax.tree.structure(exemplar.compute_params)
                losses = {{}}
                for name, (s, run_step) in (("saved", (state, step)), ("restored", (restored, runs[restored_with][1]))):
                    losses[name] = []
                    for _ in range(2):
                        s, metrics, _ = run_step(s, PADDED_BATCH)
                        losses[name].append(float(metrics["train/loss"]))
                assert losses["saved"] == losses["restored"], losses
        print("ok")
        """,
    )


# ---------------------------------------------------------------------------------------------------------------------
# The packed path's schedule: the dense Newton-Schulz (and the start of its gathers) before the expert one.

_ORDER_PRELUDE = textwrap.dedent(
    """
    from experiments.june_tpu_67b_a2b.moe import optimizer as june_optimizer


    def ns_positions(hlo):
        # ENTRY launch positions of the Newton-Schulz matmuls of a compiled MuonH update: (dense, expert). A matmul
        # launch is a dot, or a fusion / call whose computation holds one; it is dense if it reads (through the
        # ENTRY dataflow) a dense MuonH momentum buffer and expert if it reads an expert bank's (``expert_mlp``).
        # The source metadata cannot tell them apart: XLA:CPU's matmul fusions often carry none.
        comps, entry, current = {}, None, None
        for line in hlo.splitlines():
            header = re.match(r"^(ENTRY )?%([\\w.\\-]+) .*\\{$", line)
            if header:
                current = header.group(2)
                comps[current] = []
                entry = current if header.group(1) else entry
            elif current and (m := re.match(r"^\\s+(?:ROOT )?%([\\w.\\-]+) = (.*)$", line)):
                comps[current].append((m.group(1), m.group(2)))
        memo = {}

        def has_dot(name):
            if name not in memo:
                memo[name] = False
                memo[name] = any(
                    " dot(" in body
                    or any(has_dot(c) for c in re.findall(r"(?:calls|to_apply|body)=%([\\w.\\-]+)", body))
                    for _, body in comps.get(name, [])
                )
            return memo[name]

        reads = {}
        dense, expert, position = [], [], 0
        for name, body in comps[entry]:
            if " parameter(" in body:
                op = re.search(r'op_name="([^"]*)"', body)
                op = op.group(1) if op else ""
                kind = set()
                if "momentum_buffer" in op:
                    kind.add("expert" if "expert_mlp" in op else "dense")
                reads[name] = kind
                continue
            callees = r"(?:calls|to_apply|body|condition)=%[\\w.\\-]+"
            operands = re.sub(callees + r"|control-predecessors=\\{[^}]*\\}", "", body)
            reads[name] = set().union(*(reads.get(o, set()) for o in re.findall(r"%([\\w.\\-]+)", operands)))
            if any(t in body for t in (" get-tuple-element(", " tuple(", " bitcast(", " constant(")):
                continue
            matmul = " dot(" in body or any(has_dot(c) for c in re.findall(r"(?:calls|body)=%([\\w.\\-]+)", body))
            if matmul and reads[name] == {"dense"}:
                dense.append(position)
            elif matmul and reads[name] == {"expert"}:
                expert.append(position)
            position += 1
        return dense, expert


    def compiled_update(scope, owner_tail, first):
        june_optimizer.DENSE_NS_FIRST = first
        config = GrugMoeMuonHConfig(
            learning_rate=0.02, warmup=0.0, rmsnorm_to_adam=True, dense_orthogonalization="packed",
            dense_ns_scope=scope, dense_owner_tail=owner_tail,
        )
        transform = config.build(num_train_steps=10)
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=2, replica_axis_size=2)):
            params = zero1_sharded(amd.Transformer.init(CONFIG, key=jax.random.PRNGKey(0)))
            state = jax.jit(transform.init)(params)
            lowered = jax.jit(transform.update).lower(params, state, params)
            return lowered.as_text(), lowered.compile().as_text()
    """
)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("owner_tail", [False, True])
@pytest.mark.parametrize("scope", ["intra_node", "all"])
def test_packed_step_runs_the_dense_newton_schulz_before_the_expert_one(scope, owner_tail):
    # The dense and the expert (hero) Newton-Schulz are independent, and XLA scheduled the expert one first, leaving
    # the dense one and its parameter gather to the end with nothing to hide the gather behind. The packed path
    # (DENSE_NS_FIRST) ties the expert momentum to the dense results before their gathers, and both tails to the
    # gathered buffers and the expert Newton-Schulz results: two optimization_barriers. So in the compiled update every
    # dense Newton-Schulz matmul precedes every expert one. Without the barriers XLA:CPU interleaves them, which shows
    # the check can fail. The second barrier takes the expert results in bf16 and in Newton-Schulz's orientation: the
    # f32 results cost transposes of the f32 masters on GPU. (Where the GPU scheduler puts the gathers is checked on
    # the GPU compile, not here: XLA:CPU runs collectives synchronously.)
    out = _run_on(
        4,
        _ORDER_PRELUDE
        + textwrap.dedent(
            f"""
        from experiments.amd.june_67b_a2b import model as amd
        from experiments.amd.june_67b_a2b.parallel import zero1_sharded
        from experiments.amd.june_67b_a2b.test_train import CONFIG
        from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

        lowered, compiled = compiled_update({scope!r}, {owner_tail}, first=True)
        dense, expert = ns_positions(compiled)
        # 3 matmuls per iteration: 5 iterations of the dense groups (3 or 4 of them) and of the 3 expert banks.
        assert len(dense) >= 45 and len(expert) == 45, (len(dense), len(expert))
        assert max(dense) < min(expert), (dense, expert)
        unordered_lowered, compiled = compiled_update({scope!r}, {owner_tail}, first=False)
        dense, expert = ns_positions(compiled)
        assert len(expert) == 45 and min(expert) < max(dense), (dense, expert)
        barriers = [x.count("stablehlo.optimization_barrier") for x in (lowered, unordered_lowered)]
        assert barriers[0] == barriers[1] + 2, barriers

        def barrier_banks(text):
            # Per optimization_barrier: the 4-D (expert bank) tensors it carries, as (shape, element type).
            out = []
            for line in text.splitlines():
                if "stablehlo.optimization_barrier" in line:
                    types = [t.split("x") for t in re.findall(r"tensor<([^>]*)>", line.split(" : ", 1)[1])]
                    out.append(sorted((tuple(int(d) for d in t[:-1]), t[-1]) for t in types if len(t) == 5))
            return out

        new = barrier_banks(lowered)
        for banks in barrier_banks(unordered_lowered):
            new.remove(banks)
        # The expert momentum (f32) goes through the first; the expert Newton-Schulz results through the second in
        # bf16 and in the orientation Newton-Schulz computed them (wide), not as the f32 updates the tail reads.
        assert len(new) == 2, new
        momentum, results = sorted(new, key=lambda banks: [dtype != "f32" for _, dtype in banks])
        assert len(momentum) == 3 and {{dtype for _, dtype in momentum}} == {{"f32"}}, new
        assert len(results) == 3 and {{dtype for _, dtype in results}} == {{"bf16"}}, new
        assert all(shape[-2] <= shape[-1] for shape, _ in results), results
        print("ok")
        """
        ),
    )
    assert "ok" in out


_SCHEDULE_ONLY_PRELUDE = textwrap.dedent(
    """
    import optax

    from experiments.amd.june_67b_a2b import model as amd
    from experiments.amd.june_67b_a2b.parallel import zero1_sharded
    from experiments.amd.june_67b_a2b.test_train import CONFIG, _assert_trees_equal, _w13_run
    from experiments.grug.moe_hero_ep.optimizer import ExpertNormalization
    from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

    mesh = compact_grug_mesh(expert_axis_size=2, replica_axis_size=2)


    def config(scope, expert_normalization, owner_tail):
        return GrugMoeMuonHConfig(
            learning_rate=0.02, warmup=0.0, rmsnorm_to_adam=True, dense_orthogonalization="packed",
            dense_ns_scope=scope, dense_owner_tail=owner_tail,
            expert_normalization=ExpertNormalization(expert_normalization),
        )
    """
)


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("expert_normalization", ["all_experts", "per_expert"])
@pytest.mark.parametrize("scope", ["intra_node", "all"])
def test_dense_newton_schulz_first_changes_only_the_update(scope, expert_normalization):
    # DENSE_NS_FIRST passes values through two optimization_barriers and splits the packed shard_map at the gather;
    # it must not move a bit. Against the unordered program (the packed path without the barriers): June's MuonH
    # update for three steps with ZeRO-1 sharded parameters, with the default and the owner-side dense tail.
    _run_on(
        4,
        _ORDER_PRELUDE
        + _SCHEDULE_ONLY_PRELUDE
        + textwrap.dedent(
            f"""
        def update_steps(first, owner_tail):
            june_optimizer.DENSE_NS_FIRST = first
            transform = config({scope!r}, {expert_normalization!r}, owner_tail).build(num_train_steps=10)
            with jax.set_mesh(mesh):
                params = zero1_sharded(amd.Transformer.init(CONFIG, key=jax.random.PRNGKey(0)))
                state = jax.jit(transform.init)(params)
                step = jax.jit(transform.update)
                out = []
                for i in range(3):
                    grads = jax.tree.map(
                        lambda p: jax.random.normal(jax.random.key(i), p.shape, p.dtype, out_sharding=p.sharding), params
                    )
                    updates, state = step(grads, state, params)
                    out.append((host(updates), host(state)))
                    params = optax.apply_updates(params, updates)
            return out


        for owner_tail in (False, True):
            ordered, unordered = update_steps(True, owner_tail), update_steps(False, owner_tail)
            for (updates, state), (ref_updates, ref_state) in zip(ordered, unordered, strict=True):
                assert_bitwise(state, ref_state, "optimizer state")
                assert_bitwise(updates, ref_updates, "update")
        print("ok")
        """
        ),
    )


# (zero1, microbatches, expert_normalization, owner_tail, MARIN_W13_PARAM, in_kernel): every pair of the first five
# settings appears in some row.
_TRAIN_STEP_CASES = [
    (True, 2, "all_experts", False, False, False),
    (True, 4, "per_expert", True, True, False),
    (False, 2, "per_expert", False, True, False),
    (False, 4, "all_experts", True, False, False),
    (True, 2, "per_expert", True, False, False),
    (False, 4, "all_experts", False, True, True),
]


@pytest.mark.timeout(1500)
@pytest.mark.parametrize(
    ("zero1", "microbatches", "expert_normalization", "owner_tail", "w13", "in_kernel"), _TRAIN_STEP_CASES
)
@pytest.mark.parametrize("scope", ["intra_node", "all"])
def test_dense_newton_schulz_first_changes_only_the_train_step(
    scope, zero1, microbatches, expert_normalization, owner_tail, w13, in_kernel
):
    # The same against the unordered program for three train steps with EMA: losses, parameters, optimizer state, EMA,
    # hyperparameters and the compute copy, bit for bit, with ZeRO-1 on and off, 2 and 4 microbatches, both expert
    # normalizations, the owner-side dense tail and MARIN_W13_PARAM (with the in-kernel expert sums once).
    _run_on(
        4,
        _ORDER_PRELUDE
        + _SCHEDULE_ONLY_PRELUDE
        + textwrap.dedent(
            f"""
        runs = []
        for first in (True, False):
            june_optimizer.DENSE_NS_FIRST = first
            runs.append(
                _w13_run(
                    config({scope!r}, {expert_normalization!r}, {owner_tail}).build(10),
                    w13={w13}, zero1={zero1}, microbatches={microbatches}, ema_beta=0.9, in_kernel={in_kernel}, steps=3,
                )
            )
        ordered, unordered = runs
        assert ordered.losses == unordered.losses, (ordered.losses, unordered.losses)
        for got, want in zip(
            ordered.states + ordered.hyperparams + ordered.compute,
            unordered.states + unordered.hyperparams + unordered.compute,
            strict=True,
        ):
            _assert_trees_equal(got, want)
        print("ok")
        """
        ),
    )


def test_folded_expert_newton_schulz_tracks_the_quintic():
    # ``fold_linear`` evaluates each iteration's ``a * X + B @ X`` as ``(B + a * I) @ X``. Against the quintic in f64
    # (bf16-rounded coefficients, as both bf16 programs use), on a wide and a tall bank: the folded result is as close
    # as the default's (both round to bf16 at every product), not bitwise the default's, and the default is still the
    # original ``a * X + B @ X`` loop bit for bit.
    coefficients = [
        tuple(float(np.float32(ml_dtypes.bfloat16(v))) for v in abc) for abc in NEWTON_SCHULZ_COEFFICIENTS["quintic"]
    ]

    def quintic_f64(x):
        x = x.astype(np.float64)
        transpose = x.shape[0] > x.shape[1]
        x = x.T if transpose else x
        x = x / (np.linalg.norm(x) + 1e-8)
        for a, b, c in coefficients:
            gram = x @ x.T
            x = a * x + (b * gram + c * gram @ gram) @ x
        return x.T if transpose else x

    def original(x):
        # The loop before ``fold_linear`` (``_zeropower_via_newtonschulz_local`` at 289ad54f00).
        x = x.astype(jnp.bfloat16)
        x = x / (jnp.linalg.norm(x) + 1e-8)
        transpose = x.shape[0] > x.shape[1]
        x = x.T if transpose else x
        for a, b, c in NEWTON_SCHULZ_COEFFICIENTS["quintic"]:
            gram = jnp.einsum("ik,jk->ij", x, x)
            mixed = b * gram + c * jnp.einsum("ik,kj->ij", gram, gram)
            x = a * x + jnp.einsum("ik,kj->ij", mixed, x)
        return (x.T if transpose else x).astype(jnp.float32)

    def relative_distance(x, y):
        return float(np.linalg.norm(x - y) / np.linalg.norm(y))

    rng = np.random.default_rng(0)
    for shape in ((3, 96, 256), (3, 256, 96)):
        bank = rng.standard_normal(shape).astype(np.float32)

        def run(fn, bank=bank):
            return np.asarray(jax.jit(jax.vmap(fn))(jnp.asarray(bank)).astype(jnp.float32))

        default = run(lambda x: _zeropower_via_newtonschulz_local(x, 5, 1e-8, "quintic"))
        folded = run(lambda x: _zeropower_via_newtonschulz_local(x, 5, 1e-8, "quintic", fold_linear=True))
        np.testing.assert_array_equal(default, run(original))
        assert not np.array_equal(folded, default)
        for d, f, x in zip(default, folded, bank, strict=True):
            ideal = quintic_f64(x)
            d_error, f_error = relative_distance(d, ideal), relative_distance(f, ideal)
            # bf16 Newton-Schulz lands within about 1e-2 of the f64 polynomial; a missing or misplaced a * I moves
            # the result by O(1).
            assert f_error <= max(1.5 * d_error, 2e-2), (shape, d_error, f_error)
            assert relative_distance(f, d) <= 5e-2, (shape, relative_distance(f, d))


@pytest.mark.timeout(900)
@pytest.mark.parametrize("dense", ["replicated", "packed"])
def test_folded_expert_newton_schulz_changes_only_the_expert_updates(dense):
    # June's MuonH with ``expert_ns_fold_linear`` on the AMD copy's tree with ZeRO-1, three steps against the default:
    # the optimizer state (momentum) and every dense update are bit for bit the default's, and only the 4-D expert
    # banks' updates move, by about the bf16 rounding of Newton-Schulz (packed: through _dense_ns_first's hook).
    out = _run_on(
        4,
        f"""
        import optax

        from experiments.amd.june_67b_a2b import model as amd
        from experiments.amd.june_67b_a2b.parallel import zero1_sharded
        from experiments.amd.june_67b_a2b.test_train import CONFIG
        from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

        mesh = compact_grug_mesh(expert_axis_size=2, replica_axis_size=2)


        def run(fold):
            config = GrugMoeMuonHConfig(
                learning_rate=0.02, warmup=0.0, rmsnorm_to_adam=True, dense_orthogonalization={dense!r},
                expert_ns_fold_linear=fold,
            )
            transform = config.build(num_train_steps=10)
            with jax.set_mesh(mesh):
                params = zero1_sharded(amd.Transformer.init(CONFIG, key=jax.random.PRNGKey(0)))
                state = jax.jit(transform.init)(params)
                step = jax.jit(transform.update)
                out = []
                for i in range(3):
                    grads = jax.tree.map(
                        lambda p: jax.random.normal(jax.random.key(i), p.shape, p.dtype, out_sharding=p.sharding), params
                    )
                    updates, state = step(grads, state, params)
                    out.append((host(updates), host(state)))
                    params = optax.apply_updates(params, updates)
            return out


        default, folded = run(False), run(True)
        moved = []
        for (ref_updates, ref_state), (updates, state) in zip(default, folded, strict=True):
            assert_bitwise(state, ref_state, "optimizer state")
            pairs = zip(jax.tree_util.tree_leaves_with_path(updates), jax.tree.leaves(ref_updates), strict=True)
            for (path, x), y in pairs:
                if x.ndim != 4:
                    assert np.array_equal(x, y), ("dense update", jax.tree_util.keystr(path))
                    continue
                distance = relative_distance(x, y)
                assert distance <= 5e-2, ("expert update", jax.tree_util.keystr(path), distance)
                moved.append(distance)
        assert len(moved) == 9 and max(moved) > 0, moved
        print("ok", ["%.2e" % d for d in moved])
        """,
    )
    assert "ok" in out
    print(out)
