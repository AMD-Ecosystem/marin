# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""MuonH's dense Newton-Schulz spread over the devices instead of run on each (``dense_orthogonalization="packed"``).

Levanter's Grug Muon orthogonalizes a layer-stacked 3-D leaf on every device unless the device count divides its layer
count, which it never does at 26 layers, so every GPU runs the Newton-Schulz of every dense matrix. Here the dense 2-D
and 3-D MuonH leaves are packed by matrix shape into groups and each device orthogonalizes only the whole matrices it
owns; one 16-bit all-gather per set of mesh axes returns the results to every device.

Layout (``PackedLayout``). The spread axes (``spread_axes``) are the mesh axes of size > 1 the dense leaves are
replicated over: ``expert`` (and ``context`` when its groups stay in one node) for ``scope="intra_node"``, plus
``replica_dcn`` for ``scope="all"``. A group's matrices go in leaf order, then layer order. Groups whose matrices cost
at least a quarter of the largest group's Newton-Schulz FLOPs (the 2560x2560 ones on June) split: the first
``floor(n / S) * S`` matrices go ``floor(n / S)`` to each of the S spread devices, and the remainder goes over the
node-local axes only, padded to a multiple of their size (each node computes the remainder). The other groups (k/v,
GatedNorm) go over the node-local axes only. So no pad slot crosses a node and the cross-node gather carries only real
matrices. Under ``intra_node`` every axis is node-local and both parts share one gather. Groups key on the matrix
shape as stored: a tall matrix does not join its transpose's group (so June's GatedNorm down and up projections form
two groups), because orthogonalizing the transpose normalizes it in another reduction order and its update would then
leave the replicated path's bits (about 4e-3 relative on the k/v stacks on CPU).

Gathering the owner's inputs. With ``zero=True`` (ZeRO-dense) the momentum of each packed leaf is stored sharded over
the spread axes along the matrix's long dimension (logical shape unchanged, so checkpoints restore across the two
layouts), the momentum and Nesterov arithmetic run on that slab, and one bf16 (16-bit) all-to-all hands each owner its
matrices. With ``zero=False`` the momentum stays replicated and each owner picks its matrices out of the replicated
directions with a per-device slot table (clamped ``dynamic_index_in_dim`` per leaf, chosen with ``lax.select_n``, so
no runtime ``conditional`` and no host sync): no replicated concatenation of the group is built in either case.
Each leaf's result is sliced straight out of the gathered buffers (``_unpack``), so no group-wide copy of the gathered
result is built either.

Hyperball. By default only the bf16 Newton-Schulz output travels. Every device then runs the shape scale and June's
scale-invariant hyperball step (``optimizer._scale_invariant_hyperball_updates``) on the whole gathered leaves, as the
replicated path does, against the replicated f32 parameters. This tail stays replicated (f32 casts and the 2-pass
hyperball over every dense parameter on every device), so ZeRO-dense then saves only momentum memory and the momentum /
Nesterov arithmetic. With ``owner_tail`` each owner instead runs the shape scale and the hyperball on its own slots
against its picked parameters and the f32 parameter delta travels (32-bit gather, twice the 16-bit one's bytes), so
each device updates only the matrices it owns. The owner's norms reduce over its slot stack, not the leaf, so its
deltas are the replicated path's only to a few ulps of the parameter (see Numerics); the default keeps parity.

Numerics: every step repeats the replicated path's arithmetic on the same values: the momentum and Nesterov
expressions elementwise, the same Newton-Schulz body per matrix, the same hyperball expressions on the same leaves. On
CPU the momentum is bitwise the replicated path's. Newton-Schulz is bitwise per matrix when its input's Frobenius
normalization is exact (small-integer tests); otherwise XLA picks the normalization's reduction order per program
(batch count, the producer's fusion), and one flipped bf16 bit grows through the iterations: the replicated
reference's own result then depends on how its program fuses, by up to a few percent on thin (8 x 128) matrices,
about 1e-5 on the others. The hyperball's norms likewise reduce in an order XLA picks from the layout and fusion of
their producer (the replicated path reads a tall matrix's update through Newton-Schulz's final transpose), which can
move a tall 3-D leaf's update by an ulp or two of its parameter; on the June test tree every update is bitwise.
``owner_tail`` reduces those norms over the owner's slot stack instead: on CPU the square stacks and the 2-D leaves
stay bitwise and the other stacks' updates are within a few ulps of their parameter.
"""

import dataclasses
import logging
import math
from collections.abc import Callable, Sequence
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.mesh import get_concrete_mesh
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
from levanter.optim.util import NEWTON_SCHULZ_COEFFICIENTS, CoefficientType

logger = logging.getLogger(__name__)

PackedScope = Literal["intra_node", "all"]
DenseOrthogonalization = Literal["replicated", "packed"]

EXPERT_AXIS = "expert"
CONTEXT_AXIS = "context"
REPLICA_AXIS = "replica_dcn"
# A group spreads over the cross-node axes when its matrices cost at least this share of the costliest group's.
CROSS_NODE_FLOP_SHARE = 0.25


# ---------------------------------------------------------------------------------------------------------------------
# Spread axes and the placement guard


def _groups_share_host(devices: np.ndarray, axis_names: Sequence[str], axes: Sequence[str], host_of) -> bool:
    """Whether every group of devices along ``axes`` (the other axes fixed) sits on one host."""
    if not axes:
        return True
    order = [axis_names.index(a) for a in axis_names if a not in axes] + [axis_names.index(a) for a in axes]
    rows = np.transpose(devices, order).reshape(-1, math.prod(devices.shape[axis_names.index(a)] for a in axes))
    return all(len({host_of(d) for d in row}) == 1 for row in rows)


def spread_axes(
    mesh_shape: dict[str, int],
    scope: PackedScope,
    devices: np.ndarray | None = None,
    host_of: Callable[[Any], Any] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(axes, local_axes)``: the mesh axes the packed Newton-Schulz spreads over and the node-local ones among them.

    ``local_axes`` is ``expert`` plus ``context`` (each if > 1), dropping ``context`` when its groups span hosts;
    ``axes`` is ``(replica_dcn, *local_axes)`` for ``scope="all"`` (``replica_dcn`` if > 1) and ``local_axes`` for
    ``"intra_node"``. The cross-node axes come first, so a device's index in ``local_axes`` is its index in ``axes``
    modulo their size. ``devices`` is the mesh's device array (axes in ``mesh_shape``'s order) and ``host_of`` maps a
    device to its host (default ``process_index``); without ``devices`` every device is taken to be on one host, which
    the caller checks. For ``"intra_node"``, raises if ``expert``'s groups span hosts."""
    if scope not in ("intra_node", "all"):
        raise ValueError(f"Unknown dense_ns_scope={scope!r}; expected 'intra_node' or 'all'")
    names = list(mesh_shape)
    host_of = host_of or (lambda d: d.process_index)

    def local(axes) -> bool:
        return devices is None or _groups_share_host(devices, names, axes, host_of)

    local_axes = tuple(a for a in (EXPERT_AXIS, CONTEXT_AXIS) if mesh_shape.get(a, 1) > 1)
    if CONTEXT_AXIS in local_axes and not local(local_axes):
        logger.warning("packed Newton-Schulz: the context axis spans nodes, so it is left out of the spread axes")
        local_axes = tuple(a for a in local_axes if a != CONTEXT_AXIS)
    if not local(local_axes):
        if scope == "intra_node":
            raise ValueError(
                f"dense_ns_scope='intra_node' spreads over {local_axes}, whose device groups span hosts in this mesh"
            )
        local_axes = ()
    cross = (REPLICA_AXIS,) if scope == "all" and mesh_shape.get(REPLICA_AXIS, 1) > 1 else ()
    return (*cross, *local_axes), local_axes


def _concrete_mesh_devices(abstract_mesh) -> np.ndarray | None:
    """The device array of the mesh set by ``jax.set_mesh``, or None. ``jax.sharding.get_mesh`` refuses to run inside
    ``jit``, where the optimizer runs, so this reads the same context through JAX's internal accessor."""
    mesh = get_concrete_mesh()
    if mesh.empty or tuple(mesh.axis_names) != tuple(abstract_mesh.axis_names):
        return None
    return np.asarray(mesh.devices)


# ---------------------------------------------------------------------------------------------------------------------
# Layout


@dataclasses.dataclass(frozen=True)
class GroupLayout:
    """One shape group: ``leaves`` (indices into the packed leaf list) with ``counts`` matrices each, of ``shape``."""

    shape: tuple[int, int]
    leaves: tuple[int, ...]
    counts: tuple[int, ...]
    k_main: int
    """Slots per device spread over all the spread axes (the first ``k_main * S`` matrices)."""
    k_rest: int
    """Slots per device spread over the node-local axes (the remaining matrices, padded)."""

    @property
    def n(self) -> int:
        return sum(self.counts)

    @property
    def slots(self) -> int:
        return self.k_main + self.k_rest

    def flops(self) -> int:
        m, n = sorted(self.shape)
        return 4 * m * m * n + 2 * m**3


@dataclasses.dataclass(frozen=True)
class PackedLayout:
    axes: tuple[str, ...]
    local_axes: tuple[str, ...]
    size: int
    local_size: int
    groups: tuple[GroupLayout, ...]

    def slot_table(self, group: GroupLayout) -> np.ndarray:
        """[size, slots] global matrix index in ``group`` of each device's slots, -1 for a pad slot."""
        table = np.full((self.size, group.slots), -1, np.int64)
        n_main = group.k_main * self.size
        for d in range(self.size):
            for j in range(group.k_main):
                table[d, j] = d * group.k_main + j
            for j in range(group.k_rest):
                g = n_main + (d % self.local_size) * group.k_rest + j
                table[d, group.k_main + j] = g if g < group.n else -1
        return table

    def leaf_tables(self, group: GroupLayout) -> tuple[np.ndarray, np.ndarray]:
        """[size, slots] (leaf position in ``group`` + 1, or 0 for a pad slot) and [size, slots] layer index."""
        starts = np.cumsum((0, *group.counts))
        table = self.slot_table(group)
        branch = np.where(table < 0, 0, np.searchsorted(starts, table, side="right"))
        layer = np.where(table < 0, 0, table - starts[np.maximum(branch - 1, 0)])
        return branch.astype(np.int32), layer.astype(np.int32)


def plan_layout(shapes: Sequence[tuple[int, ...]], axes, local_axes, mesh_shape: dict[str, int]) -> PackedLayout:
    """Group the packed leaves (2-D or 3-D ``shapes``, in leaf order) by matrix shape and place each group."""
    size = math.prod(mesh_shape[a] for a in axes)
    local_size = math.prod(mesh_shape[a] for a in local_axes)
    by_shape: dict[tuple[int, int], list[int]] = {}
    for i, s in enumerate(shapes):
        by_shape.setdefault((int(s[-2]), int(s[-1])), []).append(i)
    drafts = [
        GroupLayout(shape, tuple(ix), tuple(1 if len(shapes[i]) == 2 else int(shapes[i][0]) for i in ix), 0, 0)
        for shape, ix in by_shape.items()
    ]
    top = max((g.flops() for g in drafts), default=0)
    groups = []
    for g in drafts:
        spread = size == local_size or g.flops() >= CROSS_NODE_FLOP_SHARE * top
        k_main = g.n // size if spread else 0
        rest = g.n - k_main * size
        groups.append(dataclasses.replace(g, k_main=k_main, k_rest=-(-rest // local_size)))
    return PackedLayout(tuple(axes), tuple(local_axes), size, local_size, tuple(groups))


def _long_dim(shape: tuple[int, ...]) -> int:
    """The dimension a ZeRO-dense momentum slab splits: the matrix's longer one (the last if square)."""
    return len(shape) - 2 if shape[-2] > shape[-1] else len(shape) - 1


def _slab_spec(ndim: int, dim: int, axes: tuple[str, ...]) -> P:
    parts: list[Any] = [None] * ndim
    parts[dim] = axes[0] if len(axes) == 1 else axes
    return P(*parts)


# ---------------------------------------------------------------------------------------------------------------------
# Eligibility


@dataclasses.dataclass(frozen=True)
class PackedPlan:
    layout: PackedLayout
    zero: bool
    packed: tuple[bool, ...]
    """Per flat leaf (``None``-padded flattening): whether it is packed."""

    def slab_spec(self, shape) -> P:
        return _slab_spec(len(shape), _long_dim(shape), self.layout.axes)


def _is_packable(x) -> bool:
    return x is not None and hasattr(x, "ndim") and x.ndim in (2, 3)


def _sharded_axes(x, mesh_shape: dict[str, int]) -> set[str]:
    spec = jax.typeof(x).sharding.spec
    names = set()
    for entry in spec:
        for a in entry if isinstance(entry, tuple) else (entry,):
            if a is not None and mesh_shape.get(a, 1) > 1:
                names.add(a)
    return names


def make_plan(
    leaves: Sequence[Any], scope: PackedScope, zero: bool, host_of: Callable[[Any], Any] | None = None
) -> PackedPlan | None:
    """The packed layout of the 2-D / 3-D ``leaves`` (others pass through), or None to keep the replicated path: no
    mesh, nothing to spread over, a ``data`` axis > 1 (FSDP; not designed yet) or a packed leaf sharded over an axis
    of size > 1. ZeRO-dense is dropped (with a warning) when a leaf's long dimension does not divide over the spread
    devices."""
    abstract = jax.sharding.get_abstract_mesh()
    packed = tuple(_is_packable(x) for x in leaves)
    targets = [x for x, p in zip(leaves, packed, strict=True) if p]
    if abstract.empty or not targets:
        return None
    mesh_shape = dict(abstract.shape)
    if mesh_shape.get("data", 1) > 1:
        logger.warning("packed Newton-Schulz: data axis > 1 (FSDP) is not supported; using the replicated path")
        return None
    sharded = set().union(*(_sharded_axes(x, mesh_shape) for x in targets))
    if sharded:
        logger.warning(f"packed Newton-Schulz: dense leaves sharded over {sorted(sharded)}; using the replicated path")
        return None
    devices = _concrete_mesh_devices(abstract)
    if devices is None and scope == "intra_node" and jax.process_count() > 1:
        raise ValueError("dense_ns_scope='intra_node' needs the concrete mesh (jax.set_mesh) to check placement")
    axes, local_axes = spread_axes(mesh_shape, scope, devices, host_of)
    layout = plan_layout([x.shape for x in targets], axes, local_axes, mesh_shape)
    if layout.size == 1:
        return None
    if zero and any(x.shape[_long_dim(x.shape)] % layout.size for x in targets):
        logger.warning("packed Newton-Schulz: a long dimension does not divide over the spread devices; no ZeRO-dense")
        zero = False
    return PackedPlan(layout, zero, packed)


# ---------------------------------------------------------------------------------------------------------------------
# The owner's computation


def _newton_schulz(x: jax.Array, steps: int, eps: float, coefficient_type: CoefficientType) -> jax.Array:
    """``levanter.optim.grugmuon._zeropower_via_newtonschulz_replicated`` on one local matrix (no resharding), in
    bf16. The same operations in the same order, so each matrix's result is the replicated path's."""
    x = x.astype(jnp.bfloat16)
    coeffs = NEWTON_SCHULZ_COEFFICIENTS[coefficient_type]
    x = x / (jnp.linalg.norm(x) + eps)
    transpose = x.shape[0] > x.shape[1]
    if transpose:
        x = x.T
    for i in range(steps):
        a, b, c = coeffs[i % len(coeffs)]
        A = jnp.einsum("ik,jk->ij", x, x)
        B = b * A + c * jnp.einsum("ik,kj->ij", A, A)
        x = a * x + jnp.einsum("ik,kj->ij", B, x)
    if transpose:
        x = x.T
    return x


def shape_scale(shape: tuple[int, int]):
    """``grugmuon``'s non-Kimi shape scale, ``sqrt(max(1, fan_out / fan_in))``, as the same jnp expression."""
    fan_in, fan_out = shape
    return jnp.sqrt(jnp.maximum(1, fan_out / fan_in))


def _pick_slots(arrays: Sequence[jax.Array], branch: jax.Array, layer: jax.Array, shape) -> jax.Array:
    """[K, m, n]: for each slot ``j``, matrix ``layer[j]`` of ``arrays[branch[j] - 1]`` (zeros for ``branch[j] == 0``).
    Reads each slot straight from the (replicated) leaves, so no concatenation of the group is built. The choice of
    leaf is an elementwise ``select_n`` over every leaf's (clamped) matrix, not a ``switch``: the branch index depends
    on the device, so a ``switch`` would compile to a runtime ``conditional``, which on GPU syncs the host."""
    dtype = arrays[0].dtype

    def candidates(j):
        out = [jnp.zeros(shape, dtype)]
        for a in arrays:
            out.append(a if a.ndim == 2 else jax.lax.dynamic_index_in_dim(a, layer[j], 0, keepdims=False))
        return out

    return jnp.stack([jax.lax.select_n(branch[j], *candidates(j)) for j in range(branch.shape[0])])


def _u16(x: jax.Array) -> jax.Array:
    return jax.lax.bitcast_convert_type(x, jnp.uint16)


def _bits(x: jax.Array) -> jax.Array:
    """``x`` bitcast to the unsigned integer of its width (the gathers move raw bits)."""
    return jax.lax.bitcast_convert_type(x, jnp.uint16 if x.dtype.itemsize == 2 else jnp.uint32)


def _hyperball_delta(param: jax.Array, update: jax.Array, learning_rate) -> jax.Array:
    """June's hyperball parameter delta (``optimizer._scale_invariant_hyperball_updates``) per matrix of a [K, m, n]
    stack, as that function writes it for a 3-D leaf. A zero pad slot (zero parameter and update) gives zero."""
    axes = (1, 2)
    param_norm = jnp.sqrt(jnp.sum(jnp.square(param), axis=axes, keepdims=True))
    update_norm = jnp.sqrt(jnp.sum(jnp.square(update), axis=axes, keepdims=True))
    new_param = param - learning_rate * update * param_norm / jnp.maximum(update_norm, 1e-10)
    new_param_norm = jnp.sqrt(jnp.sum(jnp.square(new_param), axis=axes, keepdims=True))
    return new_param / jnp.maximum(new_param_norm, 1e-10) * param_norm - param


def _all_gather(x: jax.Array, axes: tuple[str, ...]) -> jax.Array:
    """[len] -> [prod(axes), len], devices in ``axes``' major-to-minor order."""
    if not axes:
        return x[None]
    return jax.lax.all_gather(x, axes if len(axes) > 1 else axes[0], tiled=False)


def packed_directions(
    plan: PackedPlan,
    directions: Sequence[jax.Array],
    *,
    steps: int,
    eps: float,
    coefficient_type: CoefficientType,
    owner_tail: tuple[Sequence[jax.Array], Any] | None = None,
    before_gather: Callable[[list[jax.Array]], list[jax.Array]] | None = None,
    after_gather: Callable[[list[jax.Array]], list[jax.Array]] | None = None,
) -> list[jax.Array]:
    """Per packed leaf: its bf16 Newton-Schulz output, replicated.

    ``directions`` are the Nesterov directions of the packed leaves, slab-sharded (``plan.slab_spec``) when
    ``plan.zero`` and replicated otherwise. With ``owner_tail=(params, learning_rate)`` (the packed leaves' replicated
    parameters) each owner applies the shape scale and June's hyperball to its slots and the result per leaf is the
    replicated f32 parameter delta instead.

    ``before_gather`` sees the owners' results before the gathers (their bits, sharded over the gather axes) and
    returns what the gathers read; the caller uses it to order other work after the Newton-Schulz (an
    ``optimization_barrier``), so the gathers can overlap that work. ``after_gather`` sees the gathered buffers
    and returns what the rest reads (the caller uses it to order the rest after that work). Both must return their
    input's values."""
    layout = plan.layout
    axes, local_axes = layout.axes, layout.local_axes
    group_tables = [layout.leaf_tables(g) for g in layout.groups]
    params, learning_rate = owner_tail if owner_tail is not None else ((), 0.0)

    def owners(directions, params, learning_rate):
        d = jax.lax.axis_index(axes if len(axes) > 1 else axes[0])
        main_parts, rest_parts = [], []
        # Under intra_node both parts share one buffer, in the order ``_unpack`` reads them.
        main_target = rest_parts if axes == local_axes else main_parts
        for g, (branch_t, layer_t) in zip(layout.groups, group_tables, strict=True):
            branch, layer = jnp.asarray(branch_t)[d], jnp.asarray(layer_t)[d]
            g_dirs = [directions[i] for i in g.leaves]
            if plan.zero:
                x = _received_slots(layout, g, g_dirs)
            else:
                x = _pick_slots(g_dirs, branch, layer, g.shape)
            u = jax.vmap(lambda m: _newton_schulz(m, steps, eps, coefficient_type))(x)
            if owner_tail is not None:
                # grugmuon.py's cast back to the direction's dtype and shape scale, then the hyperball, on the owner.
                # The barrier keeps the bf16 rounding of the Newton-Schulz output, which XLA would otherwise drop by
                # fusing the last iteration into the f32 consumer (a bf16 -> f32 convert pair it simplifies away).
                u = jax.lax.optimization_barrier(u)
                p = _pick_slots([params[i] for i in g.leaves], branch, layer, g.shape)
                u = _hyperball_delta(p, u.astype(g_dirs[0].dtype) * shape_scale(g.shape), learning_rate)
            u = _bits(u)
            if g.k_main:
                main_target.append(u[: g.k_main].reshape(-1))
            if g.k_rest:
                rest_parts.append(u[g.k_main :].reshape(-1))
        # Each part's bits on this device: the gathers below read them as rows of one array sharded over their axes.
        parts = []
        if main_parts:
            parts.append(jnp.concatenate(main_parts))
        if rest_parts:
            parts.append(jnp.concatenate(rest_parts))
        return parts

    def gathers(parts):
        return [_all_gather(x, gather_axes) for x, gather_axes in zip(parts, part_axes, strict=True)]

    # The gather axes of the main and the rest part, for the parts present (the rest only under ``intra_node``).
    has_main = any(g.k_main for g in layout.groups) and axes != local_axes
    has_rest = any(g.k_rest for g in layout.groups) or (axes == local_axes and any(g.k_main for g in layout.groups))
    part_axes = [ax for ax, present in ((axes, has_main), (local_axes, has_rest)) if present]
    # A part held by a device group spread over ``gather_axes`` (the rest part, under ``all``, is the same on every
    # node, which the varying-axes check cannot see).
    part_specs = [P(ax if len(ax) > 1 else ax[0]) if ax else P() for ax in part_axes]
    mesh_axes = set(jax.sharding.get_abstract_mesh().axis_names)

    in_dir_specs = [plan.slab_spec(x.shape) if plan.zero else P() for x in directions]
    # The dense leaves name only size-1 axes (``make_plan``), so these reshards move no data.
    directions = [reshard(x, spec) for x, spec in zip(directions, in_dir_specs, strict=True)]
    params = [reshard(x, P()) for x in params]
    parts = jax.shard_map(
        owners,
        in_specs=(in_dir_specs, [P()] * len(params), P()),
        out_specs=part_specs,
        axis_names=mesh_axes,
        check_vma=False,
    )(list(directions), params, jnp.asarray(learning_rate, jnp.float32))
    if before_gather is not None:
        parts = list(before_gather(list(parts)))
    gathered = jax.shard_map(
        gathers,
        in_specs=(part_specs,),
        out_specs=[P()] * len(part_specs),
        axis_names=mesh_axes,
        # The node-local gathers' results are the same on every node, which the varying-axes check cannot see.
        check_vma=False,
    )(list(parts))
    if after_gather is not None:
        gathered = list(after_gather(list(gathered)))
    gathered = iter(gathered)
    main = next(gathered) if has_main else None
    rest = next(gathered) if has_rest else None
    dtype = directions[0].dtype if owner_tail is not None else jnp.bfloat16
    return _unpack(layout, main, rest, [x.shape for x in directions], dtype)


def _received_slots(layout: PackedLayout, g: GroupLayout, slabs: Sequence[jax.Array]) -> jax.Array:
    """ZeRO-dense: [K, m, n] bf16, this device's slots assembled from every device's slab via one all-to-all."""
    size, local_size = layout.size, layout.local_size
    m, n = g.shape
    slab = [x.astype(jnp.bfloat16) for x in slabs]
    slab = jnp.concatenate([x[None] if x.ndim == 2 else x for x in slab])  # [n_g, ...slab]: 1/size of the group
    slab_shape = slab.shape[1:]
    n_main = g.k_main * size
    send = []
    if g.k_main:
        send.append(slab[:n_main].reshape(size, g.k_main, *slab_shape))
    if g.k_rest:
        rest = slab[n_main:]
        rest = jnp.pad(rest, ((0, local_size * g.k_rest - rest.shape[0]), (0, 0), (0, 0)))
        rest = rest.reshape(local_size, g.k_rest, *slab_shape)
        send.append(jnp.take(rest, np.arange(size) % local_size, axis=0))
    send = send[0] if len(send) == 1 else jnp.concatenate(send, axis=1)  # [size, K, ...slab]
    axes = layout.axes if len(layout.axes) > 1 else layout.axes[0]
    # [size (source device), K, ...slab]
    recv = jax.lax.bitcast_convert_type(jax.lax.all_to_all(_u16(send), axes, 0, 0, tiled=True), jnp.bfloat16)
    if slab_shape[0] == m:  # each source holds a block of columns
        return jnp.transpose(recv, (1, 2, 0, 3)).reshape(g.slots, m, n)
    return jnp.transpose(recv, (1, 0, 2, 3)).reshape(g.slots, m, n)


def _unpack(layout: PackedLayout, main, rest, shapes, dtype) -> list[jax.Array]:
    """Split the gathered buffers back into each packed leaf's ``dtype`` result (direction or delta).

    Each leaf is sliced straight out of the gathered buffers. A group-wide concatenation would be read by every leaf
    of the group, so XLA would write it out as one more copy of the whole gathered update; only a leaf whose matrices
    straddle the group's main and rest parts concatenates, its own two pieces."""
    main_name = "rest" if layout.axes == layout.local_axes else "main"
    buffers = {"main": main, "rest": rest}
    offsets = {"main": 0, "rest": 0}

    def take(name, k, shape):
        # [devices, len] -> the group's matrices in this part: the next k slots of ``shape`` from every device, in
        # device order (matrix i is device i // k's slot i % k, as in ``slot_table``).
        off, size = offsets[name], k * math.prod(shape)
        offsets[name] = off + size
        rows = buffers[name][:, off : off + size]
        return rows.reshape(rows.shape[0] * k, *shape)

    out: list[Any] = [None] * len(shapes)
    for g in layout.groups:
        # (index of the part's first matrix in the group, the part's matrices)
        parts = []
        if g.k_main:
            parts.append((0, take(main_name, g.k_main, g.shape)))
        if g.k_rest:
            parts.append((g.k_main * layout.size, take("rest", g.k_rest, g.shape)))
        start = 0
        for leaf, count in zip(g.leaves, g.counts, strict=True):
            stop = start + count
            pieces = []
            for first, part in parts:
                lo, hi = max(start, first), min(stop, first + part.shape[0])
                if lo < hi:
                    pieces.append(part[lo - first : hi - first])
            start = stop
            pieces = [jax.lax.bitcast_convert_type(x, dtype) for x in pieces]
            u = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces)
            out[leaf] = u[0] if len(shapes[leaf]) == 2 else u
    return out


__all__ = [
    "DenseOrthogonalization",
    "GroupLayout",
    "PackedLayout",
    "PackedPlan",
    "PackedScope",
    "make_plan",
    "packed_directions",
    "plan_layout",
    "shape_scale",
    "spread_axes",
]
