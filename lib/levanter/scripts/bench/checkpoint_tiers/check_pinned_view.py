# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Checks levanter.checkpoint_tiers' zero-copy view of pinned host arrays on a real GPU.

CPU tests cannot cover this: there the offload is a NumPy copy, not an asynchronous DMA into pinned
memory. Each view must match the source after the source is freed, for dtypes NumPy's DLPack
import rejects as well as empty and scalar arrays.
"""

import gc

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import SingleDeviceSharding

from levanter.checkpoint_tiers import HostMemorySnapshot

device = jax.devices()[0]
pinned = SingleDeviceSharding(device, memory_kind="pinned_host")
for dtype, shape in [
    (jnp.float32, (4096, 8192)),
    (jnp.bfloat16, (1024, 333)),
    (jnp.float8_e4m3fn, (17, 5)),
    (jnp.int8, (3, 7, 11)),
    (jnp.bool_, (9,)),
    (jnp.complex64, (6, 2)),
    (jnp.float32, ()),
    (jnp.bfloat16, (0, 4)),
]:
    values = (jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) % 7).astype(dtype)
    expected = np.asarray(values)
    snapshot = HostMemorySnapshot()
    snapshot.put(jax.device_put(jax.device_put(values, device), pinned))
    view = snapshot.take()
    del values
    gc.collect()
    jnp.zeros((256, 1024, 1024), jnp.float32).block_until_ready()
    same = view.dtype == expected.dtype and view.shape == expected.shape and np.array_equal(view, expected)
    print(f"{np.dtype(dtype).name:14s} {str(shape):14s} ok={same} writeable={view.flags.writeable}", flush=True)
    assert same
print("all ok")
