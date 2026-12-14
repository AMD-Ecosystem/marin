# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pin each quality-scoring and embedding shard process to its own CPUs (C1, C4).

XLA's CPU client sizes its thread pool from the process's CPU affinity, and this jaxlib ignores the ``XLA_FLAGS``
thread limits, so an unpinned scorer spreads its small matmuls over ~17 cores and runs 7-12x below the per-core rate
(m12-05, 2026-12-14). The Luxical embedder's numba, OpenBLAS and rayon pools likewise take every CPU of the process:
in the driver it ran 3.2x below the per-core rate. :class:`PinnedSubprocessRunner` runs each shard in its own process
(``SubprocessRunner``) under ``taskset``, with CPUs taken from one node-wide :class:`CorePool`. The pool hands out CPUs
that share an L3 domain and spreads processes over the domains: packing 16 scorers into two L3 domains cost 3x per CPU
against one per domain.
"""

import functools
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from zephyr.runners import SubprocessRunner

SYS_CPU = Path("/sys/devices/system/cpu")
CPUS_PER_SHARD = 2  # score.WORKER_RESOURCES; 1.5x faster than 1 CPU for 11% more CPU-s (m12-05)
# Embed sources have few shards (3 for sc2-stackoverflow), so each takes a whole L3 domain's cores to keep the step's
# wall at the inline driver's; 8 CPUs embed at 90% of the 1-CPU rate (m12-05).
EMBED_CPUS_PER_SHARD = 8


def l3_domains(cpus: set[int]) -> list[list[int]]:
    """``cpus`` grouped by shared L3 cache; within a domain, first hyperthread of each core before its siblings."""
    domains: dict[str, list[int]] = {}
    for cpu in sorted(cpus):
        shared = SYS_CPU / f"cpu{cpu}/cache/index3/shared_cpu_list"
        key = shared.read_text().strip() if shared.exists() else "all"
        domains.setdefault(key, []).append(cpu)

    def sibling_rank(cpu: int) -> tuple[int, int]:
        siblings = SYS_CPU / f"cpu{cpu}/topology/thread_siblings_list"
        if not siblings.exists():
            return (0, cpu)
        first = int(siblings.read_text().replace("-", ",").split(",")[0])
        return (int(cpu != first), cpu)

    return [sorted(d, key=sibling_rank) for d in domains.values()]


class CorePool:
    """CPUs of this process's affinity, handed out ``n`` at a time from the L3 domain with the most free CPUs."""

    def __init__(self, domains: list[list[int]]):
        self._free = [list(d) for d in domains]
        self._rank = {cpu: i for d in domains for i, cpu in enumerate(d)}
        self._largest = max(map(len, domains))
        self._cond = threading.Condition()

    @contextmanager
    def acquire(self, n: int) -> Iterator[list[int]]:
        assert n <= self._largest, f"{n} CPUs do not fit one L3 domain"
        with self._cond:
            domain = self._cond.wait_for(lambda: max(self._free, key=len) if max(map(len, self._free)) >= n else None)
            cpus, domain[:] = domain[:n], domain[n:]
        try:
            yield cpus
        finally:
            with self._cond:
                domain.extend(cpus)
                domain.sort(key=self._rank.__getitem__)
                self._cond.notify_all()


_NODE_POOL_LOCK = threading.Lock()


def node_pool() -> CorePool:
    """The process-wide pool; zephyr workers are threads that reach it at the same moment, so creation is locked."""
    with _NODE_POOL_LOCK:
        return _node_pool()


@functools.cache
def _node_pool() -> CorePool:
    return CorePool(l3_domains(os.sched_getaffinity(0)))


class PinnedSubprocessRunner(SubprocessRunner):
    """``SubprocessRunner`` whose shard child runs under ``taskset`` on ``cpus`` CPUs of one L3 domain.

    The child's ``RAYON_NUM_THREADS`` is its CPU count.
    """

    def __init__(self, cpus: int = CPUS_PER_SHARD):
        super().__init__()
        self._cpus = cpus

    def _child_returncode(self, command, child_env, execution_id, stage_name):
        with node_pool().acquire(self._cpus) as cpus:
            pinned = ["taskset", "-c", ",".join(map(str, cpus)), *command]
            child_env = {**child_env, "RAYON_NUM_THREADS": str(len(cpus))}
            return super()._child_returncode(pinned, child_env, execution_id, stage_name)
