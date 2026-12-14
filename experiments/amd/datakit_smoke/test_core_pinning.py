# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from zephyr.runners import SubprocessRunner

from experiments.amd.datakit_smoke import core_pinning, metrics
from experiments.amd.datakit_smoke.core_pinning import CorePool, PinnedSubprocessRunner


def test_pool_spreads_shards_over_l3_domains_and_reuses_released_cpus():
    pool = CorePool([[0, 1, 2, 3], [4, 5, 6, 7]])
    with pool.acquire(2) as a, pool.acquire(2) as b:
        assert {a[0] // 4, b[0] // 4} == {0, 1}
        assert len({c // 4 for c in a}) == 1
    with pool.acquire(4) as whole:
        assert sorted(whole) in ([0, 1, 2, 3], [4, 5, 6, 7])


def test_acquire_waits_until_cpus_are_released():
    pool = CorePool([[0], [1]])
    got = []
    with pool.acquire(1), pool.acquire(1):
        waiter = threading.Thread(target=lambda: got.append(pool.acquire(1).__enter__()))
        waiter.start()
        waiter.join(0.2)
        assert waiter.is_alive()
    waiter.join(5)
    assert len(got) == 1


def test_concurrent_first_callers_share_one_node_pool():
    core_pinning._node_pool.cache_clear()
    barrier = threading.Barrier(16)

    def first_call():
        barrier.wait()
        return core_pinning.node_pool()

    with ThreadPoolExecutor(16) as ex:
        pools = list(ex.map(lambda _: first_call(), range(16)))
    assert len({id(p) for p in pools}) == 1


def test_pinned_child_gets_rayon_threads_for_its_cpus_not_the_task_request(monkeypatch):
    launched = []
    monkeypatch.setattr(SubprocessRunner, "execute", SubprocessRunner.execute)
    monkeypatch.setattr(
        SubprocessRunner, "_child_returncode", lambda self, command, env, *_: launched.append((command, env)) or 0
    )
    monkeypatch.setattr(core_pinning, "_node_pool", lambda: CorePool([list(range(8, 16))]))
    metrics.patch_subprocess_runner(SimpleNamespace(task_log="/dev/null", current_step="embed"))
    task = SimpleNamespace(cost=SimpleNamespace(cpu=2), shard_idx=0)
    for runner in (SubprocessRunner(), PinnedSubprocessRunner(cpus=8)):
        runner._smoke_task = task
        runner._child_returncode(["python", "-m", "zephyr.shard_subprocess"], {}, "exec", "stage")
    (plain_command, plain_env), (pinned_command, pinned_env) = launched
    assert plain_command[0] == "python" and plain_env["RAYON_NUM_THREADS"] == "2"
    assert pinned_command[:3] == ["taskset", "-c", "8,9,10,11,12,13,14,15"]
    assert pinned_env["RAYON_NUM_THREADS"] == "8"
