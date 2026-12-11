# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""``zephyr.shard_subprocess`` with one JSON line of resource use per shard task.

The smoke driver runs shard subprocesses through this module (``metrics.patch_subprocess_runner``). It executes the
task as ``zephyr.shard_subprocess`` does, then appends the child's wall time, CPU time and peak RSS, with the step,
stage and shard that ``SMOKE_*`` variables name, to ``SMOKE_TASK_LOG`` (one ``O_APPEND`` write, so concurrent
children do not interleave), and exits through ``os._exit`` as the original does.
"""

import json
import os
import resource
import sys
import time
import traceback
from contextlib import suppress

from zephyr.shard_subprocess import _execute_shard_subprocess


def _record(path: str, start: float, exit_code: int) -> None:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    line = json.dumps(
        {
            "event": "task",
            "step": os.environ.get("SMOKE_STEP", ""),
            "stage": os.environ.get("SMOKE_STAGE", ""),
            "shard": int(os.environ.get("SMOKE_SHARD", "-1")),
            "threads": int(os.environ.get("RAYON_NUM_THREADS", "0") or 0),
            "start": start,
            "wall": time.time() - start,
            "cpu": usage.ru_utime + usage.ru_stime,
            "maxrss_kb": usage.ru_maxrss,
            "rc": exit_code,
        }
    )
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (line + "\n").encode())
    finally:
        os.close(fd)


def main() -> None:
    start = time.time()
    exit_code = 0
    try:
        if len(sys.argv) != 4:
            raise SystemExit("usage: task_probe <task_file> <result_file> <external_sort_dir>")
        _execute_shard_subprocess(sys.argv[1], sys.argv[2], sys.argv[3])
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        if log := os.environ.get("SMOKE_TASK_LOG"):
            with suppress(Exception):
                _record(log, start, exit_code)
        with suppress(Exception):
            sys.stdout.flush()
        with suppress(Exception):
            sys.stderr.flush()
        os._exit(exit_code)


if __name__ == "__main__":
    main()
