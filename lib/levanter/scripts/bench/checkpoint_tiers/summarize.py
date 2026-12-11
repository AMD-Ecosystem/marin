# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Prints Markdown tables of bench_train_real.py or bench_train_overlap.py results, one row per segment or mode.

A file of ``bench_train_real.py --resume-run`` records prints one row per launch instead. A mode's overhead is its
wall time minus that of the ``none`` segment that trains the same number of steps without saving: the one from the
same launch, or else one from another launch with the same code, node count, model size, and save interval.
``masked`` is 1 - overhead / sum(stall + drain): the share of the checkpoint's save time that training hid.

``--vs-direct`` prints one row per mode instead: the mean overhead over its segments, and how much smaller that is
than the mean overhead of the ``direct`` segments with the same code, node count, model size, and staging budget.
"""

import argparse
import json
from collections import defaultdict

import numpy as np


def seconds(values: list[float]) -> str:
    return "/".join(f"{v:.1f}" for v in values if v is not None) if values else "-"


def optional(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def masked(overhead: float, stalls: list[float], drains: list[float | None]) -> float | None:
    saved = sum(stalls) + sum(d for d in drains if d is not None)
    return None if saved == 0 else 1 - overhead / saved


def shape_key(r: dict) -> tuple:
    return (r["git"], r["processes"], r["layers"], r["interval"], r["batch"])


def baselines_by_shape(records: list[dict]) -> dict[tuple, dict]:
    return {shape_key(r): r for r in records if r["mode"] == "none"}


def baseline_of(record: dict, records: list[dict], by_shape: dict[tuple, dict]) -> dict:
    for r in records:
        if r["mode"] == "none" and r["run_id"] == record["run_id"] and r["git"] == record["git"]:
            return r
    return by_shape[shape_key(record)]


def real_table(records: list[dict]) -> None:
    print(
        "| nodes | GiB/node | code | mode | budget GiB | interval s | stall s | drain s | step idle s | "
        "step draining s | overhead s | masked | host RSS rise GiB | verified |"
    )
    print("|" + "---|" * 14)
    by_shape = baselines_by_shape(records)
    for r in records:
        base = baseline_of(r, records, by_shape)
        overhead = r["wall"] - base["wall"]
        interval = r["interval"] * base["step_idle_median"]
        print(
            f"| {r['processes']} | {r['share_gib']:.0f} | {r['git']} | {r['mode']} | {r['budget_gib']:.0f} | "
            f"{interval:.0f} | {seconds(r['stalls'])} | {seconds(r['drains'])} | "
            f"{optional(r['step_idle_median'], '.3f')} | {optional(r['step_drain_median'], '.3f')} | "
            f"{overhead:.1f} | "
            f"{optional(masked(overhead, r['stalls'], r['drains']) if r['mode'] != 'none' else None, '.0%')} | "
            f"{r['peak_rss_delta_gib']:.0f} | {optional(r['verified'], '')} |"
        )


def vs_direct_table(records: list[dict]) -> None:
    by_shape = baselines_by_shape(records)
    overheads: dict[tuple, list[float]] = defaultdict(list)
    for r in records:
        if r["mode"] == "none":
            continue
        base = baseline_of(r, records, by_shape)
        group = (r["processes"], r["share_gib"], r["git"], r["budget_gib"], r["mode"])
        overheads[group].append(r["wall"] - base["wall"])

    print("| nodes | GiB/node | code | budget GiB | mode | overhead s per segment | mean overhead s | vs direct |")
    print("|" + "---|" * 8)
    for (nodes, share, git, budget, mode), values in overheads.items():
        direct = overheads.get((nodes, share, git, budget, "direct"))
        reduction = None if direct is None or mode == "direct" else 1 - np.mean(values) / np.mean(direct)
        print(
            f"| {nodes} | {share:.0f} | {git} | {budget:.0f} | {mode} | {seconds(values)} | {np.mean(values):.1f} | "
            f"{optional(reduction, '.0%')} |"
        )


def resume_table(records: list[dict]) -> None:
    print(
        "| nodes | GiB/node | launch | found latest | all agree | incomplete skipped | spill left over | "
        "resumed step | all resumed there | bitwise equal | saves | killed after step | save draining at kill |"
    )
    print("|" + "---|" * 13)
    for index, r in enumerate(records):
        print(
            f"| {r['processes']} | {r['share_gib']:.0f} | {index + 1} | {r['latest_seen'] or '-'} | "
            f"{r['processes_agree_on_latest']} | {', '.join(r['incomplete_before']) or '-'} | "
            f"{len(r['spill_before'])} | {optional(r.get('resumed_step'), '')} | "
            f"{optional(r.get('every_process_resumed_there'), '')} | {optional(r.get('restored_bitwise_equal'), '')} | "
            f"{', '.join(map(str, r['save_steps'])) or '-'} | {optional(r['killed_at_step'], '')} | "
            f"{optional(r.get('draining_at_kill'), '')} |"
        )


def overlap_table(records: list[dict]) -> None:
    print(
        "| nodes | GiB/node | interval s | mode | stall s (per save) | of which wait s | drain s | "
        "step idle s | step draining s | overhead s | masked | host RSS rise GiB | verified |"
    )
    print("|" + "---|" * 13)
    baseline = {r["processes"]: r for r in records if r["mode"] == "none"}
    for r in records:
        base = baseline[r["processes"]]
        interval = r["interval"] * base["step_idle_median"]
        print(
            f"| {r['processes']} | {r['share_gib']:.0f} | {interval:.0f} | {r['mode']} | {seconds(r['stalls'])} | "
            f"{seconds(r['waits'])} | {seconds(r['drains'])} | {r['step_idle_median']:.3f} | "
            f"{optional(r['step_drain_median'], '.3f')} | {r.get('overhead', 0.0):.1f} | "
            f"{optional(r.get('masked'), '.0%')} | {r['peak_rss_delta_gib']:.0f} | {optional(r['verified'], '')} |"
        )
        if r["mode"] != "none" and r["drains"]:
            rate = r["share_gib"] / float(np.median(r["drains"]))
            print(f"<!-- {r['mode']}: drain {rate:.2f} GiB/s per node; placed: {r['placed']} -->")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="JSONL result files")
    parser.add_argument("--vs-direct", action="store_true", help="One row per mode, against the direct segments")
    args = parser.parse_args()
    for path in args.paths:
        with open(path) as f:
            records = [json.loads(line) for line in f if line.strip()]
        print(f"\n{path}\n")
        if records and "killed_at_step" in records[0]:
            resume_table(records)
        elif records and "save_steps" in records[0]:
            if args.vs_direct:
                vs_direct_table(records)
            else:
                real_table(records)
        else:
            overlap_table(records)


if __name__ == "__main__":
    main()
