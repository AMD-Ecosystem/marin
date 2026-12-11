# Checkpoint snapshot tier results

TL;DR: on 2 and 3 nodes of 8 MI355X GPUs, parking each node's checkpoint share in host memory and node-local
NVMe, then draining it to the shared NFS store in the background (`disk` mode, default 16 GiB staging budget),
cut the training time lost to checkpointing by 76-89% compared with writing straight to NFS. Checkpoints ranged
from 129 GiB to 511 GiB. A 511 GiB checkpoint on 3 nodes cost 433 s of training per run with direct writes and
48 s with `disk` mode. Every restore matched the saved state bitwise, and a kill-and-resume test passed. Results
come from two rounds of one configuration per size, on one cluster, with random tokens as data.

Run commands and mode definitions are in [README.md](README.md). Raw records are in [results/](results/).
`python summarize.py results/<file>.jsonl` and `python summarize.py --vs-direct results/<file>.jsonl` reproduce
every table below.

## Setup

| Item | Value |
|---|---|
| Nodes | 8x AMD MI355X, 3 TB host memory, NVMe scratch, NFSv4.1 shared store |
| Software | ROCm JAX 0.12.0, Levanter `Trainer` and `Checkpointer` from this branch |
| Model | Llama, hidden 5120, MLP 27648, 40 heads, 8 KV heads, vocab 128256, sequence 4096, f32 parameters and Adam, bf16 compute |
| Data | random tokens through Levanter's data loader |
| Mesh | `replica_dcn` = nodes, `data` = 8: FSDP inside a node, gradient all-reduce across nodes |
| Batch | 2 sequences per GPU |
| State size | 12 bytes per parameter: 129, 195, 260, 385 and 511 GiB for 21, 33, 45, 68 and 91 layers |
| Share | one node's part of the state: the state over the node count |

Storage rates measured on these nodes with direct-write microbenchmarks (not stored in `results/`): NVMe scratch
writes 3.8 GiB/s per node. NFS writes 3.3 GiB/s from one node and 1.3 GiB/s per node with three nodes writing at
once. Copying 32 GiB from 8 GPUs to host takes 11 s through pageable memory and 0.28 s as one DMA into pinned
host memory (`bench_d2h.py`).

Each segment trains `none` (no saves, the baseline) or one write mode. A segment saves a temporary checkpoint
after `--interval` steps, a permanent one after twice that, then trains `--interval - 1` more steps while the last
save drains. It then restores the permanent checkpoint and compares it with the saved state through exact uint32
checksums. Each file runs the modes twice in one process unless noted, called round 1 and round 2 below.

Overhead is a segment's wall time minus the baseline's, so it includes the final wait for the last drain. Stall is
the time a save blocks training and drain is the time from a save returning to its commit, both as the maximum
across processes. Reduction compares a mode's mean overhead with the mean overhead of `direct` at the same
staging budget.

## Reduction in training time lost to checkpointing

Mean overhead in seconds per run (two saves), with the reduction against `direct` in parentheses. `direct` is
Levanter's NFS write path on this branch. Upstream `main` (`332cc3f1c8`), run as a control, matched it within
noise: 168.7 s against 163.7 s at 3 nodes and 65 GiB, 294.5 s against 291.0 s at 3 nodes and 128 GiB, and 217.0 s
against 216.0 s at 2 nodes and 130 GiB.

| Nodes | GiB per node | Checkpoint GiB | Baseline s | direct | disk | host_disk | host | Results file |
|---|---|---|---|---|---|---|---|---|
| 2 | 65 | 129 | 232 | 114.1 | 27.8 (76%) | 23.7 (79%) | 36.8 (68%) | `real_n2_64g_rerun.jsonl` |
| 3 | 65 | 195 | 359 | 163.7 | 18.0 (89%) | 32.1 (80%) | 60.0 (63%) | `real_n3_64g.jsonl` |
| 2 | 130 | 260 | 753 | 216.0 | 23.9 (89%) | 64.2 (70%) | 72.3 (67%) | `real_n2_128g.jsonl` |
| 3 | 128 | 385 | 825 | 291.0 | 40.7 (86%) | 82.0 (72%) | 248.6 (15%) | `real_n3_128g.jsonl` |

`disk` kept 16 GiB per node in host memory and put the rest on NVMe. `host_disk` kept half the share in host
memory. `host` kept all of it. `real_n2_64g.jsonl` holds an earlier 2-node run that was cancelled in round 2,
plus the upstream control for that size.

Per save, at 3 nodes and 65 GiB per node, direct writes blocked training for 80 s. In round 2, `disk`,
`host_disk` and `host` blocked it for 2 s or less (stalls of 1.8/1.9 s, 1.7/1.6 s and 0.8/1.1 s for the two saves).

## Half a terabyte, by host staging budget

91 layers, 511 GiB of state, 170 GiB per node on 3 nodes, a save every 64 steps (271 s at 4.2 s per step).
Baseline 812 s. One segment per cell. The budget is `max_staged_host_bytes`. `disk` keeps that much of the
share in host memory and puts the rest on NVMe. At 256 GiB the whole share fits in host memory, so that segment
is the `host` mode, and no `direct` segment ran at that budget.

| Budget GiB | direct overhead s | direct stall s | disk overhead s | disk stall s | Reduction | Host memory rise, disk GiB |
|---|---|---|---|---|---|---|
| 8 | 493.6 | 244/249 | 106.4 | 40.6/19.5 | 78% | 92 |
| 16 | 433.1 | 219/214 | 47.9 | 30.3/10.1 | 89% | 100 |
| 64 | 314.0 | 196/190 | 153.0 | 87.8/6.4 | 51% | 221 |
| 128 | 274.1 | 217/173 | 222.1 | 107.5/3.1 | 19% | 374 |
| 256 | - | - | 186.8 | 132.8/0.9 | - | 451 |

The default budget of 16 GiB gave the largest reduction of the five budgets. In `disk` mode the first save's stall
grows with the budget, from 30 s at 16 GiB to 133 s at 256 GiB, while the second save's stall falls from 10 s to
1 s. Direct stalls fall from 244 s at 8 GiB to 173-217 s at 64 and 128 GiB.

## Kill and resume

`real_n2_resume.jsonl` (2 nodes) and `real_n3_resume.jsonl` (3 nodes), `host_disk` mode, 65 GiB per node:

1. Saves at steps 40 and 80. Killed at step 85 while step 80 drained.
2. Restart finds step 40 as the latest complete checkpoint, skips the incomplete step 80, and every process
   agrees. The restored state is bitwise equal to the saved one. It saves step 80 again and step 120, then is
   killed.
3. Restart resumes from step 120 with a bitwise-equal state.

## Observations

- The tiers hide the drain only while it finishes before the next save. At 3 nodes and 65 GiB per node a save
  interval is 120 s and drains take 53-76 s. At 511 GiB the interval is 271 s and `disk` drains take 200-233 s at
  8 and 16 GiB. The next save waits for the previous drain, so a shorter interval would stall by the difference.
- Steps that overlap a drain take the same time as idle steps: in the real-training files the median draining
  step is within 1% of the idle step for every tiered segment except `host` at 3 nodes and 128 GiB in round 1
  (3.59 s against 3.22 s). Some direct segments show slower steps while their last chunks commit: 7.5 s against
  1.6 s at 3 nodes and 65 GiB in round 2, and 12.8 s against 4.2 s at 511 GiB with a 16 GiB budget.
- The first save of a tiered segment stalls longer than its second save in 29 of 33 segments. At 3 nodes and
  65 GiB, `disk` stalls 17.4 s and then 2.4 s in round 1, and 1.8 s and 1.9 s in round 2. The cause is not known.
  The first allocation of pinned host memory could explain it, and would also explain why the first stall grows
  with the budget in the table above. We did not measure that allocation.
- `host` mode at 3 nodes and 128 GiB per node blocked training for about 124 s per save in both rounds, while `host`
  at 2 nodes and 130 GiB per node blocked it for 1.5 s in round 2. The records keep only the maximum stall across
  processes, so a single slow node cannot be separated from a size effect. The cause is not known. `disk` mode did
  not show this at the same size.
- The rise in a process's resident memory ranged from 1.0 to 2.65 times the share. The largest rises were the 511 GiB
  segments with large budgets: 374 GiB at a 128 GiB budget and 451 GiB at 256 GiB, against 100 GiB at the default
  16 GiB budget. Nodes need that much free host memory plus the model's own use.
- Two 2-node synthetic runs once reported unverified restores. The cause was a snapshot reading a pinned host array
  before its device-to-host copy finished. Commit "Test that tier snapshots wait for in-flight device-to-host
  copies" covers it. Every restore in the files in `results/` verified, including
  `n2_16g_every_save_verified.jsonl`, which restores after every save.

## Limits of this evidence

- Each configuration ran for two rounds at most. The spread between rounds is large for `host` and `host_disk`,
  so differences of a few seconds between modes are not established.
- The data is random tokens. The collective traffic is real, but there is no data pipeline load, evaluation, or
  other work between steps.
- One cluster, one NFS server, one NVMe layout, ROCm only. We did not test object storage, TPUs, or CUDA.
- A killed process was tested. A node crash or power loss during a drain was not. The NVMe tier writes with
  `tofile` and does not call `fsync`. A checkpoint becomes visible only after every process has drained, so a
  crash loses the checkpoint in flight and a restart uses the previous one.
- At 511 GiB we ran `direct` and `disk` only. `host` appears as the 256 GiB `disk` segment, and `host_disk` did not run.
- Cluster-wide effects of many jobs checkpointing to the same NFS server at once were not measured.

## Code versions

The `git` field in each record is a commit of this branch before it was rebased onto the latest `main`:

| Recorded commit | Commit subject on this branch |
|---|---|
| `963130fa2f` | Park checkpoint snapshots in host memory and local disk tiers |
| `f135b237d6` | Remove checkpoint spill directories left by killed saves |
| `eb5f2359c3` | Document the cleanup of spill files left by killed saves |
| `332cc3f1c8` | Upstream `main` without the tiers (control) |

## Synthetic training loop

`bench_train_overlap.py` replaces the model with a matmul chain and saves through `tree_serialize_leaves_tensorstore`.
Its records (`n2_16g_short_interval.jsonl`, `n3_64g.jsonl`, `n3_64g_short_interval.jsonl`,
`n2_16g_every_save_verified.jsonl`, `diag_n1_64g_host.jsonl`) were taken first and show the same ordering of modes.
The real-training results above supersede them.
