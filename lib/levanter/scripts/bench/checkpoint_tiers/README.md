# Checkpoint snapshot tier benchmarks

These scripts measure how much of a checkpoint save the snapshot tiers in
`levanter.checkpoint_tiers` hide behind training, on one or more GPU nodes. A
save copies each process's share of the state into host memory, overflowing
to node-local disk when `TensorStoreWriteConfig.local_spill_path` is set,
and returns. The tiers then drain into the checkpoint store while training
continues.

| Script | Measures |
|---|---|
| `bench_train_real.py` | Levanter `Trainer` and `Checkpointer` training a Llama model across nodes, per write mode; also the kill-and-resume test |
| `bench_train_overlap.py` | A synthetic training loop that saves through `tree_serialize_leaves_tensorstore` directly |
| `bench_interference.py` | Which part of a drain slows concurrent GPU steps |
| `bench_d2h.py` | Device-to-host copy methods, in GiB/s |
| `check_pinned_view.py` | The tiers' zero-copy views of pinned host arrays, on a real GPU |
| `summarize.py` | Markdown tables of the JSONL results |
| `run_on_nodes.sh` | Runs one process of a script per node under `srun` |

## Quick start

1. Build the ROCm environment once on a login node, as in
   [experiments/amd/hpcfund/README.md](../../../../../experiments/amd/hpcfund/README.md):

   ```bash
   UV_PROJECT_ENVIRONMENT=$HOME/venvs/marin-rocm uv sync --all-packages --extra rocm --no-dev
   export PYTHON=$HOME/venvs/marin-rocm/bin/python
   ```

2. Pick a checkpoint root on the shared filesystem (`--root`), and a directory on each node's own disk (`--spill-dir`),
   such as `/shared/$USER/ckpt-real` and `/scratch/$USER/ckpt-spill`. The spill directory needs free space for the
   share minus the staging budget, and the nodes need host memory for about twice the budget plus whatever the
   mode parks in host memory.
3. Smoke test on one node. It trains a 36 GiB state for 29 steps per mode, saves twice, restores, and checks the
   restore bitwise:

   ```bash
   srun -N1 --ntasks-per-node=1 --gres=gpu:8 --exclusive -t 30 ./run_on_nodes.sh bench_train_real.py \
       --gpus-per-node 8 --root /shared/$USER/ckpt-real --spill-dir /scratch/$USER/ckpt-spill \
       --out results/smoke.jsonl --layers 4 --interval 10 --modes none direct disk
   $PYTHON summarize.py results/smoke.jsonl
   ```

4. Run it on several nodes with a state large enough that a save takes minutes, as in the command under
   [Real training](#real-training-bench_train_realpy). The share per node is the state over the node count, and
   `--layers` sets the state at about 5.45 GiB per layer plus 14.7 GiB for the embeddings. A save interval
   (`--interval` steps times the step time) must exceed the drain time, or the next save waits for it.
5. Read the results with `$PYTHON summarize.py results/<file>.jsonl`, and with `--vs-direct` for the reduction in lost
   training time against the `direct` segments.

To turn the tiers on in your own training run, set `checkpointer.write.local_spill_path`; see "Hiding Checkpoint I/O
Behind Training" in [Configuration.md](../../../docs/reference/Configuration.md).

The budget sweep over a 0.5 TiB checkpoint on 3 nodes (91 layers, 170 GiB per node) took about 4 hours of three
nodes. It ran one launch per `--budget-gib` value, with the `none` baseline in the first launch. `summarize.py`
finds the baseline of a launch that has none among the records with the same code, node count, model and interval:

```bash
common="--gpus-per-node 8 --root /shared/$USER/ckpt-real --spill-dir /scratch/$USER/ckpt-spill \
    --out results/real_n3_512g.jsonl --layers 91 --interval 64 --batch-per-device 2"
srun -N3 --ntasks-per-node=1 --gres=gpu:8 --exclusive -t 100 ./run_on_nodes.sh bench_train_real.py \
    $common --budget-gib 8 --modes none direct disk
for budget in 16 64 128; do
  srun -N3 --ntasks-per-node=1 --gres=gpu:8 --exclusive -t 80 ./run_on_nodes.sh bench_train_real.py \
      $common --budget-gib $budget --modes direct disk
done
```

## Modes

`share` is one node's part of the checkpoint: the state over the node count,
since each save splits every shard across the processes holding a copy.

| Mode | Write config | Save returns after |
|---|---|---|
| `none` | no checkpoint | (the baseline) |
| `direct` | `max_staged_host_bytes` = `--budget-gib` (default 16 GiB); no local disk | all but the last budget is in the store |
| `disk` | `--budget-gib` of host memory plus `local_spill_path` | the share is in host memory and on local NVMe |
| `host_disk` | share/2 of host memory plus `local_spill_path` | half is in host memory, half on NVMe |
| `host` | host memory above the share | the share is in host memory |

## Real training: `bench_train_real.py`

Trains `LlamaLMHeadModel` (hidden 5120, 40 heads, 8 KV heads, MLP 27648,
vocab 128256, sequence 4096, f32 parameters and Adam, bf16 compute) with
Levanter's `Trainer` and its default mesh. On these GPU nodes every node is a
slice, so the mesh is `replica_dcn` = nodes by `data` = 8: FSDP within a
node and data parallelism across nodes, with a gradient all-reduce between
nodes every step. `--layers` sets the state size at about 12 bytes per
parameter.

Saves go through `levanter.checkpoint.Checkpointer` the way the trainer's
default hook drives it:

- `on_step` runs after every step.
- Temporary checkpoints come from the save interval, and permanent ones from
  the step policy.
- Process 0 writes `metadata.json` once every process has committed.
- An older temporary checkpoint is deleted after a later checkpoint commits.
- Each save waits for the previous one.

The checkpointer's clock counts steps instead of seconds, so every mode saves
at the same steps.

One process trains through a sequence of segments, one per `--modes` entry.
Each segment gets a fresh checkpointer under its own directory, then runs:

1. a temporary save after `--interval` steps;
2. a permanent save after twice that;
3. `--interval - 1` more steps while the last save drains.

The permanent checkpoint is then restored and compared with the state saved
at that step through exact uint32 checksums, then deleted. `temporary_pruned`
reports that the temporary checkpoint was gone by then.

```bash
srun -N3 --ntasks-per-node=1 --gres=gpu:8 --exclusive -t 150 \
    env PYTHON=/path/to/venv/bin/python ./run_on_nodes.sh bench_train_real.py \
    --gpus-per-node 8 --root /shared/$USER/ckpt-real --spill-dir /scratch/$USER/ckpt-spill \
    --out results/real_n3_64g.jsonl --layers 33 --batch-per-device 2 --interval 75 \
    --modes none direct disk host_disk host direct disk host_disk host
```

To compare against code without the tiers, run the same script with
`PYTHONPATH` pointing at another checkout's `lib/*/src` and `--modes none
direct direct`; the `git` field records which levanter ran.

Per segment, as the max across processes:

- `stalls`: how long each save blocked the step it ran after.
- `drains`: the time from a save returning until process 0 logged its commit.
- `step_idle_median` and `step_drain_median`: median step times with no save
  in flight and while one drained.
- `wall`: the segment's time, including the final wait for the last drain.
- `peak_rss_delta_gib`: the rise in host resident memory during the segment.

`summarize.py` takes overhead against the `none` segment of the same process,
and masked = 1 - overhead / sum(stall + drain).

### Resume

`--resume-run` trains one checkpointer at the trainer's own checkpoint path,
resuming from the latest complete checkpoint there through
`trainer.initial_state`. `--kill-at-step` makes every process exit with
status 137 after that step, and `--commit-before-kill` waits for pending saves
first. Process 0 records the checksum of every save it starts, so a later
launch can check the state it restored. Each launch records:

- the latest checkpoint each process discovered, and whether all processes
  agreed;
- the step every process resumed from;
- whether the restored state is bitwise equal to the saved one;
- the step directories that have no `metadata.json`;
- what the spill directory held at startup.

The test runs three launches with the same `--run-id`:

```bash
args="--resume-run --run-id resume-n3 --mode host_disk --interval 40 --permanent-every 120 --steps 140"
srun ... --kill-on-bad-exit=1 ./run_on_nodes.sh bench_train_real.py ... $args --kill-at-step 85
srun ... --kill-on-bad-exit=1 ./run_on_nodes.sh bench_train_real.py ... $args --kill-at-step 125 --commit-before-kill
srun ... ./run_on_nodes.sh bench_train_real.py ... $args
```

1. The first launch saves at steps 40 and 80, and is killed while step 80
   drains.
2. The second resumes from step 40, skipping the incomplete step 80. It saves
   step 80 again into the same directory and step 120 permanently, then is
   killed after both commit.
3. The third resumes from step 120.

## Synthetic training: `bench_train_overlap.py`

A bf16 matmul chain stands in for the forward and backward pass. It updates a
float32 state that the step donates, and the state is saved through
`tree_serialize_leaves_tensorstore` every `--interval` steps, without the
`Checkpointer`. The module docstring lists its fields.

## Results

[RESULTS.md](RESULTS.md) has the tables and caveats. In short, on 2 and 3 nodes with 65 to 170 GiB per node, the
`disk` mode cut the training time lost to checkpointing by 76-89% against `direct`, and the kill-and-resume test
passed. The `results/` directory holds the raw JSONL records: `real_*` files are `bench_train_real.py` runs, and
the others come from `bench_train_overlap.py`.
