# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint cost inside real Levanter training, on one or more nodes.

Trains a Llama model with Levanter's ``Trainer``, FSDP-sharded across every GPU of every node, so
each step all-gathers parameters and reduce-scatters gradients between nodes. Checkpoints go
through ``levanter.checkpoint.Checkpointer`` the way the trainer's default hook drives it:
``on_step`` after every step, temporary checkpoints on the save interval, permanent ones from the
step policy, ``metadata.json`` written by process 0 once every process has committed, older
temporary checkpoints deleted after a later commit, and each save waiting for the previous one.
The checkpointer's clock counts steps instead of seconds, so every mode saves at the same steps.

Each node writes its own shards, so a node's share of the checkpoint is the state over the node
count. One process trains through a sequence of segments, one per mode, each with a fresh
checkpointer under its own directory: a temporary save after ``--interval`` steps, a permanent one
after twice that, then ``--interval - 1`` more steps while the last save drains. The segment's
permanent checkpoint is restored and compared with the saved state through exact uint32
checksums, then deleted. ``none`` segments save nothing and give the baseline.

``--resume-run`` instead trains one checkpointer at the trainer's own checkpoint path, resuming from
the latest complete checkpoint there, and ``--kill-at-step`` ends every process abruptly to test the
restart.
"""

import argparse
import datetime
import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
import zlib
from pathlib import Path

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import jax.random as jrandom
import jmp
import levanter
import levanter.trainer
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import (
    CHECKPOINT_METADATA_FILENAME,
    Checkpointer,
    CheckpointerConfig,
    CheckpointInterval,
    discover_latest_checkpoint,
    load_checkpoint,
)
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import NamedLmDataset
from levanter.data.text.examples import GrugLmExample
from levanter.distributed import DistributedConfig
from levanter.layers.attention import AttentionBackend
from levanter.models.llama import LlamaConfig
from levanter.optim.config import AdamConfig
from levanter.tensorstore_serialization import TensorStoreWriteConfig
from levanter.tracker import NoopConfig
from levanter.trainer import StepInfo, Trainer, TrainerConfig
from levanter.utils.mesh import MeshConfig

logger = logging.getLogger("bench_train_real")

GIB = 1024**3
MODES = ("none", "direct", "disk", "host_disk", "host")
WARMUP_STEPS = 3
SLOW_STEP_FACTOR = 1.5
CHECKSUMS_FILE = "checksums.json"
_EPOCH = datetime.datetime(2000, 1, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="Checkpoint root on the shared checkpoint store")
    parser.add_argument("--spill-dir", help="Node-local directory for the disk tier")
    parser.add_argument("--out", required=True, help="JSONL file process 0 appends results to")
    parser.add_argument("--log-dir", default="/tmp/bench_train_real_logs")
    parser.add_argument("--run-id", help="Defaults to a timestamped id; --resume-run reuses it across launches")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES, help="One segment per entry")
    parser.add_argument("--budget-gib", type=float, default=16.0, help="Host staging budget of direct and disk")
    parser.add_argument("--interval", type=int, required=True, help="Steps between saves")
    parser.add_argument("--gpus-per-node", type=int, help="Initialize JAX distributed with this many local GPUs")
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate", type=int, default=27648)
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=128256)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--batch-per-device", type=int, default=1)
    parser.add_argument(
        "--attention", default=AttentionBackend.VANILLA.value, choices=[b.value for b in AttentionBackend]
    )
    parser.add_argument("--resume-run", action="store_true", help="Train one checkpointer at the run's own path")
    parser.add_argument("--mode", default="host_disk", choices=MODES[1:], help="Mode of a --resume-run")
    parser.add_argument("--steps", type=int, help="Last step of a --resume-run")
    parser.add_argument("--permanent-every", type=int, help="Step policy of a --resume-run")
    parser.add_argument("--kill-at-step", type=int, help="Every process exits abruptly after this step")
    parser.add_argument("--commit-before-kill", action="store_true", help="Wait for pending saves before the kill")
    return parser.parse_args()


def git_revision() -> str:
    directory = os.path.dirname(os.path.abspath(levanter.__file__))
    return subprocess.check_output(["git", "-C", directory, "rev-parse", "--short", "HEAD"], text=True).strip()


def rss_bytes() -> int:
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("no VmRSS in /proc/self/status")


class PeakRss:
    """Samples this process's resident set every 50 ms; ``peak`` is the max since ``reset``."""

    def __init__(self):
        self.peak = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def reset(self) -> int:
        self.peak = rss_bytes()
        return self.peak

    def _run(self):
        while True:
            time.sleep(0.05)
            self.peak = max(self.peak, rss_bytes())


class SaveLog(logging.Handler):
    """Times each save's start and, on process 0, its commit, from the checkpointer's own log lines."""

    def __init__(self):
        super().__init__()
        self.started: dict[int, float] = {}
        self.committed: dict[int, float] = {}

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if message.startswith("Saving checkpoint to "):
            self.started[int(message.rsplit(" ", 1)[1])] = time.perf_counter()
        elif message.startswith("Saved checkpoint to "):
            self.committed[int(message.rsplit(" ", 1)[1])] = time.perf_counter()

    def draining(self) -> bool:
        return any(step not in self.committed for step in self.started)


class StepClock:
    """A checkpointer clock whose seconds are training steps."""

    def __init__(self):
        self.step = 0

    def __call__(self) -> datetime.datetime:
        return _EPOCH + datetime.timedelta(seconds=self.step)


def gather_max(value: float) -> float:
    return float(np.max(multihost_utils.process_allgather(np.array([value], dtype=np.float64))))


def gather_list_max(values: list[float]) -> list[float]:
    if not values:
        return []
    return [float(v) for v in np.max(multihost_utils.process_allgather(np.array(values, dtype=np.float64)), axis=0)]


def _leaf_bits(x: jax.Array) -> jax.Array:
    if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
        x = jax.random.key_data(x)
    if x.dtype == jnp.bool_:
        return x.astype(jnp.uint32)
    unsigned = {1: jnp.uint8, 2: jnp.uint16, 4: jnp.uint32}[x.dtype.itemsize]
    return jax.lax.bitcast_convert_type(x, unsigned).astype(jnp.uint32)


def _leaf_checksums(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    # Wrapping uint32 sums are exact in any reduction order, so the check is bitwise across nodes.
    # The position-weighted sum also catches values written to the wrong place.
    bits = _leaf_bits(x)
    position = jnp.zeros(bits.shape, jnp.uint32)
    stride = 1
    for axis in reversed(range(bits.ndim)):
        position = position + jax.lax.broadcasted_iota(jnp.uint32, bits.shape, axis) * jnp.uint32(stride % 2**32)
        stride *= bits.shape[axis]
    return jnp.sum(bits, dtype=jnp.uint32), jnp.sum(
        bits * (position * jnp.uint32(2) + jnp.uint32(1)), dtype=jnp.uint32
    )


def make_checksums(mesh):
    @jax.jit
    def checksums(tree):
        sums = [s for leaf in jax.tree.leaves(eqx.filter(tree, eqx.is_array)) for s in _leaf_checksums(leaf)]
        return jax.lax.with_sharding_constraint(jnp.stack(sums), NamedSharding(mesh, P()))

    def host_checksums(tree) -> list[int]:
        return [int(v) for v in np.asarray(checksums(tree).addressable_data(0))]

    return host_checksums


def state_bytes(tree) -> int:
    return sum(leaf.nbytes for leaf in jax.tree.leaves(eqx.filter(tree, eqx.is_array)))


def write_config(mode: str, share: int, args: argparse.Namespace) -> TensorStoreWriteConfig:
    budget = int(args.budget_gib * GIB)
    if mode == "direct":
        return TensorStoreWriteConfig(file_io_locking="lockfile", max_staged_host_bytes=budget)
    if args.spill_dir is None and mode in ("disk", "host_disk"):
        raise ValueError(f"mode {mode} needs --spill-dir")
    if mode == "disk":
        return TensorStoreWriteConfig(
            file_io_locking="lockfile", max_staged_host_bytes=budget, local_spill_path=args.spill_dir
        )
    if mode == "host_disk":
        return TensorStoreWriteConfig(
            file_io_locking="lockfile", max_staged_host_bytes=share // 2, local_spill_path=args.spill_dir
        )
    if mode == "host":
        return TensorStoreWriteConfig(file_io_locking="lockfile", max_staged_host_bytes=share + GIB)
    raise ValueError(f"mode {mode} has no write config")


def median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


class Segment:
    """One mode's stretch of training: per-step timings, its saves' stalls and drains, and its wall."""

    def __init__(self, mode: str, checkpointer: Checkpointer | None, save_log: SaveLog, first_step: int):
        self.mode = mode
        self.checkpointer = checkpointer
        self.save_log = save_log
        self.first_step = first_step
        self.save_steps: list[int] = []
        self.stalls: list[float] = []
        self.save_returned: dict[int, float] = {}
        self.checksums: dict[int, list[int]] = {}
        self.checksum_seconds = 0.0
        self.iteration_times: list[float] = []
        self.step_durations: list[float] = []
        self.draining: list[bool] = []

    def record_step(self, step: int, iteration_time: float, step_duration: float, drained_during: bool):
        self.iteration_times.append(iteration_time)
        self.step_durations.append(step_duration)
        self.draining.append(drained_during)


class CheckpointProbe:
    """The trainer's checkpoint hook, timed. Saves the segment's checkpointer decides on and records them."""

    def __init__(self, clock: StepClock, save_log: SaveLog, checksums, on_save=None):
        self.clock = clock
        self.save_log = save_log
        self.checksums = checksums
        self.on_save = on_save
        self.segment: Segment | None = None

    def __call__(self, info: StepInfo, force: bool = False):
        segment = self.segment
        if force or segment is None or segment.checkpointer is None:
            return
        self.clock.step = info.step
        saves_before = len(self.save_log.started)
        started = time.perf_counter()
        segment.checkpointer.on_step(tree=info.state.saveable_state, step=info.step)
        returned = time.perf_counter()
        if len(self.save_log.started) == saves_before:
            return
        segment.save_steps.append(info.step)
        segment.stalls.append(returned - started)
        segment.save_returned[info.step] = returned
        segment.checksums[info.step] = self.checksums(info.state.saveable_state)
        if self.on_save is not None:
            self.on_save(info.step, segment.checksums[info.step])
        segment.checksum_seconds += time.perf_counter() - returned


def verify(trainer: Trainer, template, path: str, expected: list[int], checksums) -> bool:
    restored = load_checkpoint(template, path, axis_mapping=trainer.parameter_axis_mapping, mesh=trainer.device_mesh)
    matched = checksums(restored) == expected
    del restored
    return matched


def synthetic_examples(count: int, seq_len: int, vocab_size: int) -> list[GrugLmExample]:
    rng = np.random.default_rng(0)
    loss_weight = np.ones(seq_len, dtype=np.float32)
    loss_weight[-1] = 0
    return [
        GrugLmExample(tokens=rng.integers(0, vocab_size, seq_len, dtype=np.int32), loss_weight=loss_weight)
        for _ in range(count)
    ]


def append_result(path: str, record: dict) -> None:
    if jax.process_index() != 0:
        return
    line = json.dumps(record)
    logger.info("RESULT %s", line)
    with open(path, "a") as out:
        out.write(line + "\n")


def remove_tree(path: str) -> None:
    if jax.process_index() == 0 and os.path.exists(path):
        shutil.rmtree(path)
    multihost_utils.sync_global_devices(f"removed {path}")


def segment_record(segment: Segment, base: dict, peak_rss: int, rss_at_start: int, final_wait: float) -> dict:
    idle = [t for t, d in zip(segment.iteration_times, segment.draining) if not d]
    saves = set(segment.save_steps)
    idle_no_save = [
        t
        for i, (t, d) in enumerate(zip(segment.iteration_times, segment.draining))
        if not d and i + segment.first_step not in saves
    ]
    drain_steps = [
        t
        for i, (t, d) in enumerate(zip(segment.iteration_times, segment.draining))
        if d and i + segment.first_step not in saves
    ]
    idle_median = median(idle_no_save)
    wall = sum(segment.iteration_times) + final_wait - segment.checksum_seconds
    drains = [
        segment.save_log.committed[s] - segment.save_returned[s] if s in segment.save_log.committed else None
        for s in segment.save_steps
    ]
    slow = [
        {"step": i + segment.first_step, "seconds": round(t, 3), "draining": d}
        for i, (t, d) in enumerate(zip(segment.iteration_times, segment.draining))
        if idle_median is not None and t > SLOW_STEP_FACTOR * idle_median and i + segment.first_step not in saves
    ]
    return {
        **base,
        "mode": segment.mode,
        "first_step": segment.first_step,
        "steps": len(segment.iteration_times),
        "wall": wall,
        "final_wait": final_wait,
        "checksum_seconds": segment.checksum_seconds,
        "step_idle_median": idle_median,
        "step_drain_median": median(drain_steps),
        "steps_while_draining": len(drain_steps),
        "excess_over_idle": None if idle_median is None else wall - idle_median * len(segment.iteration_times),
        "save_steps": segment.save_steps,
        "stalls": gather_list_max(segment.stalls),
        "drains": drains,
        "slow_steps": slow,
        "peak_rss_gib": gather_max(peak_rss) / GIB,
        "peak_rss_delta_gib": gather_max(peak_rss - rss_at_start) / GIB,
        "idle_iteration_median": median(idle),
    }


def run_segments(args, trainer, state, train_iter, probe, save_log, peak, base, checksums):
    run_root = os.path.join(args.root, trainer.run_id)
    step = int(state.step) - 1
    for index, mode in enumerate(args.modes):
        directory = os.path.join(run_root, f"seg{index:02d}-{mode}")
        checkpointer = None
        if mode != "none":
            probe.clock.step = step
            permanent = step + 2 * args.interval
            checkpointer = Checkpointer(
                base_path=directory,
                save_interval=datetime.timedelta(seconds=args.interval),
                step_policies=[CheckpointInterval(every=permanent, until=permanent)],
                dt_now_injection=probe.clock,
                write_config=write_config(mode, base["share_bytes"], args),
            )
        segment = Segment(mode, checkpointer, save_log, first_step=step + 1)
        save_log.started.clear()
        save_log.committed.clear()
        probe.segment = segment
        multihost_utils.sync_global_devices(f"segment {index}")
        rss_at_start = peak.reset()
        last = time.perf_counter()
        for _ in range(3 * args.interval - 1):
            draining_before = save_log.draining()
            info = next(train_iter)
            now = time.perf_counter()
            segment.record_step(info.step, now - last, info.step_duration, draining_before or save_log.draining())
            last = now
            step = info.step
            state = info.state
        final_wait = 0.0
        verified = None
        temporary_pruned = None
        if checkpointer is not None:
            started = time.perf_counter()
            checkpointer.wait_until_finished()
            final_wait = time.perf_counter() - started
            multihost_utils.sync_global_devices(f"segment {index} finished")
            permanent_step = segment.save_steps[-1]
            verified = verify(
                trainer,
                state.saveable_state,
                os.path.join(directory, f"step-{permanent_step}"),
                segment.checksums[permanent_step],
                checksums,
            )
            verified = bool(gather_max(0.0 if verified else 1.0) == 0.0)
            temporary_pruned = all(
                not os.path.exists(os.path.join(directory, f"step-{s}")) for s in segment.save_steps[:-1]
            )
        record = segment_record(segment, base, peak.peak, rss_at_start, final_wait)
        record.update(verified=verified, temporary_pruned=temporary_pruned)
        append_result(args.out, record)
        probe.segment = None
        remove_tree(directory)
    return state


def load_saved_checksums(path: str) -> dict[str, list[int]]:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def record_saved_checksums(path: str, step: int, sums: list[int]) -> None:
    if jax.process_index() != 0:
        return
    saved = load_saved_checksums(path)
    saved[str(step)] = sums
    temporary = f"{path}.tmp"
    with open(temporary, "w") as f:
        json.dump(saved, f)
    os.replace(temporary, path)


def gather_text(text: str) -> bool:
    """True when ``text`` is the same on every process."""
    digests = multihost_utils.process_allgather(np.array([zlib.crc32(text.encode())], dtype=np.int64))
    return bool(np.all(digests == digests[0]))


def incomplete_checkpoints(run_root: str) -> list[str]:
    if not os.path.isdir(run_root):
        return []
    return sorted(
        name
        for name in os.listdir(run_root)
        if name.startswith("step-") and not os.path.exists(os.path.join(run_root, name, CHECKPOINT_METADATA_FILENAME))
    )


def spill_entries(spill_dir: str | None) -> list[str]:
    if spill_dir is None or not os.path.isdir(spill_dir):
        return []
    return sorted(os.listdir(spill_dir))


def run_resume(args, trainer, state, train_iter, probe, save_log, peak, base, checksums, resume_info):
    run_root = trainer.checkpoint_path
    checksum_path = os.path.join(run_root, CHECKSUMS_FILE)
    step = int(state.step) - 1
    probe.clock.step = step
    checkpointer = Checkpointer(
        base_path=run_root,
        save_interval=datetime.timedelta(seconds=args.interval),
        step_policies=[CheckpointInterval(every=args.permanent_every)],
        dt_now_injection=probe.clock,
        write_config=write_config(args.mode, base["share_bytes"], args),
    )
    probe.on_save = lambda s, sums: record_saved_checksums(checksum_path, s, sums)
    segment = Segment(args.mode, checkpointer, save_log, first_step=step + 1)
    probe.segment = segment
    rss_at_start = peak.reset()
    last = time.perf_counter()
    while step < args.steps:
        draining_before = save_log.draining()
        info = next(train_iter)
        now = time.perf_counter()
        segment.record_step(info.step, now - last, info.step_duration, draining_before or save_log.draining())
        last = now
        step = info.step
        if step == args.kill_at_step:
            if args.commit_before_kill:
                checkpointer.wait_until_finished()
            record = segment_record(segment, base, peak.peak, rss_at_start, 0.0)
            record.update(resume_info, killed_at_step=step, draining_at_kill=save_log.draining())
            append_result(args.out, record)
            multihost_utils.sync_global_devices("kill")
            logging.shutdown()
            os._exit(137)
    started = time.perf_counter()
    checkpointer.wait_until_finished()
    record = segment_record(segment, base, peak.peak, rss_at_start, time.perf_counter() - started)
    record.update(resume_info, killed_at_step=None)
    append_result(args.out, record)


def train(args: argparse.Namespace) -> None:
    if args.resume_run and (args.run_id is None or args.steps is None or args.permanent_every is None):
        raise ValueError("--resume-run needs --run-id, --steps, and --permanent-every")
    run_id = args.run_id or f"ckpt-real-{time.strftime('%Y%m%d-%H%M%S')}"
    batch_size = jax.device_count() * args.batch_per_device
    total_steps = args.steps if args.resume_run else WARMUP_STEPS + len(args.modes) * (3 * args.interval - 1)
    model_cfg = LlamaConfig(
        max_seq_len=args.seq_len,
        hidden_dim=args.hidden,
        intermediate_dim=args.intermediate,
        num_layers=args.layers,
        num_heads=args.heads,
        num_kv_heads=args.kv_heads,
        attn_backend=AttentionBackend(args.attention),
    )
    trainer_cfg = TrainerConfig(
        id=run_id,
        log_dir=Path(args.log_dir),
        mesh=MeshConfig(),
        require_accelerator=False,
        mp=jmp.get_policy("p=f32,c=bfloat16"),
        train_batch_size=batch_size,
        num_train_steps=total_steps + 1,
        tracker=NoopConfig(),
        checkpointer=CheckpointerConfig(base_path=args.root),
        distributed=DistributedConfig(initialize_jax_distributed=False),
        log_jaxprs=False,
        log_xla_hlo=False,
    )
    levanter.trainer.initialize(trainer_cfg)
    save_log = SaveLog()
    logging.getLogger("levanter.checkpoint").addHandler(save_log)
    peak = PeakRss()

    def loss_function(model, example, *, key=None):
        return model.compute_next_token_loss(example, key=key)

    optimizer = AdamConfig(learning_rate=1e-5, warmup=0.0).build(total_steps + 1)
    with Trainer(trainer_cfg, optimizer, loss_function, add_default_hooks=False) as trainer:
        Vocab = hax.Axis("vocab", args.vocab)
        model_key, training_key = jrandom.split(jrandom.PRNGKey(0))
        run_root = trainer.checkpoint_path
        resume_info: dict = {}
        if args.resume_run:
            latest = discover_latest_checkpoint(run_root) or ""
            resume_info = {
                "latest_seen": os.path.basename(latest) or None,
                "processes_agree_on_latest": gather_text(latest),
                "incomplete_before": incomplete_checkpoints(run_root),
                "spill_before": spill_entries(args.spill_dir),
            }
        elif os.path.exists(run_root):
            raise ValueError(f"segments need a fresh run; {run_root} exists")
        started = time.perf_counter()
        state = trainer.initial_state(training_key, model_init=lambda: model_cfg.build(Vocab, key=model_key))
        init_seconds = time.perf_counter() - started
        checksums = make_checksums(trainer.device_mesh)
        total_bytes = state_bytes(state.saveable_state)
        # A save splits every shard across the processes holding a copy, so each writes an even share.
        share = -(-total_bytes // jax.process_count())
        if args.resume_run and int(state.step) > 0:
            resumed = int(state.step) - 1
            expected = load_saved_checksums(os.path.join(run_root, CHECKSUMS_FILE)).get(str(resumed))
            steps_seen = multihost_utils.process_allgather(np.array([resumed], dtype=np.int64))
            resume_info.update(
                resumed_step=resumed,
                every_process_resumed_there=bool(np.all(steps_seen == resumed)),
                restored_bitwise_equal=expected is not None and checksums(state.saveable_state) == expected,
            )
        base = {
            "host": socket.gethostname(),
            "processes": jax.process_count(),
            "devices": jax.device_count(),
            "platform": jax.devices()[0].platform,
            "git": git_revision(),
            "run_id": run_id,
            "layers": args.layers,
            "state_gib": total_bytes / GIB,
            "mesh": dict(trainer.device_mesh.shape),
            "share_bytes": share,
            "share_gib": share / GIB,
            "budget_gib": args.budget_gib,
            "interval": args.interval,
            "batch": batch_size,
            "seq_len": args.seq_len,
            "init_seconds": init_seconds,
        }
        logger.info("BENCH %s", json.dumps(base))

        examples = synthetic_examples((total_steps + 1) * batch_size, args.seq_len, args.vocab)
        dataset = NamedLmDataset(ListAsyncDataset(examples), model_cfg.max_Pos.resize(args.seq_len))
        loader = trainer.data_loader(dataset).iter_from_step(int(state.step))
        probe = CheckpointProbe(StepClock(), save_log, checksums)
        trainer.add_hook(probe, every=1)
        train_iter = trainer.training_steps(state, loader)
        if not args.resume_run:
            for _ in range(WARMUP_STEPS):
                state = next(train_iter).state
            run_segments(args, trainer, state, train_iter, probe, save_log, peak, base, checksums)
        else:
            run_resume(args, trainer, state, train_iter, probe, save_log, peak, base, checksums, resume_info)


def main() -> None:
    args = parse_args()
    if args.gpus_per_node is not None:
        # Reads the coordinator from JAX_COORDINATOR_ADDRESS, which run_on_nodes.sh sets to an address on the
        # nodes' shared subnet; the hostname Levanter's Slurm detection would use may resolve elsewhere.
        jax.distributed.initialize(local_device_ids=list(range(args.gpus_per_node)))
    train(args)
    multihost_utils.sync_global_devices("done")
    if args.gpus_per_node is not None:
        # Shutting down together keeps process 0's coordination service up until every process is done with
        # it. The GPU plugin still polls that service for dead peers until the process exits, so each process
        # then logs a cancelled and a refused WatchTasks call; both are harmless.
        jax.distributed.shutdown()


if __name__ == "__main__":
    main()
