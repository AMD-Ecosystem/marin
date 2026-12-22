# S3 checkpointing on MI355X: results and recipes

For a 70.3 GiB state on 3 nodes (24 GPUs) that does not fit the host memory budget, staging through local NVMe cut the
training stall of a save from 126 s to 7.4 s against Marin's S3 defaults. The S3 commit took 84 s against 141 s, and a
cold S3 restore 73 s against 101 s. A same-node restart from NVMe took 8.3 s.

The store is Vultr Object Storage, Chicago Performance tier, which Vultr caps at about 1 GB/s (954 MiB/s) per
subscription. Each node has 8 MI355X GPUs, 3 TB of RAM and local NVMe at `/scratch`. `/shared` is NFS.

## Verified 3-node results

Run on 2026-12-22 with `bench_s3_tiers.py`, one save per row, `host_budget=8 GiB` per node against a 23.4 GiB share.
Every restore matched the saved state bit for bit on every shard and every rank. Raw records are in
`results/s3_tiers_n3_70g_verified.jsonl`.

| Mode | Buckets | Upload workers per node | Stall | NFS commit | S3 commit | NVMe restore | NFS restore | S3 restore |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Marin defaults, numbered manifest) | 1 | | 126.0 s | | 141.4 s | | | 100.5 s |
| Path 1: memory to S3 | 4 | | 62.0 s | | 76.6 s | | | 73.2 s |
| Path 2: NVMe to S3 | 4 | 32 | 7.4 s | | 84.5 s | 8.3 s | | 73.2 s |
| Path 3: NVMe to NFS and S3 | 4 | 16 | 7.4 s | 34.1 s | 84.5 s | 8.5 s | 17.8 s | not run |
| Path 3 | 4 | 64 | 7.4 s | 33.6 s | 84.0 s | 8.3 s | 17.8 s | not run |
| Path 3, first save in the process | 4 | 32 | 14.4 s | 40.5 s | 90.2 s | 12.0 s | 17.8 s | 73.1 s |

- The stall is the slowest rank's. The first save in a process also allocates its pinned host buffers.
- NVMe and NFS files were evicted from the client page cache before each restore. The NFS server may still cache them.
- The baseline sets `manifest_kind="numbered"`. Unmodified Marin hangs on this store.

### One bucket against four

A second 3-node run on the same day repeated Path 3 with a 36 s step-timing window. Raw records are in
`results/s3_tiers_n3_70g_long_overlap.jsonl`. The four-bucket save ran first in the process, which adds pinned buffer
allocation to its stall, NFS commit and S3 commit.

| Buckets | Upload workers per node | Stall | NFS commit | S3 commit | NVMe restore | NFS restore | S3 restore | Mean step overhead |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 (first save) | 32 | 12.2 s | 47.9 s | 80.8 s | 11.4 s | 17.6 s | 73.2 s | 1.0% |
| 1 | 16 | 7.4 s | 43.1 s | 82.8 s | 8.2 s | 17.8 s | 73.5 s | 1.1% |

The overhead is the slowest rank's mean over the first 36 s after the save returns, against 14.1 ms steps with no save
running. The step is a matmul loop on each node's own GPUs. Real training with cross-node collectives is untested.

## Recommendations

| Setting | Value | Evidence |
|---|---|---|
| Path | 3 if a node can be lost; 2 if S3 durability after about 15 min is enough | Same stall and S3 commit; Path 3 is on NFS in 34 s |
| Async mode | `nfs_staging_wait_for_s3: false` | The save commits at NFS (34 s) and S3 follows (84 s) |
| Processes | 1 per node | 1, 2, 4 and 8 processes reached 295, 199, 295 and 282 MiB/s PUT on one node |
| `s3_upload_concurrency` | 16 per node | 16, 32 and 64 committed in 84 to 90 s. The code clamps workers to 4 to 16 per bucket |
| `max_chunk_bytes` | 16 MiB | One node, one bucket: 8 to 32 MiB chunks wrote at 238 to 287 MiB/s, 64 MiB and above at 194 to 209 |
| Multipart | leave at 16 MiB | 16 MiB chunks never exceed the threshold, so uploads are single PUTs |
| `max_staged_host_bytes` | above the per-node share if RAM allows | A share that fits skips the NVMe write. Allow about twice this in RAM |
| `nfs_copy_concurrency`, `data_copy_concurrency` | 32 | Used in every run; not swept |
| `read.s3_request_concurrency` | 16 | 16 with one bucket and 32 with four both restored in 73 s |
| `s3_data_buckets` | unset (one bucket) | One and four buckets committed in 83 s and 81 s, and restored in 73 s |
| `save_interval` | at least twice the S3 commit time | See the retention limit below |

Four buckets were 2 to 3 times faster in the 2026-12-18 one- and two-node runs, when one bucket stayed near 300 MiB/s. On
2026-12-22 one bucket reached 870 MiB/s writing and 980 MiB/s reading on 3 nodes. We do not know what changed. If a
one-bucket save stays near 300 MiB/s, set `s3_data_buckets` to four buckets and double both S3 concurrency settings.

### Recipe: Path 3 for Snowball 67B

```yaml
checkpointer:
  base_path: s3://BUCKET/snowball
  save_interval: 30m
  keep_last_temporary_checkpoints: 2
  write:
    kvstore_driver: direct
    max_chunk_bytes: 16777216
    max_staged_host_bytes: 68719476736  # 64 GiB; the share on 16 nodes is about 47 GiB
    data_copy_concurrency: 32
    local_cache_path: /scratch/ckpt-cache
    local_cache_keep: 2
    nfs_staging_path: /shared/ckpt-staging
    nfs_copy_concurrency: 32
    nfs_staging_wait_for_s3: false
    s3_upload_concurrency: 16
  read:
    max_in_flight_bytes: 68719476736
    request_concurrency: 64
    s3_request_concurrency: 16
    local_cache_path: /scratch/ckpt-cache
    nfs_staging_path: /shared/ckpt-staging
```

- Path 2: remove `nfs_staging_path` from both blocks.
- Path 1: also remove both `local_cache_path` entries, and set `write.s3_request_concurrency: 16`. Use it only when the
  share fits in `max_staged_host_bytes`; otherwise the save blocks on S3 (62 s above).
- Set `AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, and create the bucket first.

### Expected times for Snowball 67B

These scale the 3-node rates above to 749 GiB (67B float32 parameters plus Adam). No run has used a state this large.

| | Baseline | Path 3 |
|---|---:|---:|
| NFS commit | | 6 min |
| S3 commit | 25 min | 15 min |
| Restore from NVMe | | 1.5 min |
| Restore from NFS | | 3 min |
| Restore from S3 | 18 min | 13 min |

The run length (2.5T or 10T tokens) changes how many checkpoints are saved, not these times. S3 commits stay near
15 min on more nodes because the subscription cap is the limit.

## Known limits of Path 3

- Resume finds a checkpoint only after its `metadata.json` reaches S3. If a job dies between the NFS and S3 commits, the
  automatic restart uses the previous checkpoint even though the newer one is complete on NFS.
- Nothing deletes checkpoints from `nfs_staging_path`. At 749 GiB each, about 20 saves fill the 15 TB free on
  `/shared`. Delete old directories there until retention is implemented.
- S3 uploads read from the NVMe cache, and a save prunes that cache to `local_cache_keep`. If S3 falls more than one
  save behind, a cached checkpoint can be deleted before its upload finishes. Keep `save_interval` well above the S3
  commit time.

## Vultr S3 behavior

- Vultr rejects the conditional `PUT If-Match` that OCDBT's single manifest uses (`HTTP 412`), and TensorStore retries
  forever. S3 paths default to `manifest_kind="numbered"`.
- botocore 1.36 and later send `aws-chunked` checksums that Vultr returns as a `Content-Encoding`, which TensorStore
  cannot read (`CURL error 61`). The client sets `request_checksum_calculation="when_required"`.
- With one node and one bucket, TensorStore peaked at 4 to 8 concurrent 16 MiB requests (287 MiB/s PUT) and fell to
  176 MiB/s at 64. The botocore uploader peaked at 8 (279 MiB/s) and reached 241 MiB/s at 64. Each point is one
  transfer of about 1 GiB. One repeated point gave 238 and 287 MiB/s, so small differences are noise.

## Earlier runs (2026-12-18)

These runs used a weaker check (a per-shard byte sum, reported by rank 0), rank 0's stall, and NVMe and NFS reads that
could come from page cache. Their step overheads were noise and should be ignored. S3 throughput also differs between
days, so compare rows only within a table.

### 1-Node (8xMI355X) — 23.44 GiB Snowball-67B MoE Layer + Adam State (`host_budget=32 GiB`)

| Mode | Buckets | Stall (s) | Tier 2 NFS Commit | Tier 3 S3 Commit | Tier 1 NVMe Read | Tier 2 NFS Read | Tier 3 Cold S3 Read |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (Marin defaults + numbered) | 1 | 217.59 | — | 261.74 s (`91.7 MiB/s`) | — | — | 98.24 s (`244.3 MiB/s`) |
| **Path 1A**: `path1_ocdbt` (waves + 16 MiB) | 1 | 10.67* | — | 93.94 s (`255.5 MiB/s`) | — | — | 81.19 s (`295.6 MiB/s`) |
| **Path 1B**: `path1_direct` (lock-free zarr3) | 1 | **0.64** | — | 83.38 s (`287.9 MiB/s`) | — | — | 81.24 s (`295.4 MiB/s`) |
| **Path 1C**: `path1_direct_striped` | 4 | **0.66** | — | **38.11 s (`629.8 MiB/s`)** | — | — | **55.71 s (`430.8 MiB/s`)** |
| **Path 2A**: `path2_nvme_s3` | 1 | **0.23** | — | 89.74 s (`267.4 MiB/s`) | **4.69 s (`5.00 GiB/s`)** | — | 81.30 s (`295.2 MiB/s`) |
| **Path 2B**: `path2_nvme_s3_striped` | 4 | **0.25** | — | **40.91 s (`586.6 MiB/s`)** | **4.62 s (`5.07 GiB/s`)** | — | **50.08 s (`479.3 MiB/s`)** |
| **Path 3A**: `path3_nvme_nfs_s3` | 1 | **0.23** | **17.05 s (`1.38 GiB/s`)** | 89.71 s (`267.5 MiB/s`) | **2.39 s (`9.81 GiB/s`)** | **4.74 s (`4.95 GiB/s`)** | 121.32 s (`197.8 MiB/s`) |
| **Path 3B**: `path3_nvme_nfs_s3_striped` | 4 | **0.26** | **18.05 s (`1.30 GiB/s`)** | **34.14 s (`703.0 MiB/s`)** | **2.41 s (`9.73 GiB/s`)** | **5.05 s (`4.64 GiB/s`)** | **55.34 s (`433.6 MiB/s`)** |

*\*First save in a fresh process includes one-time `hipHostMalloc` pinned pool allocation (~10–12 s); subsequent saves reuse the pool in ~0.23–0.65 s.*

### 2-Node (16xMI355X, `replica=2, data=8`) — 23.44 GiB Snowball-67B MoE Layer (`host_budget=32 GiB`)

| Mode | Buckets | Stall (s) | Tier 2 NFS Commit | Tier 3 S3 Commit | Tier 1 NVMe+RCCL Read | Tier 2 NFS Read | Tier 3 Cold S3 Read |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 1 | 90.59 | — | 133.95 s (`179.2 MiB/s`) | — | — | 118.51 s (`202.5 MiB/s`) |
| **Path 1A**: `path1_ocdbt` | 1 | 7.65* | — | 98.64 s (`243.3 MiB/s`) | — | — | 105.83 s (`226.8 MiB/s`) |
| **Path 1B**: `path1_direct` | 1 | **0.60** | — | 91.74 s (`261.6 MiB/s`) | — | — | 106.23 s (`225.9 MiB/s`) |
| **Path 1C**: `path1_direct_striped` | 4 | **0.67** | — | **33.42 s (`718.2 MiB/s`)** | — | — | **53.18 s (`451.3 MiB/s`)** |
| **Path 2A**: `path2_nvme_s3` | 1 | **0.15** | — | 94.58 s (`253.7 MiB/s`) | **2.81 s (`8.34 GiB/s`)** | — | 104.60 s (`229.5 MiB/s`) |
| **Path 2B**: `path2_nvme_s3_striped` | 4 | **0.14** | — | **30.71 s (`781.5 MiB/s`)** | **2.97 s (`7.91 GiB/s`)** | — | **53.98 s (`444.6 MiB/s`)** |
| **Path 3A**: `path3_nvme_nfs_s3` | 1 | **0.15** | **12.97 s (`1.81 GiB/s`)** | 85.53 s (`280.6 MiB/s`) | **1.88 s (`12.50 GiB/s`)** | **7.49 s (`3.13 GiB/s`)** | 100.09 s (`239.8 MiB/s`) |
| **Path 3B**: `path3_nvme_nfs_s3_striped` | 4 | 7.85* | **20.24 s (`1.16 GiB/s`)** | **35.89 s (`668.7 MiB/s`)** | **6.55 s* (`3.58 GiB/s`)** | **6.33 s (`3.70 GiB/s`)** | **67.29 s (`356.7 MiB/s`)** |

### 3-Node (24xMI355X, `replica=3, data=8`) — 70.31 GiB Snowball-67B MoE Overflow (`host_budget=8 GiB`, 15.4 GiB/node NVMe overflow)

| Mode | Buckets | Stall (s) | Tier 2 NFS Commit | Tier 3 S3 Commit | Step Overhead | Tier 1 NVMe+RCCL Read | Tier 2 NFS Read | Tier 3 Cold S3 Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Path 1C**: `path1_direct_striped` | 4 | 99.59 | — | 135.75 s (`530.4 MiB/s`) | n/a | — | — | 133.39 s (`539.8 MiB/s`) |
| **Path 2B**: `path2_nvme_s3_striped` | 4 | **12.98** | — | **82.03 s (`877.8 MiB/s`)** | n/a | **8.52 s (`8.25 GiB/s`)** | — | 130.49 s (`551.8 MiB/s`) |
| **Path 3B**: `path3_nvme_nfs_s3_striped` | 4 | **7.44** | **35.80 s (`1.96 GiB/s`)** | **78.96 s (`911.9 MiB/s`)** | n/a | **5.61 s (`12.53 GiB/s`)** | **18.55 s (`3.79 GiB/s`)** | **129.24 s (`557.1 MiB/s`)** |
