# Vultr S3 Multi-Tier Checkpointing Benchmarks (Snowball 67B MoE on 8xMI355X)

Benchmarks on the MI355X Slurm cluster (`8x AMD Instinct MI355X`, 256 CPUs, 3 TB RAM, `/scratch` 56 TB local NVMe LVM per node, `/shared` 32 TB NFSv4.1 cluster-wide) targeting Vultr S3 Chicago Performance tier (`https://chi3.vultrobjects.com`, subscription cap ~4,000 ops/s and ~1 GB/s).

## Root-Cause Findings on Unmodified Marin S3

1. **Infinite hang on Vultr S3 (Ceph RGW)**: Ceph RGW rejects conditional `PUT If-Match` on `manifest.ocdbt` with `HTTP/2 412 Precondition Failed`, causing TensorStore OCDBT (`manifest_kind="single"`) to retry forever until hitting `HTTP/2 429`. Defaulting S3 OCDBT to `manifest_kind="numbered"` (`PUT If-None-Match: *`) fixes the hang while preserving atomic multi-node safety.
2. **3x write slowdown from per-chunk manifest commits + 512 MiB chunks**: With `manifest_kind="numbered"` alone, unmodified Marin writes at **91.7 MiB/s (1-node)** / **179.2 MiB/s (2-node)** because `use_waves` was gated on `file_io_locking == "lockfile"` (never S3), causing sequential manifest commits per chunk, and 512 MiB chunks hit Vultr's large-object throttle (~195 MiB/s vs ~295 MiB/s at 16 MiB).
3. **Read collapse at `request_concurrency=128`**: Vultr S3 peaks at `conc=4..16` per bucket (~295 MiB/s) and drops 39% at `conc=64..128` (~176 MiB/s) due to HTTP/2 connection congestion.
4. **Ceph RGW + botocore >= 1.36 `aws-chunked` bug**: Default `request_checksum_calculation="when_supported"` causes Ceph RGW to store `Content-Encoding: aws-chunked`, failing TensorStore libcurl GETs with `CURL error 61`. Setting `request_checksum_calculation="when_required"` fixes it cleanly.
5. **Per-bucket vs subscription bandwidth**: A single Vultr bucket caps at ~295–300 MiB/s (~310 MB/s) regardless of node count (1–4 nodes). Striping `direct` zarr3 arrays across 4 buckets (LPT byte-balanced in `manifest.json`) with virtual-hosted per-bucket clients unlocks up to **911.9 MiB/s (956.2 MB/s — 95.6% of Vultr's 1 GB/s subscription cap)**.

## Raw Vultr S3 Sweet Spots (`bench_s3_raw.py`)

- **Object / chunk size**: **16 MiB** sustained peak (`326.2 MiB/s PUT`, `296.7 MiB/s GET`); 64 KiB hits the 4,000 ops/s cap (`4,192 ops/s`); >= 64 MiB degrades ~35–40% to `186–198 MiB/s`.
- **Concurrency per bucket**: **4–16** (`287–289 MiB/s`); 64–128 collapses to `176 MiB/s`.
- **Multipart (512 MiB objects)**: `part=8 MiB, thr=16` PUT `298.9 MiB/s`; `part=16 MiB, thr=16` GET `314.6 MiB/s`.
- **Multi-bucket scaling**: 1 bucket `286/290 MiB/s` -> 2 buckets `417/398 MiB/s` -> 4 buckets `565/704 MiB/s` (1 node); 3 nodes x 1 bucket/node `675/682 MiB/s`.

## End-to-End GPU Benchmarks (`bench_s3_tiers.py`)

All runs verify **100% bitwise exact** uint8 checksums across every restored tier (`read_tier{1,2,3}_ok = true`).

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
| **Path 1C**: `path1_direct_striped` | 4 | 99.59 | — | 135.75 s (`530.4 MiB/s`) | +19.1% | — | — | 133.39 s (`539.8 MiB/s`) |
| **Path 2B**: `path2_nvme_s3_striped` | 4 | **12.98** | — | **82.03 s (`877.8 MiB/s`)** | +15.6% | **8.52 s (`8.25 GiB/s`)** | — | 130.49 s (`551.8 MiB/s`) |
| **Path 3B**: `path3_nvme_nfs_s3_striped` | 4 | **7.44** | **35.80 s (`1.96 GiB/s`)** | **78.96 s (`911.9 MiB/s`)** | **+3.0%** | **5.61 s (`12.53 GiB/s`)** | **18.55 s (`3.79 GiB/s`)** | **129.24 s (`557.1 MiB/s`)** |

## Snowball 67B MoE Production Projections (750 GiB Full State: f32 params + Adam m/v)

Projected from measured sustained throughputs for 2.5T and 10T token training runs on 8xMI355X nodes:

- **Baseline Marin S3** (`92–179 MiB/s`): **71–139 min** per checkpoint write (with 35–115 min training stall!), **52–63 min** cold restore. Unusable for 15–30 min checkpoint intervals.
- **Path 1 (Memory -> S3, 4-bucket striped, 16+ nodes -> <=47 GiB/node fits in 3 TB RAM)**: **~1–2 s stall**, **~14–17 min** S3 commit (`718–912 MiB/s`), **~22–28 min** cold S3 restore (`450–557 MiB/s`).
- **Path 2 (Memory -> Local NVMe -> S3, 4-bucket striped)**: **~1–15 s stall** (even on 1–4 nodes where share overflows host budget), **~14 min** S3 commit (`878 MiB/s`), **~1.0–1.5 min warm same-node restart** (`8.3–12.5 GiB/s` via sharded NVMe + RCCL!), **~23 min** cold S3 restore.
- **Path 3 (Memory -> Local NVMe -> `/shared` NFS -> Decoupled S3, 4-bucket striped) — RECOMMENDED FOR 2.5T & 10T RUNS**:
  - **Training stall**: **~1–8 s** (nearly zero GPU downtime!).
  - **Cluster-wide durable Tier 2 (`/shared` NFS) commit**: **~6.4 min** (`2.0 GiB/s`) — safely supports **15–30 min rolling checkpoint intervals** without ever backpressuring training on S3!
  - **Cloud-durable Tier 3 (Vultr S3) archival**: **~14.0 min** (`912 MiB/s` = **95.6% of Vultr's 1 GB/s subscription cap**) completely overlapped in the background!
  - **Restart latency**: **~60 s** from Local NVMe (`12.5 GiB/s`), **~3.3 min** from `/shared` NFS (`3.8 GiB/s` on node replacement), **~23 min** cold disaster recovery from Vultr S3 (`557 MiB/s`)!
