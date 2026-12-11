#!/bin/bash
# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

# Runs one process of a benchmark script per node under srun, each driving its node's GPUs:
#   srun -N2 --ntasks-per-node=1 --gres=gpu:8 --exclusive -t 60 ./run_on_nodes.sh bench_train_real.py ...
# PYTHON names the interpreter of a ROCm or CUDA JAX environment with levanter installed.
# BENCH_SUBNET is the prefix of the addresses the nodes reach each other on.
set -o pipefail
ulimit -c 0
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
script=$1
shift
subnet="${BENCH_SUBNET:-10.2.}"
iface=$(ip -4 -o addr show | awk -v net="$subnet" 'index($4, net) == 1 {print $2; exit}')
export NCCL_SOCKET_IFNAME="$iface"
export GLOO_SOCKET_IFNAME="$iface"
first=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -1)
coord_ip=$(awk -v host="$first" -v net="$subnet" 'index($1, net) == 1 && $2 == host {print $1; exit}' /etc/hosts)
export JAX_COORDINATOR_ADDRESS="${coord_ip}:${BENCH_PORT:-12377}"
export PYTHONUNBUFFERED=1
# Command buffers (HIP graphs) corrupt memory on ROCm; see experiments/amd/hpcfund/run_gpu.sh.
export XLA_FLAGS="--xla_gpu_enable_command_buffer= ${XLA_FLAGS:-}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
cd "$(dirname "$0")"
"${PYTHON:-python}" -u "$script" "$@" 2>&1 | grep --line-buffered -v -E "rocm_pcie_bandwidth|rocm_executor"
exit "${PIPESTATUS[0]}"
