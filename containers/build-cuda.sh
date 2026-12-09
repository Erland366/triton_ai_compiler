#!/usr/bin/env bash
# Build the CUDA image with Singularity:
#
#   containers/build-cuda.sh CUDA_TAG [--force]
#
# CUDA_TAG is the PyTorch wheel index the node's driver supports (cu126 on driver 570). Same as
# tools/build.sh triton-CUDA_TAG (gpu-pool's image builder; settings in containers/run.conf): writes
# triton-CUDA_TAG.sif, its .sha256, and triton-CUDA_TAG.frozen.txt (commit the last one); temporary files in RAM
# (/dev/shm); an interrupted build never leaves a file check_a100.sbatch would take for a finished image. An existing
# image is replaced only with --force.
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ "$1" =~ ^cu[0-9]+$ ]] || { echo "error: CUDA_TAG must look like cu126, got '$1'" >&2; exit 1; }
# RUN_VENDOR: an NVIDIA image, also when built on a login node without a GPU.
RUN_VENDOR=nvidia exec "$(cd "$(dirname "$0")/.." && pwd)/tools/build.sh" "${@:2}" "triton-$1"
