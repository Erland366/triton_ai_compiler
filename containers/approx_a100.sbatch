#!/usr/bin/env bash
#SBATCH --job-name=approx-probe
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/approx_a100_%j.out
# Bits returned by A100's approximate FP32 instructions, for every input (probes/approx_instructions.py).
# Same requirements as probe_a100.sbatch: the image from check_a100.sbatch and a clean checkout with
# submodules. Writes captures/approx_a100_<job>/, complete only once it holds report.json, then
# SHA256SUMS for checking a copy. Submit from the repository root:
#
#   mkdir -p logs && sbatch containers/approx_a100.sbatch
set -euo pipefail
export PATH=/nfs-stor/qirong.ho/erland/uv/tool-bin:$PATH  # gpu-run and gpu-build on CIAI
cd "${SLURM_SUBMIT_DIR:?error: submit this with sbatch}"
out="captures/approx_a100_$SLURM_JOB_ID"
gpu-run --clean --gpu 0 --log "approx_a100_$SLURM_JOB_ID" --image triton-cu126 -- \
  python -m probes.approx_instructions --out "$out"
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
