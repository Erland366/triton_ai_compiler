#!/usr/bin/env bash
#SBATCH --job-name=gym-capture
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/capture_gym_a100_%j.out
# Capture the PTX Gym kernels' output bits on one A100 (ptx_gym/capture/gym.py). It needs the image from
# check_a100.sbatch and a clean checkout, and writes captures/a100-gym-<job>/. Submit from the repository root:
#
#   mkdir -p logs && sbatch containers/capture_gym_a100.sbatch [--kernels NAME ...]
set -euo pipefail
export PATH=/nfs-stor/qirong.ho/erland/uv/tool-bin:$PATH  # gpu-run and gpu-build on CIAI
cd "${SLURM_SUBMIT_DIR:?error: submit this with sbatch}"
mkdir -p captures
gpu-run --clean --gpu 0 --log "capture_gym_a100_$SLURM_JOB_ID" --image triton-cu126 -- \
  python -m ptx_gym.capture.gym --name "a100-gym-$SLURM_JOB_ID" --out captures "$@"
cp containers/triton-cu126.sif.sha256 "captures/a100-gym-$SLURM_JOB_ID/image.sha256"
du -sh "captures/a100-gym-$SLURM_JOB_ID"
