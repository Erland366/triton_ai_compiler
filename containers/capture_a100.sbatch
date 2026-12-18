#!/usr/bin/env bash
#SBATCH --job-name=bf16-capture
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/capture_a100_%j.out
# Reference capture of the BF16 kernels on one A100 (capture/run.py). It needs the image from check_a100.sbatch
# and a clean checkout (gpu-run --clean refuses otherwise), and writes captures/a100-ref-<job>/ plus
# logs/capture_a100_<job>_<UTC time>.log (node, GPU name/UUID/driver, image SHA-256, commit). Submit from the repository root.
# Extra arguments go to capture/run.py, for example --kernels to capture only some kernels:
#
#   mkdir -p logs && sbatch containers/capture_a100.sbatch
#   sbatch containers/capture_a100.sbatch --kernels MatrixMultiplicationBF16OutputBF16K1024 MatrixMultiplicationBF16OutputFloat32K1024
set -euo pipefail
export PATH=/nfs-stor/qirong.ho/erland/uv/tool-bin:$PATH  # gpu-run and gpu-build on CIAI
cd "${SLURM_SUBMIT_DIR:?error: submit this with sbatch}"
mkdir -p captures
gpu-run --clean --gpu 0 --log "capture_a100_$SLURM_JOB_ID" --image triton-cu126 -- \
  python -m ptx_gym.capture.run --name "a100-ref-$SLURM_JOB_ID" --out captures "$@"
cp containers/triton-cu126.sif.sha256 "captures/a100-ref-$SLURM_JOB_ID/image.sha256"
du -sh "captures/a100-ref-$SLURM_JOB_ID"
