#!/usr/bin/env bash
#SBATCH --job-name=bf16-check
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/check_a100_%j.out
# Sanity and repeat check of the BF16 kernels on one A100, building the image if needed (gpu-build).
# Memory and CPUs are explicit because this cluster's default is about 2 GB and 2 CPUs. The run goes through
# gpu-run (settings in containers/run.conf): only the job's GPU, no host $HOME or /tmp, and a log
# logs/check_a100_<job>_<UTC time>.log with the node, GPU name/UUID/driver, image SHA-256, commit and dirty flag.
# Submit from the repository root:
#
#   mkdir -p logs && sbatch containers/check_a100.sbatch
set -euo pipefail
export PATH=/nfs-stor/qirong.ho/erland/uv/tool-bin:$PATH  # gpu-run and gpu-build on CIAI
cd "${SLURM_SUBMIT_DIR:?error: submit this with sbatch}"
[[ -f containers/triton-cu126.sif ]] || gpu-build triton-cu126
gpu-run --gpu 0 --log "check_a100_$SLURM_JOB_ID" --image triton-cu126 -- python amd/check_bf16_kernels.py --repeats 20
