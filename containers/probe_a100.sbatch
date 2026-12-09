#!/usr/bin/env bash
#SBATCH --job-name=subnormal-probe
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/probe_a100_%j.out
# Subnormal handling of A100's matrix and FMA paths (probes/subnormal.py). It needs the image from
# check_a100.sbatch and a clean checkout (tools/run.sh --clean refuses otherwise). Log:
# logs/probe_a100_<job>_<UTC time>.log (node, GPU name/UUID/driver, image SHA-256, commit). Submit from the repository root:
#
#   mkdir -p logs && sbatch containers/probe_a100.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?error: submit this with sbatch}"
tools/run.sh --clean --gpu 0 --log "probe_a100_$SLURM_JOB_ID" --image triton-cu126 -- \
  python -m probes.subnormal --out "logs/subnormal_a100_$SLURM_JOB_ID.json"
