#!/usr/bin/env bash
# Run a command inside the agent container on one MI210:
#
#   containers/agent_mi210.sh RUN_DIR LOGIN_DIR COMMAND [ARGS...]
#
# Same as: TAIC_RUN_DIR=RUN_DIR TAIC_LOGIN_DIR=LOGIN_DIR gpu-run --gpu $HIP_VISIBLE_DEVICES --log NAME --image agent-rocm --
# COMMAND..., with NAME = agent_<RUN_DIR's name> (the log is logs/NAME_<UTC time>.log). The sandbox (read-only repository at /repo, RUN_DIR at
# /runs, LOGIN_DIR at /login, --containall, --rocm, proxies passed in) is set in containers/run.conf; the log
# (logs/NAME_<UTC time>.log) records the commit, dirty flag, image SHA-256, GPU and Slurm job. Network access is not limited:
# Apptainer cannot do that here without root, so the agent itself has no shell tool.
# HIP_VISIBLE_DEVICES must name the one GPU to use.
set -euo pipefail
[[ $# -ge 3 ]] || { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ "${HIP_VISIBLE_DEVICES:-}" =~ ^[0-9]+$ ]] || { echo "error: set HIP_VISIBLE_DEVICES to one GPU index" >&2; exit 1; }
repo="$(cd "$(dirname "$0")/.." && pwd)"
run_dir=$(realpath -m "$1") login_dir=$(realpath -m "$2"); shift 2
export TAIC_RUN_DIR="$run_dir" TAIC_LOGIN_DIR="$login_dir"
cd "$repo"  # gpu-run takes the project from the current folder's git root
exec gpu-run --gpu "$HIP_VISIBLE_DEVICES" --log "agent_$(basename "$run_dir")" --image agent-rocm -- "$@"
