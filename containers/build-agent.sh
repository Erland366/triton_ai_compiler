#!/usr/bin/env bash
# Build the agent image for MI210 with Apptainer:
#
#   containers/build-agent.sh [--force]
#
# Same as gpu-build agent-rocm (gpu-pool's image builder; settings in containers/run.conf): writes
# containers/agent-rocm.sif, its .sha256, and agent-rocm.frozen.txt (commit the last one); temporary files in RAM
# (/dev/shm). An existing image is replaced only with --force.
set -euo pipefail
cd "$(dirname "$0")/.." && exec gpu-build "$@" agent-rocm
