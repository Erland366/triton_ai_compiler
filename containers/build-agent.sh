#!/usr/bin/env bash
# Build the agent image for MI210 with Apptainer:
#
#   containers/build-agent.sh [--force]
#
# Same as tools/build.sh agent-rocm (gpu-pool's image builder; settings in containers/run.conf): writes
# containers/agent-rocm.sif, its .sha256, and agent-rocm.frozen.txt (commit the last one); temporary files in RAM
# (/dev/shm). An existing image is replaced only with --force.
set -euo pipefail
exec "$(cd "$(dirname "$0")/.." && pwd)/tools/build.sh" "$@" agent-rocm
