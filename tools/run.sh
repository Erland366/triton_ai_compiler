#!/bin/bash
# run.sh: run one command inside one of the project's Apptainer/Singularity images, on one GPU, the same way on AMD
# and NVIDIA nodes, with a log that is never overwritten and the run's provenance in it.
#
#   tools/run.sh --gpu N --log NAME IMAGE COMMAND [ARGS...]
#   tools/run.sh --print ...        print the container command instead of running it (no log written)
#
# Run from anywhere inside the project (its git root is the project). IMAGE names IMAGE_DIR/IMAGE<suffix>.sif;
# the suffix is IMAGE_SUFFIX_AMD or IMAGE_SUFFIX_NVIDIA from the project's settings. What it does:
#   - vendor: AMD if /dev/kfd exists, NVIDIA if nvidia-smi works (RUN_VENDOR=amd|nvidia overrides);
#   - GPU: AMD: N is the node's GPU index, passed as HIP_VISIBLE_DEVICES=N. NVIDIA: N indexes the allocation's
#     CUDA_VISIBLE_DEVICES; that entry is resolved to its UUID with nvidia-smi and passed as CUDA_VISIBLE_DEVICES;
#   - clean environment (--cleanenv): only the variables below and the project's ENV list reach the command;
#     HF_HUB_OFFLINE=1 unless the project sets ENV itself;
#   - Slurm, per vendor (SLURM_MODE_AMD / SLURM_MODE_NVIDIA):
#       wrap     inside the allocation already ($SLURM_JOB_ID set): run directly; otherwise run as a step of it,
#                srun --jobid=J --overlap -n1, where J is $RUN_JOBID (or the project's JOBID_VAR), else the job
#                this process belongs to (an ssh session into a node where you hold a job is adopted into it:
#                /proc/self/cgroup names job_J); refuses if those disagree or none is found;
#       require  must be inside the allocation ($SLURM_JOB_ID set);
#       none     no Slurm handling;
#   - private HOME and /tmp per run (PRIVATE_TMP_AMD / PRIVATE_TMP_NVIDIA=1): a folder under LOG_DIR, removed after;
#   - log LOG_DIR/NAME.log, refused if it exists; first line: date, host, vendor, gpu, device, image, image SHA-256,
#     git commit, dirty flag, Slurm job; second line: the full command. The image's SHA-256 is read from
#     IMAGE.sif.sha256, computed and written once if missing or older than the image;
#   - the commit and dirty flag also reach the command as ${GIT_ENV_PREFIX}_GIT_COMMIT / _GIT_DIRTY.
# Project settings: containers/run.conf (bash, committed), sourced with REPO, IMAGE and VENDOR set. It may set
#   IMAGE_DIR (containers) LOG_DIR (logs) IMAGE_SUFFIX_AMD ("") IMAGE_SUFFIX_NVIDIA ("") RUNTIME (auto)
#   ROCM (0: never --rocm) SLURM_MODE_AMD (wrap) SLURM_MODE_NVIDIA (require) PRIVATE_TMP_AMD (0)
#   PRIVATE_TMP_NVIDIA (1) GIT_ENV_PREFIX (RUN) JOBID_VAR ("") ENV=(K=V ...) BINDS=(SRC[:DST] ...)
#   EXTRA_FLAGS=(...) CONTAINER_PWD (REPO: the folder the command starts in, inside the container) and a function
#   pre_run that may change any of these and add to CLEANUP (paths removed after the run).
set -euo pipefail

gpu="" log="" print=0
while (( $# )); do
  case $1 in
    --gpu) gpu=${2:-}; shift 2 ;;
    --log) log=${2:-}; shift 2 ;;
    --print) print=1; shift ;;
    -h|--help) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 0 ;;
    *) break ;;
  esac
done
die() { echo "error: $*" >&2; exit 1; }
[[ $# -ge 2 && -n $gpu && -n $log ]] || { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 2; }
[[ $gpu =~ ^[0-9]+$ ]] || die "--gpu must be one GPU index"
[[ $log =~ ^[A-Za-z0-9._+-]+$ ]] || die "--log NAME must be letters, digits, . _ + -"
IMAGE=$1; shift

REPO=$(git rev-parse --show-toplevel 2>/dev/null) || die "not inside a git checkout"
if [[ -n ${RUN_VENDOR:-} ]]; then VENDOR=$RUN_VENDOR
elif [[ -e /dev/kfd ]]; then VENDOR=amd
elif nvidia-smi -L > /dev/null 2>&1; then VENDOR=nvidia
else die "no AMD (/dev/kfd) or NVIDIA (nvidia-smi) GPU on $(hostname -s); set RUN_VENDOR to override"; fi

IMAGE_DIR=containers LOG_DIR=logs IMAGE_SUFFIX_AMD="" IMAGE_SUFFIX_NVIDIA="" RUNTIME=auto ROCM=0
SLURM_MODE_AMD=wrap SLURM_MODE_NVIDIA=require PRIVATE_TMP_AMD=0 PRIVATE_TMP_NVIDIA=1 GIT_ENV_PREFIX=RUN JOBID_VAR=""
ENV=(HF_HUB_OFFLINE=1) BINDS=() EXTRA_FLAGS=() CLEANUP=() CONTAINER_PWD=""
pre_run() { :; }
conf="$REPO/containers/run.conf"
[[ -f $conf ]] && source "$conf"
[[ $IMAGE_DIR == /* ]] || IMAGE_DIR="$REPO/$IMAGE_DIR"
[[ $LOG_DIR == /* ]] || LOG_DIR="$REPO/$LOG_DIR"

if [[ $VENDOR == amd ]]; then suffix=$IMAGE_SUFFIX_AMD slurm=$SLURM_MODE_AMD private=$PRIVATE_TMP_AMD
else suffix=$IMAGE_SUFFIX_NVIDIA slurm=$SLURM_MODE_NVIDIA private=$PRIVATE_TMP_NVIDIA; fi
sif="$IMAGE_DIR/$IMAGE$suffix.sif"
[[ -f $sif ]] || die "$sif not found"
if [[ $RUNTIME == auto ]]; then
  if command -v apptainer > /dev/null; then RUNTIME=apptainer
  elif command -v singularity > /dev/null; then RUNTIME=singularity
  else die "neither apptainer nor singularity found"; fi
fi

# GPU
if [[ $VENDOR == amd ]]; then
  device=$gpu; gpu_env=(HIP_VISIBLE_DEVICES=$gpu)
else
  [[ -n ${CUDA_VISIBLE_DEVICES:-} ]] || die "CUDA_VISIBLE_DEVICES is not set; export this allocation's GPUs"
  IFS=, read -r -a visible <<< "$CUDA_VISIBLE_DEVICES"
  (( gpu < ${#visible[@]} )) || die "--gpu $gpu but the allocation has ${#visible[@]} GPU(s): $CUDA_VISIBLE_DEVICES"
  entry=${visible[$gpu]}
  device=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | tr -d ' ' \
    | awk -F, -v e="$entry" '$1 == e || $2 == e {print $2}')
  [[ $device == GPU-* ]] || die "no GPU with index or UUID '$entry' in nvidia-smi"
  gpu_env=(CUDA_VISIBLE_DEVICES=$device)
fi

# Slurm
job=${SLURM_JOB_ID:-} wrap=()
case $slurm in
  none) ;;
  require) [[ -n $job ]] || die "not inside a Slurm allocation (\$SLURM_JOB_ID unset); run on the allocated node" ;;
  wrap)
    if [[ -z $job ]]; then
      named=${RUN_JOBID:-}; [[ -z $named && -n $JOBID_VAR ]] && named=${!JOBID_VAR:-}
      adopted=$(grep -o 'job_[0-9]*' "${RUN_CGROUP_FILE:-/proc/self/cgroup}" 2>/dev/null | head -1 | cut -d_ -f2 || true)
      if [[ -n $named && -n $adopted && $named != "$adopted" ]]; then
        die "job $named was named, but this process belongs to job $adopted; unset one"
      fi
      job=${named:-$adopted}
      [[ -n $job ]] || die "no Slurm job: not inside one, none named (RUN_JOBID${JOBID_VAR:+ or $JOBID_VAR}), none in /proc/self/cgroup"
      wrap=(srun --jobid="$job" --overlap -n1)
    fi ;;
  *) die "SLURM_MODE must be wrap, require or none, got '$slurm'" ;;
esac

# Provenance
commit=$(git -C "$REPO" rev-parse HEAD)
dirty=0; [[ -n $(git -C "$REPO" status --porcelain --untracked-files=no) ]] && dirty=1
(( dirty )) && echo "warning: uncommitted changes; the run records ${GIT_ENV_PREFIX}_GIT_DIRTY=1" >&2
if [[ ! -f $sif.sha256 || $sif -nt $sif.sha256 ]]; then
  (( print )) || { echo "computing the SHA-256 of $sif (once; cached in $sif.sha256)" >&2
                   (cd "$(dirname "$sif")" && sha256sum "$(basename "$sif")") > "$sif.sha256.tmp.$$" && mv -f "$sif.sha256.tmp.$$" "$sif.sha256"; }
fi
image_sha256=$( [[ -f $sif.sha256 ]] && cut -d' ' -f1 "$sif.sha256" || echo unknown)

mkdir -p "$LOG_DIR"
logfile="$LOG_DIR/$log.log"
(( print )) || [[ ! -e $logfile ]] || die "$logfile exists; choose another --log name"
cleanup() { local p; for p in "${CLEANUP[@]}"; do rm -rf "$p"; done; }
trap cleanup EXIT
home_flags=()
if (( private )) && (( ! print )); then
  run_tmp=$(mktemp -d "$LOG_DIR/.run-tmp.XXXXXX"); CLEANUP+=("$run_tmp")
  home_flags=(--no-mount tmp,cwd --home "$run_tmp" --bind "$run_tmp:/tmp")
elif (( private )); then
  home_flags=(--no-mount tmp,cwd --home LOG_DIR/.run-tmp.X --bind LOG_DIR/.run-tmp.X:/tmp)
fi
pre_run
flags=(--cleanenv)
[[ $VENDOR == nvidia ]] && flags=(--nv --cleanenv)
(( ROCM )) && [[ $VENDOR == amd ]] && flags+=(--rocm)
flags+=("${home_flags[@]}" "${EXTRA_FLAGS[@]}")
for b in "${BINDS[@]}"; do flags+=(--bind "$b"); done
envs=()
for e in "${gpu_env[@]}" "${ENV[@]}" "${GIT_ENV_PREFIX}_GIT_COMMIT=$commit" "${GIT_ENV_PREFIX}_GIT_DIRTY=$dirty"; do
  envs+=(--env "$e")
done
cmd=("${wrap[@]}" "$RUNTIME" exec "${flags[@]}" "${envs[@]}" --pwd "${CONTAINER_PWD:-$REPO}" "$sif" "$@")

if (( print )); then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
{ echo "# $(date -Is) host=$(hostname -s) vendor=$VENDOR gpu=$gpu device=$device image=$IMAGE image_sha256=$image_sha256 commit=$commit dirty=$dirty job=${job:-none}"
  printf '# %q ' "${cmd[@]}"; echo; } > "$logfile"
set +e
"${cmd[@]}" 2>&1 | tee -a "$logfile"
code=${PIPESTATUS[0]}
exit "$code"
