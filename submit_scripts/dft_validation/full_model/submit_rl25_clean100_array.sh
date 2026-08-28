#!/bin/bash
# Submit rl25 clean neutral singlet top100 Gaussian validation:
#   sbatch submit_rl25_clean100_array.sh

#SBATCH --job-name=rl25clean_g16
#SBATCH --account=users
#SBATCH --partition=cu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --array=1-100%5
#SBATCH --error=slurm-%A_%a.err
#SBATCH --output=slurm-%A_%a.out

set -eo pipefail

# Portable repository paths. Submit from the repository root, or export
# REPO_ROOT explicitly before calling sbatch.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/common_env.sh"
cd "$CORE_ROOT"
set +u

CALC_DIR="$DFT_ROOT/rl25_gaussian_top100_clean_neutral_singlet"
mkdir -p "$CALC_DIR/logs" "$CALC_DIR/scratch"

TASK_ID="$(printf "%03d" "${SLURM_ARRAY_TASK_ID}")"
TASK_DIR="$CALC_DIR/task_${TASK_ID}"
if [ ! -d "$TASK_DIR" ]; then
    echo "Task directory does not exist: $TASK_DIR" >&2
    exit 2
fi

cd "$TASK_DIR"

export g16root="${GAUSSIAN_ROOT:?Set GAUSSIAN_ROOT to the Gaussian installation root}"
export GAUSS_EXEDIR="$g16root/g16"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$GAUSS_EXEDIR"
export PATH="$GAUSS_EXEDIR:$PATH"
export GAUSS_SCRDIR="$CALC_DIR/scratch/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${SLURM_ARRAY_TASK_ID:-0}"

mkdir -p "$GAUSS_SCRDIR"
set +e
source "$GAUSS_EXEDIR/bsd/g16.profile"
profile_status=$?
set -e

if [ "$profile_status" -ne 0 ]; then
    echo "Warning: g16.profile returned $profile_status; continuing after environment check" >&2
fi

FILENAME=gaussian.gjf
if [ ! -e "$FILENAME" ]; then
    echo "$FILENAME does not exist, g16 cannot run" >&2
    exit 1
fi

if ! command -v g16 >/dev/null 2>&1; then
    echo "g16 executable not found after loading Gaussian environment" >&2
    exit 127
fi

echo "[$(date '+%F %T')] Starting RL25 clean top100 Gaussian array task: array_job=${SLURM_ARRAY_JOB_ID:-manual} task=${SLURM_ARRAY_TASK_ID:-manual} host=$(hostname) cwd=$PWD"
set +e
g16 "$FILENAME"
g16_status=$?
set -e
echo "[$(date '+%F %T')] RL25 clean top100 Gaussian task finished with exit status $g16_status"

if [ "$g16_status" -eq 0 ]; then
    rmdir "$GAUSS_SCRDIR" 2>/dev/null || true
fi

exit "$g16_status"
