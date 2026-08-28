#!/bin/bash
# Submit from this package directory:
#   sbatch submit_graphdit_top100_array.sh
#
# Cluster-specific knobs:
#   GAUSSIAN_MODULE=g16 sbatch submit_graphdit_top100_array.sh
#   G16ROOT=/path/to/gaussian sbatch submit_graphdit_top100_array.sh
#   GAUSS_EXEDIR=/path/to/g16 sbatch submit_graphdit_top100_array.sh

#SBATCH --job-name=graphdit_top100_g16
#SBATCH --account=users
#SBATCH --partition=cu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --array=1-100%5
#SBATCH --error=slurm-%j.err
#SBATCH --output=slurm-%j.out

set -eo pipefail

# Portable repository paths. Submit from the repository root, or export
# REPO_ROOT explicitly before calling sbatch.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/common_env.sh"
cd "$CORE_ROOT"
set +u

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$SCRIPT_DIR"

mkdir -p logs scratch

TASK_ID_RAW="${SLURM_ARRAY_TASK_ID:-${1:-}}"
if [ -z "$TASK_ID_RAW" ]; then
    echo "No task id found. Use sbatch array or run: bash submit_graphdit_top100_array.sh <1-100>" >&2
    exit 2
fi

TASK_ID="$(printf "%03d" "$TASK_ID_RAW")"
TASK_DIR="${TASKS_DIR:-$SCRIPT_DIR/tasks}/task_${TASK_ID}"

if [ ! -d "$TASK_DIR" ]; then
    echo "Task directory does not exist: $TASK_DIR" >&2
    exit 2
fi

export GAUSS_SCRDIR="${GAUSS_SCRDIR:-${GAUSS_SCRDIR_BASE:-$SCRIPT_DIR/scratch}/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-manual}}_${TASK_ID}}"
mkdir -p "$GAUSS_SCRDIR"

if [ -n "${GAUSSIAN_MODULE:-}" ] && command -v module >/dev/null 2>&1; then
    module load "$GAUSSIAN_MODULE"
fi

if ! command -v g16 >/dev/null 2>&1; then
    export g16root="${GAUSSIAN_ROOT:?Set GAUSSIAN_ROOT to the Gaussian installation root}"
    export GAUSS_EXEDIR="${GAUSS_EXEDIR:-$g16root/g16}"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$GAUSS_EXEDIR"
    export PATH="$GAUSS_EXEDIR:$PATH"
    if [ -r "$GAUSS_EXEDIR/bsd/g16.profile" ]; then
        set +e
        source "$GAUSS_EXEDIR/bsd/g16.profile"
        profile_status=$?
        set -e
        if [ "$profile_status" -ne 0 ]; then
            echo "Warning: g16.profile returned $profile_status; continuing" >&2
        fi
    fi
fi

if ! command -v g16 >/dev/null 2>&1; then
    echo "g16 executable not found. Set GAUSSIAN_MODULE, G16ROOT, GAUSS_EXEDIR, or PATH." >&2
    exit 127
fi

cd "$TASK_DIR"

FILENAME=gaussian.gjf
if [ ! -f "$FILENAME" ]; then
    echo "$FILENAME does not exist in $TASK_DIR" >&2
    exit 1
fi

echo "[$(date '+%F %T')] Starting Gaussian task $TASK_ID on host $(hostname), cwd=$PWD"
set +e
g16 "$FILENAME"
g16_status=$?
set -e
echo "[$(date '+%F %T')] Gaussian task $TASK_ID finished with exit status $g16_status"

if [ "$g16_status" -eq 0 ]; then
    rmdir "$GAUSS_SCRDIR" 2>/dev/null || true
fi

exit "$g16_status"
