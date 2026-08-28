#!/bin/bash
# Run one task without Slurm:
#   bash run_one_graphdit_task.sh 1

set -eo pipefail

# Portable repository paths. Submit from the repository root, or export
# REPO_ROOT explicitly before calling sbatch.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/common_env.sh"
cd "$CORE_ROOT"
set +u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_ID_RAW="${1:-}"
if [ -z "$TASK_ID_RAW" ]; then
    echo "Usage: bash run_one_graphdit_task.sh <1-100>" >&2
    exit 2
fi

TASK_ID="$(printf "%03d" "$TASK_ID_RAW")"
TASK_DIR="${TASKS_DIR:-$SCRIPT_DIR/tasks}/task_${TASK_ID}"
if [ ! -d "$TASK_DIR" ]; then
    echo "Task directory does not exist: $TASK_DIR" >&2
    exit 2
fi

export GAUSS_SCRDIR="${GAUSS_SCRDIR:-${GAUSS_SCRDIR_BASE:-$SCRIPT_DIR/scratch}/manual_${TASK_ID}}"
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
        source "$GAUSS_EXEDIR/bsd/g16.profile" || true
    fi
fi

if ! command -v g16 >/dev/null 2>&1; then
    echo "g16 executable not found. Set GAUSSIAN_MODULE, G16ROOT, GAUSS_EXEDIR, or PATH." >&2
    exit 127
fi

cd "$TASK_DIR"
g16 gaussian.gjf
