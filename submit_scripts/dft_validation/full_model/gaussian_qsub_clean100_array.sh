#!/bin/bash
# PBS/qsub script for one RL25 clean top100 Gaussian task.
#
# Submit one task manually:
#   qsub -v TASK_ID=5 gaussian_qsub_clean100_array.sh
#
# Submit all tasks with:
#   bash submit_rl25_clean100_individual_qsub.sh

#PBS -N rl25clean
#PBS -l nodes=1:ppn=32
#PBS -q batch
#PBS -V
#PBS -S /bin/bash

set -eo pipefail
set +u

SCRIPT_DIR="${PBS_O_WORKDIR:-$(pwd)}"
cd "$SCRIPT_DIR"
mkdir -p logs scratch

TASK_ID_RAW="${PBS_ARRAY_INDEX:-${PBS_ARRAYID:-${TASK_ID:-}}}"
if [ -z "$TASK_ID_RAW" ]; then
    echo "No PBS task id found. Use qsub -v TASK_ID=<clean_rank>." >&2
    exit 2
fi

TASK_ID="$(printf "%03d" "$TASK_ID_RAW")"
TASK_DIR="$SCRIPT_DIR/tasks/task_${TASK_ID}"
if [ ! -d "$TASK_DIR" ]; then
    echo "Task directory does not exist: $TASK_DIR" >&2
    exit 2
fi

exec >"$SCRIPT_DIR/logs/${PBS_JOBID:-manual}_${TASK_ID}.out" 2>"$SCRIPT_DIR/logs/${PBS_JOBID:-manual}_${TASK_ID}.err"
cd "$TASK_DIR"

FILENAME=gaussian.gjf
if [ ! -e "$FILENAME" ]; then
    echo "$FILENAME does not exist, g16 can not run" >&2
    exit 1
fi

export GAUSS_SCRDIR="${GAUSS_SCRDIR:-${GAUSS_SCRDIR_BASE:-$SCRIPT_DIR/scratch}/${PBS_JOBID:-manual}_${TASK_ID}}"
mkdir -p "$GAUSS_SCRDIR"

MEM="${MEM:-32GB}"
NprocShared="${NprocShared:-32}"
sed -i -e "/^%mem=/c\\%mem=$MEM" "$FILENAME"
sed -i -e "/^%nprocshared=/c\\%nprocshared=$NprocShared" "$FILENAME"

export g16root="${G16ROOT:-/opt}"
export GAUSS_EXEDIR="${GAUSS_EXEDIR:-$g16root/g16}"
export PATH="$GAUSS_EXEDIR:$PATH"
export LD_LIBRARY_PATH="$GAUSS_EXEDIR:${LD_LIBRARY_PATH:-}"
G16_BIN="${G16_BIN:-$GAUSS_EXEDIR/g16}"
FORMCHK_BIN="${FORMCHK_BIN:-$GAUSS_EXEDIR/formchk}"

if [ ! -x "$G16_BIN" ] && command -v g16 >/dev/null 2>&1; then
    G16_BIN="$(command -v g16)"
fi
if [ ! -x "$FORMCHK_BIN" ] && command -v formchk >/dev/null 2>&1; then
    FORMCHK_BIN="$(command -v formchk)"
fi
if [ ! -x "$G16_BIN" ]; then
    echo "g16 executable not found. Set G16ROOT, GAUSS_EXEDIR, G16_BIN, or PATH." >&2
    exit 127
fi

echo "[$(date '+%F %T')] Starting RL25 clean top100 Gaussian task clean_rank=$TASK_ID on host $(hostname), cwd=$PWD"
set +e
"$G16_BIN" "$FILENAME"
g16_status=$?
set -e
echo "[$(date '+%F %T')] RL25 clean top100 Gaussian task clean_rank=$TASK_ID finished with exit status $g16_status"

CHK_FILE="${FILENAME%.gjf}.chk"
if [ "$g16_status" -eq 0 ] && [ -f "$CHK_FILE" ] && [ -x "$FORMCHK_BIN" ]; then
    "$FORMCHK_BIN" "$CHK_FILE" "${CHK_FILE%.chk}.fchk" || true
fi
if [ "$g16_status" -eq 0 ]; then
    rmdir "$GAUSS_SCRDIR" 2>/dev/null || true
fi

exit "$g16_status"
