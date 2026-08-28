#!/bin/bash
# PBS/qsub array script for GraphDiT clean top100 Gaussian jobs.
#
# Submit from this package directory. Depending on the PBS version, use one of:
#   qsub -J 1-100%2 gaussian_qsub_array.sh
#   qsub -t 1-100%2 gaussian_qsub_array.sh
#
# If the cluster does not support array throttling, use:
#   qsub -J 1-100 gaussian_qsub_array.sh
# or submit individual tasks with:
#   qsub -v TASK_ID=1 gaussian_qsub_array.sh
#
# If a Torque/PBS cluster writes epilogue errors for array IDs like
# 225910[100], avoid arrays and use:
#   bash submit_graphdit_individual_qsub.sh 1 100 3
#
# Optional overrides:
#   qsub -v TASK_ID=1,NprocShared=16,MEM=32GB gaussian_qsub_array.sh
#   qsub -v G16ROOT=/opt,GAUSS_EXEDIR=/opt/g16 gaussian_qsub_array.sh

#PBS -N graphditgauss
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
    echo "No PBS array task id found. Use qsub array or qsub -v TASK_ID=1." >&2
    exit 2
fi

TASK_ID="$(printf "%03d" "$TASK_ID_RAW")"
TASK_DIR="$SCRIPT_DIR/tasks/task_${TASK_ID}"

if [ ! -d "$TASK_DIR" ]; then
    echo "Task directory does not exist: $TASK_DIR" >&2
    exit 2
fi

JOB_TAG="$(printf '%s' "${PBS_JOBID:-manual}" | tr -c 'A-Za-z0-9_.-' '_')"
exec >"$SCRIPT_DIR/logs/${JOB_TAG}_${TASK_ID}.out" 2>"$SCRIPT_DIR/logs/${JOB_TAG}_${TASK_ID}.err"

cd "$TASK_DIR"

FILENAME=gaussian.gjf
if [ ! -e "$FILENAME" ]; then
    echo "$FILENAME does not exist, g16 can not run" >&2
    exit 1
fi

export GAUSS_SCRDIR="${GAUSS_SCRDIR:-${GAUSS_SCRDIR_BASE:-$SCRIPT_DIR/scratch}/${JOB_TAG}_${TASK_ID}}"
mkdir -p "$GAUSS_SCRDIR"

# Match the PBS ppn request by default; override with qsub -v NprocShared=...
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

echo "[$(date '+%F %T')] Starting Gaussian task $TASK_ID on host $(hostname), cwd=$PWD"
set +e
"$G16_BIN" "$FILENAME"
g16_status=$?
set -e
echo "[$(date '+%F %T')] Gaussian task $TASK_ID finished with exit status $g16_status"

CHK_FILE="${FILENAME%.gjf}.chk"
if [ "$g16_status" -eq 0 ] && [ -e "$CHK_FILE" ]; then
    if [ -x "$FORMCHK_BIN" ]; then
        "$FORMCHK_BIN" "$CHK_FILE" || true
    else
        echo "formchk executable not found; leaving $CHK_FILE in place" >&2
    fi
    rm -f ./*.chk
    rmdir "$GAUSS_SCRDIR" 2>/dev/null || true
fi

exit "$g16_status"
