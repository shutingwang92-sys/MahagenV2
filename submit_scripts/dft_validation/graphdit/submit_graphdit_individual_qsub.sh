#!/bin/bash
# Submit GraphDiT Gaussian tasks as individual PBS jobs, not a PBS array.
#
# Use this on Torque/PBS clusters whose epilogue cannot parse array job IDs
# such as 225910[100].
#
# Usage:
#   bash submit_graphdit_individual_qsub.sh              # tasks 1-100, max 3 active
#   bash submit_graphdit_individual_qsub.sh 1 100 5      # tasks 1-100, max 5 active
#   bash submit_graphdit_individual_qsub.sh 37 100 3     # resume from task 37
#
# Set JOB_PREFIX if needed:
#   JOB_PREFIX=graphdit bash submit_graphdit_individual_qsub.sh 1 100 3

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

START="${1:-1}"
END="${2:-100}"
MAX_ACTIVE="${3:-3}"
JOB_PREFIX="${JOB_PREFIX:-graphdit}"
QSUB_SCRIPT="${QSUB_SCRIPT:-gaussian_qsub_array.sh}"
SLEEP_SECONDS="${SLEEP_SECONDS:-60}"
SKIP_DONE="${SKIP_DONE:-1}"

if [ ! -f "$QSUB_SCRIPT" ]; then
    echo "Cannot find qsub script: $QSUB_SCRIPT" >&2
    exit 2
fi

count_active_jobs() {
    if ! command -v qstat >/dev/null 2>&1; then
        echo 0
        return
    fi
    qstat -u "${USER:-$LOGNAME}" 2>/dev/null | awk -v prefix="$JOB_PREFIX" '
        $0 ~ prefix && ($0 ~ /[[:space:]]R[[:space:]]/ || $0 ~ /[[:space:]]Q[[:space:]]/) { c++ }
        END { print c + 0 }
    '
}

for raw_id in $(seq "$START" "$END"); do
    task_id="$(printf "%03d" "$raw_id")"
    job_name="${JOB_PREFIX}${task_id}"
    task_dir="$SCRIPT_DIR/tasks/task_${task_id}"

    if [ "$SKIP_DONE" = "1" ] && grep -q "Normal termination" "$task_dir/gaussian.log" 2>/dev/null; then
        echo "[$(date '+%F %T')] skipping task_${task_id}; gaussian.log already has Normal termination"
        continue
    fi

    if [ "$MAX_ACTIVE" -gt 0 ]; then
        while true; do
            active="$(count_active_jobs)"
            if [ "$active" -lt "$MAX_ACTIVE" ]; then
                break
            fi
            echo "[$(date '+%F %T')] active $JOB_PREFIX jobs=$active, waiting ${SLEEP_SECONDS}s..."
            sleep "$SLEEP_SECONDS"
        done
    fi

    echo "[$(date '+%F %T')] submitting task_${task_id} as $job_name"
    qsub -N "$job_name" -v TASK_ID="$raw_id" "$QSUB_SCRIPT"
    sleep 1
done

echo "[$(date '+%F %T')] submitted tasks $START-$END"
