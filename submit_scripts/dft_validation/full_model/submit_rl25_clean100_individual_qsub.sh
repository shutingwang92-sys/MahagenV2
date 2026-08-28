#!/bin/bash
# Submit RL25 clean top100 Gaussian tasks individually with qsub.

set -eo pipefail

for task_id in $(seq 1 100); do
    task_tag="$(printf "%03d" "$task_id")"
    job_name="rl25g${task_tag}"
    echo "submit clean_rank=$task_id as $job_name"
    qsub -N "$job_name" -v TASK_ID="$task_id" gaussian_qsub_clean100_array.sh
done
