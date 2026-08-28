#!/bin/bash
# Submit REINVENT4 ood-balanced raw fast-heavy35 Gaussian tasks individually with qsub.

set -eo pipefail

for raw_id in $(seq 1 100); do
    task_id="$(printf "%03d" "$raw_id")"
    job_name="r4oodb${task_id}"
    echo "submit raw_rank=$raw_id as $job_name"
    qsub -N "$job_name" -v TASK_ID="$raw_id" gaussian_qsub_raw100_array.sh
done
