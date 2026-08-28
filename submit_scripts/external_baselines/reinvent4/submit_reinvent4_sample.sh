#!/bin/bash
#SBATCH --job-name=reinvent4_sample
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --error=slurm-%j.err
#SBATCH --output=slurm-%j.out
#SBATCH --account=users

set -eo pipefail

# Portable repository paths. Submit from the repository root, or export
# REPO_ROOT explicitly before calling sbatch.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/common_env.sh"
activate_conda reinvent4
export RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/baselines/reinvent4_opv}"
cd "$RUN_ROOT"
export REINVENT4_SRC="${REINVENT4_SRC:-$REPO_ROOT/external/REINVENT4}"
export RUN_NAME="reinvent4-V2"
export MODEL_FILE="$RUN_ROOT/models/$RUN_NAME/opv_reinvent4_rl.chkpt"
export OUT_DIR="$RUN_ROOT/outputs/$RUN_NAME"
export PYTHONPATH="$RUN_ROOT/python_compat:$REINVENT4_SRC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

mkdir -p "$OUT_DIR" "$RUN_ROOT/logs"

if [ ! -s "$MODEL_FILE" ]; then
  echo "Missing $MODEL_FILE; submit submit_reinvent4_rl.sh first." >&2
  exit 1
fi

reinvent "$RUN_ROOT/configs/sample_opv_reinvent.toml" \
  -d cuda:0 \
  -l "$RUN_ROOT/logs/sample_${RUN_NAME}.log" \
  --log-level info
