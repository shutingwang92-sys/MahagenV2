#!/bin/bash
#SBATCH --job-name=reinvent4_tl
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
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
export PYTHONPATH="$RUN_ROOT/python_compat:$REINVENT4_SRC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

mkdir -p "$RUN_ROOT/data" "$RUN_ROOT/models" "$RUN_ROOT/outputs" "$RUN_ROOT/logs"

python "$RUN_ROOT/scripts/prepare_opv_smiles.py"

if [ ! -s "$RUN_ROOT/models/opv_empty.model" ]; then
  python -m reinvent.runmodes.create_model.create_reinvent \
    "$RUN_ROOT/configs/create_opv_reinvent.toml"
fi

reinvent "$RUN_ROOT/configs/tl_opv_reinvent.toml" \
  -d cuda:0 \
  -l "$RUN_ROOT/logs/tl_reinvent4.log" \
  --log-level info
