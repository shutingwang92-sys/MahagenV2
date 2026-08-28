#!/bin/bash
set -eo pipefail

# Portable repository paths. Submit from the repository root, or export
# REPO_ROOT explicitly before calling sbatch.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/common_env.sh"
cd "$CORE_ROOT"

PROJECT_ROOT="$CORE_ROOT"
RL12_ROOT="$CORE_ROOT"
CALC_DIR="$PROJECT_ROOT/DFT/rl25_gaussian_top100_clean_neutral_singlet"

mkdir -p "$CALC_DIR"

export JOB_LABEL="RL25"
export INPUT_CSV="$PROJECT_ROOT/ckpts/rl_25_maha_property_quantity/outputs/all_molecules_dedup.csv"
export TRAIN_CSV="$RL12_ROOT/data/opv.csv"
export SUBMIT_SCRIPT="$REPO_ROOT/submit_scripts/dft_validation/full_model/rl25_gaussian_sub.sh"
export CALC_DIR
export TOPK="100"
export SUBMIT_JOBS="${SUBMIT_JOBS:-0}"
export ROUTE_OPT="#p opt PBEPBE/def2SVP EmpiricalDispersion=GD3BJ SCF=(XQC,MaxCycle=256)"
export ROUTE_SP="#p PBE1PBE/def2SVP geom=check guess=read SCF=(XQC,MaxCycle=256)"
export GAUSSIAN_MEM="32GB"
export GAUSSIAN_NPROC="16"
activate_conda generate310
python "$PROJECT_ROOT/prepare_clean_rl12_gaussian_top100.py"
