#!/bin/bash
#SBATCH --job-name=rl30g06
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --error=%j.err
#SBATCH --output=%j.out
#SBATCH --account=users

set -Eeuo pipefail

# Portable repository paths. Submit from the repository root, or export
# REPO_ROOT explicitly before calling sbatch.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/common_env.sh"
cd "$CORE_ROOT"

# rl25 parameter set with stricter Mahalanobis sampling gate:
# - keep rl25 reward/length/heavy/KL/entropy settings unchanged
# - keep four-objective weights unchanged in gpu_rl_12_maha.sh: 0.3 0.3 0.30 0.20
# - change only teacher gate coverage from about 0.7 to about 0.6
#   by using gate_tighten_q=0.4 after teacher-pass-cover=1.
export RL_OUT_DIR="ckpts/rl_30_maha_property_quantity_gate06"
export RL_GATE_TIGHTEN_Q="0.4"
export RL_VGAE_REWARD_MODE="hinge_norm"
export RL_VGAE_WEIGHT="0.08"

export RL_EOS_BIAS="0.75"
export RL_MIN_LEN="34"
export RL_MIN_REWARD_TOKENS="44"
export RL_SHORT_TOKEN_PENALTY="0.045"
export RL_MIN_HEAVY_ATOMS="30"
export RL_LIGHT_ATOM_PENALTY="0.100"
export RL_KL_COEF="0.08"
export RL_ENTROPY_COEF="0.014"

export RL_SAMPLE_MODE="new"
export RL_SAMPLE_COUNT="64"
export RL_SAMPLE_EVERY="32"
export RL_INVALID_PENALTY="-1000.0"
export RL_DUPE_PENALTY="0.25"
export RL_CLEAN_NEUTRAL_BONUS="0.0"
export RL_SA_BONUS="0.0"
export RL_SA_BONUS_THRESHOLD="5.0"

exec bash "$REPO_ROOT/submit_scripts/full_model/gpu_rl_12_maha.sh"
