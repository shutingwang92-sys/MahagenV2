#!/bin/bash
#SBATCH --job-name=chemprop
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:1
#SBATCH --error=%j.err
#SBATCH --output=%j.out
#SBATCH --account=users

# Portable repository paths. Submit from the repository root, or export
# REPO_ROOT explicitly before calling sbatch.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/common_env.sh"
cd "$CORE_ROOT"
activate_conda generate310
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH}"
PYBIN=$(python -c "import sys,os; print(os.path.dirname(sys.executable))")
echo "$PYBIN"
export PYTHONUNBUFFERED=1

PROJECT_ROOT="$CORE_ROOT"
SEED="${SEED:-42}"
RUN_TAG="${RUN_TAG:-seed${SEED}}"
CHEMPROP_DIR="${CHEMPROP_DIR:-ckpts/chemprop_DPER0_cv5_new_6_${RUN_TAG}}"

mkdir -p "$PROJECT_ROOT/${CHEMPROP_DIR}"
echo "[run] SEED=${SEED} RUN_TAG=${RUN_TAG}"
echo "[run] CHEMPROP_DIR=${CHEMPROP_DIR}"

"$PYBIN/chemprop_train" \
 --data_path "$PROJECT_ROOT/data/opv.csv" \
 --target_columns homo gap MolMR LogP \
 --dataset_type regression \
 --save_dir "${CHEMPROP_DIR}" \
 --split_type random --split_sizes 0.8 0.1 0.1 \
 --batch_size 64 --epochs 100 \
 --ensemble_size 1 --num_folds 5 --seed "$SEED" \
 --save_preds --save_smiles_splits \
 --hidden_size 1200 --depth 6 --dropout 0.1 \
 --features_generator rdkit_2d_normalized \
 --no_features_scaling
