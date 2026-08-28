#!/bin/bash
#SBATCH --job-name=graphdit_opv_train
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
activate_conda graphdit
export RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/baselines/graphdit_opv}"
cd "$RUN_ROOT"
export GRAPHDIT_SRC="${GRAPHDIT_SRC:-$REPO_ROOT/external/Graph-DiT}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLCONFIGDIR="$RUN_ROOT/.mplconfig"

mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/outputs" "$RUN_ROOT/runs" "$RUN_ROOT/data/raw" "$RUN_ROOT/data/processed" "$MPLCONFIGDIR"

TASK_NAME="${TASK_NAME:-OPV}"
GUIDANCE_TARGET="${GUIDANCE_TARGET:-homo_z-gap_z-MolMR_z-LogP_z}"
RUN_NAME="${RUN_NAME:-opv_graphdit}"
N_EPOCHS="${N_EPOCHS:-300}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-0.0002}"
HIDDEN_SIZE="${HIDDEN_SIZE:-512}"
DEPTH="${DEPTH:-6}"
NUM_HEADS="${NUM_HEADS:-8}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-500}"
FINAL_SAMPLES="${FINAL_SAMPLES:-10000}"
MAX_HEAVY_ATOMS="${MAX_HEAVY_ATOMS:-0}"
GUIDE_SCALE="${GUIDE_SCALE:-2}"

if [ ! -s "$RUN_ROOT/data/raw/${TASK_NAME}.csv.gz" ] || [ "${FORCE_PREP:-0}" = "1" ]; then
  python "$RUN_ROOT/scripts/prepare_opv_graphdit_data.py" \
    --input $DATA_ROOT/opv.csv \
    --out-root "$RUN_ROOT/data" \
    --graphdit-src "$GRAPHDIT_SRC" \
    --task-name "$TASK_NAME" \
    --max-heavy-atoms "$MAX_HEAVY_ATOMS"
else
  echo "Using existing GraphDiT data: $RUN_ROOT/data/raw/${TASK_NAME}.csv.gz"
fi

cd "$GRAPHDIT_SRC/graph_dit"

python main.py \
  --config-name=config.yaml \
  hydra.run.dir="$RUN_ROOT/runs/$RUN_NAME" \
  general.name="$RUN_NAME" \
  general.gpus=1 \
  general.wandb=disabled \
  general.sample_every_val=999999 \
  general.samples_to_generate=512 \
  general.final_model_samples_to_generate="$FINAL_SAMPLES" \
  general.final_model_samples_to_save=20 \
  general.final_model_chains_to_save=0 \
  general.enable_progress_bar=False \
  general.save_model=True \
  dataset.datadir="$RUN_ROOT/data" \
  dataset.task_name="$TASK_NAME" \
  dataset.guidance_target="$GUIDANCE_TARGET" \
  dataset.pin_memory=False \
  train.n_epochs="$N_EPOCHS" \
  train.batch_size="$BATCH_SIZE" \
  train.lr="$LR" \
  train.num_workers=0 \
  model.ensure_connected=True \
  model.hidden_size="$HIDDEN_SIZE" \
  model.depth="$DEPTH" \
  model.num_heads="$NUM_HEADS" \
  model.diffusion_steps="$DIFFUSION_STEPS" \
  model.guide_scale="$GUIDE_SCALE" \
  model.drop_condition=0.01

if [ -s "$RUN_ROOT/runs/$RUN_NAME/final_smiles.txt" ]; then
  cp "$RUN_ROOT/runs/$RUN_NAME/final_smiles.txt" "$RUN_ROOT/outputs/graphdit_final_smiles.csv"
fi

echo "GraphDiT run dir: $RUN_ROOT/runs/$RUN_NAME"
echo "Checkpoint: $RUN_ROOT/runs/$RUN_NAME/checkpoints/$RUN_NAME/last.ckpt"
echo "Final samples: $RUN_ROOT/outputs/graphdit_final_smiles.csv"
