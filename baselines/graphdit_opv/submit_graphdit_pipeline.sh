#!/bin/bash
#SBATCH --job-name=graphdit_pipeline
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


export RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/baselines/graphdit_opv}"
cd "$RUN_ROOT"
export GRAPHDIT_SRC="${GRAPHDIT_SRC:-$REPO_ROOT/external/Graph-DiT}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLCONFIGDIR="$RUN_ROOT/.mplconfig"

mkdir -p \
  "$RUN_ROOT/logs" \
  "$RUN_ROOT/outputs" \
  "$RUN_ROOT/runs" \
  "$RUN_ROOT/data/raw" \
  "$RUN_ROOT/data/processed" \
  "$RUN_ROOT/report/top2/graphdit" \
  "$MPLCONFIGDIR"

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
activate_conda graphdit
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
else
  echo "Missing $RUN_ROOT/runs/$RUN_NAME/final_smiles.txt after GraphDiT training." >&2
  exit 1
fi
activate_conda generate310
export PYTHONPATH="$REPO_ROOT/baselines/reinvent4_opv/python_compat${PYTHONPATH:+:$PYTHONPATH}"

PRED_CSV="${PRED_CSV:-$RUN_ROOT/outputs/graphdit_samples_physical.csv}"
TRAIN_CSV="${TRAIN_CSV:-$DATA_ROOT/opv.csv}"
REPORT_OUT="${REPORT_OUT:-$RUN_ROOT/report/top2/graphdit}"
CHEMPROP_CHECKPOINT="${CHEMPROP_CHECKPOINT:-$SHARED_PREDICTOR_ROOT/chemprop_DPER0_cv5_new_6_seed42/fold_0/model_0}"
STATS_JSON="${STATS_JSON:-$CORE_ROOT/ckpts/OPV_predictor_stats_seed42.json}"

python $REPO_ROOT/baselines/reinvent4_opv/scripts/predict_reinvent4_samples.py \
  --samples "$RUN_ROOT/outputs/graphdit_final_smiles.csv" \
  --out "$PRED_CSV" \
  --checkpoint-dir "$CHEMPROP_CHECKPOINT" \
  --stats-json "$STATS_JSON" \
  --batch-size 256 \
  --chunk-size 10000

python $CORE_ROOT/code/plot_rl15_top_property_figures.py \
  --gen-csv "$PRED_CSV" \
  --train-csv "$TRAIN_CSV" \
  --outdir "$REPORT_OUT" \
  --dataset-label graphdit \
  --file-prefix graphdit \
  --raw-samples-csv "$RUN_ROOT/outputs/graphdit_final_smiles.csv"

python "$RUN_ROOT/scripts/prepare_graphdit_paper_outputs.py" \
  --input "$PRED_CSV" \
  --output "$RUN_ROOT/outputs/all_molecules_physical_with_rdkit.csv"

python $CORE_ROOT/code/make_all_paper_figs.py \
  --gen_csv "$RUN_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --train_csv "$TRAIN_CSV" \
  --samples "$RUN_ROOT/outputs/graphdit_final_smiles.csv" \
  --out_dir "$RUN_ROOT/outputs/paper_figs_all"

echo "GraphDiT pipeline finished"
echo "Predicted property CSV: $PRED_CSV"
echo "Figures and tables: $REPORT_OUT"
echo "RL12-style paper figures: $RUN_ROOT/outputs/paper_figs_all"
