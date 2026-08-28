#!/bin/bash
#SBATCH --job-name=graphdit_opv_analyze
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --error=slurm-%j.err
#SBATCH --output=slurm-%j.out
#SBATCH --account=users

set -eo pipefail

# Portable repository paths. Submit from the repository root, or export
# REPO_ROOT explicitly before calling sbatch.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/common_env.sh"
activate_conda generate310
export RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/baselines/graphdit_opv}"
cd "$RUN_ROOT"
export PYTHONPATH="$REPO_ROOT/baselines/reinvent4_opv/python_compat${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLCONFIGDIR="$RUN_ROOT/.mplconfig"

mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/outputs" "$RUN_ROOT/report/top2/graphdit" "$MPLCONFIGDIR"

SAMPLES="${SAMPLES:-$RUN_ROOT/outputs/graphdit_final_smiles.csv}"
PRED_CSV="${PRED_CSV:-$RUN_ROOT/outputs/graphdit_samples_physical.csv}"
TRAIN_CSV="${TRAIN_CSV:-$DATA_ROOT/opv.csv}"
REPORT_OUT="${REPORT_OUT:-$RUN_ROOT/report/top2/graphdit}"
CHEMPROP_CHECKPOINT="${CHEMPROP_CHECKPOINT:-$SHARED_PREDICTOR_ROOT/chemprop_DPER0_cv5_new_6_seed42/fold_0/model_0}"
STATS_JSON="${STATS_JSON:-$CORE_ROOT/ckpts/OPV_predictor_stats_seed42.json}"

if [ ! -s "$SAMPLES" ]; then
  echo "Missing $SAMPLES; submit submit_graphdit_train.sh or submit_graphdit_sample.sh first." >&2
  exit 1
fi

python $REPO_ROOT/baselines/reinvent4_opv/scripts/predict_reinvent4_samples.py \
  --samples "$SAMPLES" \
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
  --file-prefix graphdit

echo "Predicted property CSV: $PRED_CSV"
echo "Figures and tables: $REPORT_OUT"
