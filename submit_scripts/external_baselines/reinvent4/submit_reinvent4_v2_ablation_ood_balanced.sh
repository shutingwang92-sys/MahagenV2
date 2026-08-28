#!/bin/bash
#SBATCH --job-name=reinvent4_oodb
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


export RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/baselines/reinvent4_opv}"
cd "$RUN_ROOT"
export REINVENT4_SRC="${REINVENT4_SRC:-$REPO_ROOT/external/REINVENT4}"
export PROJECT_ROOT="$CORE_ROOT"
export RUN_NAME="reinvent4-V2-ablation-ood-balanced"
export MODEL_DIR="$RUN_ROOT/models/$RUN_NAME"
export OUT_DIR="$RUN_ROOT/outputs/$RUN_NAME"
export REPORT_OUT="$RUN_ROOT/report/top2/$RUN_NAME"
export RL_CONFIG="$RUN_ROOT/configs/rl_opv_reinvent_v2_ablation_ood_balanced.toml"
export SAMPLE_CONFIG="$RUN_ROOT/configs/sample_opv_reinvent_v2_ablation_ood_balanced.toml"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MPLCONFIGDIR="$RUN_ROOT/.mplconfig"

mkdir -p "$RUN_ROOT/data" "$RUN_ROOT/models" "$RUN_ROOT/outputs" "$RUN_ROOT/logs"
mkdir -p "$MODEL_DIR" "$OUT_DIR" "$REPORT_OUT" "$MPLCONFIGDIR"
activate_conda reinvent4
export PYTHONPATH="$RUN_ROOT/python_compat:$REINVENT4_SRC${PYTHONPATH:+:$PYTHONPATH}"

python "$RUN_ROOT/scripts/prepare_opv_smiles.py"

if [ ! -s "$RUN_ROOT/models/opv_empty.model" ]; then
  python -m reinvent.runmodes.create_model.create_reinvent \
    "$RUN_ROOT/configs/create_opv_reinvent.toml"
fi

if [ ! -s "$RUN_ROOT/models/opv_tl_prior.model" ]; then
  reinvent "$RUN_ROOT/configs/tl_opv_reinvent.toml" \
    -d cuda:0 \
    -l "$RUN_ROOT/logs/tl_reinvent4.log" \
    --log-level info
else
  echo "Found existing TL prior: $RUN_ROOT/models/opv_tl_prior.model"
fi

reinvent "$RL_CONFIG" \
  -d cuda:0 \
  -l "$RUN_ROOT/logs/rl_${RUN_NAME}.log" \
  --log-level info

if [ ! -s "$MODEL_DIR/opv_reinvent4_rl.chkpt" ]; then
  echo "Missing $MODEL_DIR/opv_reinvent4_rl.chkpt after RL." >&2
  exit 1
fi

reinvent "$SAMPLE_CONFIG" \
  -d cuda:0 \
  -l "$RUN_ROOT/logs/sample_${RUN_NAME}.log" \
  --log-level info
activate_conda generate310
export PYTHONPATH="$RUN_ROOT/python_compat${PYTHONPATH:+:$PYTHONPATH}"

SAMPLES="$OUT_DIR/reinvent4_rl_samples.csv"
PRED_CSV="$OUT_DIR/reinvent4_rl_samples_physical.csv"
PHYSICAL_CSV="$OUT_DIR/all_molecules_physical_with_rdkit.csv"
TRAIN_CSV="$DATA_ROOT/opv.csv"
CHEMPROP_CHECKPOINT="$SHARED_PREDICTOR_ROOT/chemprop_DPER0_cv5_new_6_seed42/fold_0/model_0"
STATS_JSON="$PROJECT_ROOT/ckpts/OPV_predictor_stats_seed42.json"

python "$RUN_ROOT/scripts/predict_reinvent4_samples.py" \
  --samples "$SAMPLES" \
  --out "$PRED_CSV" \
  --checkpoint-dir "$CHEMPROP_CHECKPOINT" \
  --stats-json "$STATS_JSON" \
  --batch-size 256 \
  --chunk-size 10000 \
  --weights 0.3 0.3 0.30 0.20

python "$RUN_ROOT/scripts/prepare_reinvent4_graphdit_style_inputs.py" \
  --input "$PRED_CSV" \
  --output "$PHYSICAL_CSV"

python "$REPO_ROOT/baselines/graphdit_opv/scripts/make_graphdit_rl12_style_outputs.py" \
  --input "$PHYSICAL_CSV" \
  --outdir "$OUT_DIR" \
  --top-n 1000 \
  --page-size 20 \
  --sa-threshold 5.0

python "$PROJECT_ROOT/code/plt_c_f.py" \
  --train "$TRAIN_CSV" \
  --gen "$OUT_DIR/all_molecules.csv" \
  --outdir "$OUT_DIR"

python "$PROJECT_ROOT/code/add_rdkit_logp_and_parity.py" \
  --csv "$OUT_DIR/all_molecules.csv" \
  --out "$OUT_DIR/all_molecules_with_rdkit_logp_tmp.csv" \
  --plot "$OUT_DIR/logp_parity.png" \
  --smiles-col smiles \
  --phys-col pred_LogP \
  --rdkit-col rdkit_LogP \
  --descriptor LogP \
  --quiet-rdkit

python "$PROJECT_ROOT/code/add_rdkit_logp_and_parity.py" \
  --csv "$OUT_DIR/all_molecules_with_rdkit_logp_tmp.csv" \
  --out "$OUT_DIR/all_molecules_with_rdkit_molmr_tmp.csv" \
  --plot "$OUT_DIR/molmr_parity.png" \
  --smiles-col smiles \
  --phys-col pred_MolMR \
  --rdkit-col rdkit_MolMR \
  --descriptor MolMR \
  --quiet-rdkit

python "$PROJECT_ROOT/code/radar_six_axes.py" \
  --csv "$OUT_DIR/all_molecules_with_rdkit_molmr_tmp.csv" \
  --smiles-col smiles \
  --reward-col reward \
  --sa-col SA \
  --targets homo gap MolMR LogP \
  --goals min min max max \
  --prop-cols homo pred_homo gap pred_gap MolMR pred_MolMR LogP pred_LogP \
  --topn 20 \
  --use-all-range \
  --dedup \
  --dedup-by canonical_smiles \
  --dedup-keep max_reward_then_min_sa \
  --outdir "$OUT_DIR"

python "$PROJECT_ROOT/code/plt_b.py" \
  --train "$TRAIN_CSV" \
  --gen "$OUT_DIR/all_molecules_physical_with_rdkit.csv" \
  --train-col smiles \
  --gen-col smiles \
  --train-mode smiles \
  --gen-mode smiles \
  --radius 2 \
  --out "$OUT_DIR/figure_b_chemspace_gen.png"

python "$PROJECT_ROOT/code/make_all_paper_figs.py" \
  --gen_csv "$OUT_DIR/all_molecules_dedup.csv" \
  --train_csv "$TRAIN_CSV" \
  --samples "$SAMPLES" \
  --out_dir "$OUT_DIR/paper_figs_all"

python "$PROJECT_ROOT/code/plot_rl15_top_property_figures.py" \
  --gen-csv "$PRED_CSV" \
  --train-csv "$TRAIN_CSV" \
  --outdir "$REPORT_OUT" \
  --dataset-label "$RUN_NAME" \
  --file-prefix "$RUN_NAME" \
  --raw-samples-csv "$SAMPLES" \
  --weights 0.3 0.3 0.30 0.20

echo "REINVENT4 OOD-balanced ablation pipeline finished"
echo "Run name: $RUN_NAME"
echo "Output directory: $OUT_DIR"
echo "Predicted property CSV: $PRED_CSV"
echo "Figures and tables: $REPORT_OUT"
