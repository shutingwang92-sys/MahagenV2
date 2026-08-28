#!/bin/bash
#SBATCH --job-name=gat_trans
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
echo "Python path: $PYBIN"
export PYTHONUNBUFFERED=1

PROJECT_ROOT="$CORE_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
SEED="${SEED:-42}"
RUN_TAG="${RUN_TAG:-seed${SEED}}"
VGAE_CKPT_REL="${VGAE_CKPT_REL:-ckpts/vgae_opv_4props_${RUN_TAG}.pt}"
VGAE_LOG_REL="${VGAE_LOG_REL:-ckpts/vgae_opv_4props_${RUN_TAG}_log.csv}"
ZSTATS_DIR_REL="${ZSTATS_DIR_REL:-ckpts/z_stats_${RUN_TAG}}"
VALID_SELFIES_REL="${VALID_SELFIES_REL:-data/opv_selfies_valid_${RUN_TAG}.csv}"
GEN_PRETRAIN_DIR="${GEN_PRETRAIN_DIR:-ckpts/gen_transformer_pretrain_${RUN_TAG}}"
PREDICTOR_STATS_REL="${PREDICTOR_STATS_REL:-ckpts/OPV_predictor_stats_${RUN_TAG}.json}"

mkdir -p "$PROJECT_ROOT/${ZSTATS_DIR_REL}" "$PROJECT_ROOT/${GEN_PRETRAIN_DIR}" "$(dirname "$PROJECT_ROOT/${VALID_SELFIES_REL}")"
echo "[run] SEED=${SEED} RUN_TAG=${RUN_TAG}"
echo "[run] VGAE_CKPT_REL=${VGAE_CKPT_REL}"
echo "[run] ZSTATS_DIR_REL=${ZSTATS_DIR_REL}"
echo "[run] VALID_SELFIES_REL=${VALID_SELFIES_REL}"
echo "[run] GEN_PRETRAIN_DIR=${GEN_PRETRAIN_DIR}"
echo "[run] PREDICTOR_STATS_REL=${PREDICTOR_STATS_REL}"

echo "Starting Step 1: VGAE (GAT) Training..."
python train_vgae_gat_ref2.py \
  --input "$PROJECT_ROOT/data/opv.csv" \
  --smiles-col 0 --keep-header \
  --label-cols homo,gap,MolMR,LogP \
  --target-weights 0.35,0.35,0.2,0.10 \
  --prop-weight 1.0 --zscore \
  --epochs 1200 --batch-size 64 \
  --z-dim 64 --hidden 128 --layers 2 --gat-heads 4 --max-nodes 72 \
  --recon-weight 3.0 --kl-weight 0.8 --kl-burnin 50 --kl-warmup 150 \
  --lr 5e-4 --weight-decay 0.0 \
  --device cuda \
  --save "${VGAE_CKPT_REL}" \
  --log-csv "${VGAE_LOG_REL}" \
  --seed "$SEED"

echo "Starting Step 2: Making Z-Bank..."
python make_z_bank.py \
  --smiles-csv "$PROJECT_ROOT/data/opv_selfies.csv" \
  --smiles-col 0 \
  --selfies-col 1 \
  --keep-header \
  --vgae-ckpt "$PROJECT_ROOT/${VGAE_CKPT_REL}" \
  --outdir "$PROJECT_ROOT/${ZSTATS_DIR_REL}" \
  --out-valid-csv "$PROJECT_ROOT/${VALID_SELFIES_REL}" \
  --device cuda \
  --max-nodes 72 \
  --seed "$SEED"

echo "Starting Step 3: Transformer Generator Pre-training..."
python train_gen_supervised.py \
  --data "$PROJECT_ROOT/${VALID_SELFIES_REL}" \
  --smiles-col 1 --keep-header \
  --iters 1000000 \
  --hidden 256 --layers 4 --cell Transformer \
  --lr 2e-4 --optim adam --accum 64 --clip-grad 1.0 --cuda \
  --max-len 240 --sample-len 200 \
  --outdir "${GEN_PRETRAIN_DIR}" \
  --sample-every 1000 --save-every 20000 \
  --save-samples "${GEN_PRETRAIN_DIR}/samples.selfies" \
  --fresh-log \
  --lr-milestones 400000 900000 1200000 --lr-gamma 0.5 \
  --mode selfies \
  --z-bank "$PROJECT_ROOT/${ZSTATS_DIR_REL}/z_bank.npy" \
  --cond-scale 1.8 --cond-dim 64 --z-mode align --z-hardneg-prob 0.05 \
  --seed "$SEED"

echo "Starting Step 4: Making Predictor Stats JSON..."
python make_stats_json.py \
  --data "$PROJECT_ROOT/data/opv.csv" \
  --label-cols homo,gap,MolMR,LogP \
  --keep-header \
  --out "$PROJECT_ROOT/${PREDICTOR_STATS_REL}" \
  --format dict2 \
  --dropna

echo "All Pipeline Steps Completed Successfully!"
