#!/bin/bash
#SBATCH --job-name=pre_gcn_transformer_reinf
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --error=%j.err
#SBATCH --output=%j.out
#SBATCH --account=users

set -euo pipefail

# Portable repository paths. Submit from the repository root, or export
# REPO_ROOT explicitly before calling sbatch.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# shellcheck source=/dev/null
source "$REPO_ROOT/scripts/common_env.sh"
activate_conda generate310
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/ablations/gcn_transformer_reinforce}"
cd "$RUN_ROOT"
ASSET_ROOT="${ASSET_ROOT:-$REPO_ROOT/assets/ablations/gcn_transformer_reinforce}"
export PYTHONPATH="$RUN_ROOT${PYTHONPATH:+:$PYTHONPATH}"

SEED="${SEED:-42}"
VGAE_EPOCHS="${VGAE_EPOCHS:-1200}"
GEN_ITERS="${GEN_ITERS:-1000000}"

VGAE_CKPT="$ASSET_ROOT/ckpts/vgae_opv_4props_seed${SEED}.pt"
VGAE_LOG="$RUN_ROOT/ckpts/vgae_opv_4props_seed${SEED}_log.csv"
Z_STATS="$RUN_ROOT/ckpts/z_stats_seed${SEED}"
VALID_SELFIES="$RUN_ROOT/data/opv_selfies_valid_seed${SEED}.csv"
GEN_OUT="$RUN_ROOT/ckpts/gen_transformer_pretrain_seed42"
PREDICTOR_STATS="$ASSET_ROOT/ckpts/OPV_predictor_stats_seed${SEED}.json"

mkdir -p "$RUN_ROOT/ckpts" "$Z_STATS" "$GEN_OUT"

echo "[pretrain] variant=GCN+Transformer+REINFORCE seed=${SEED}"
echo "[pretrain] Step 1/4: GCN VGAE"
python train_vgae_ref2.py \
  --input "$RUN_ROOT/data/opv.csv" \
  --smiles-col smiles --keep-header \
  --label-cols homo,gap,MolMR,LogP \
  --target-weights 0.35,0.35,0.2,0.10 \
  --prop-weight 1.0 --zscore \
  --epochs "$VGAE_EPOCHS" --batch-size 64 \
  --z-dim 64 --hidden 128 --layers 2   --max-nodes 72 \
  --recon-weight 3.0 --kl-weight 0.8 --kl-burnin 50 --kl-warmup 150 \
  --lr 5e-4 --weight-decay 0.0 \
  --device cuda \
  --save "$VGAE_CKPT" \
  --log-csv "$VGAE_LOG" \
  --seed "$SEED"

echo "[pretrain] Step 2/4: z bank"
python make_z_bank.py \
  --smiles-csv "$RUN_ROOT/data/opv_selfies.csv" \
  --smiles-col 0 \
  --selfies-col 1 \
  --keep-header \
  --vgae-ckpt "$VGAE_CKPT" \
  --outdir "$Z_STATS" \
  --out-valid-csv "$VALID_SELFIES" \
  --device cuda \
  --max-nodes 72 \
  --seed "$SEED"

echo "[pretrain] Step 3/4: Transformer generator"
python train_gen_supervised.py \
  --data "$VALID_SELFIES" \
  --smiles-col 1 --keep-header \
  --iters "$GEN_ITERS" \
  --hidden 256 --layers 1 --cell Transformer \
  --lr 2e-4 --optim adam --accum 64 --clip-grad 1.0 --cuda \
  --max-len 240 --sample-len 200 \
  --outdir "$GEN_OUT" \
  --sample-every 1000 --save-every 20000 \
  --save-samples "$GEN_OUT/samples.selfies" \
  --fresh-log \
  --lr-milestones 400000 900000 1200000 --lr-gamma 0.5 \
  --mode selfies \
  --z-bank "$Z_STATS/z_bank.npy" \
  --cond-scale 1.8 --cond-dim 64 --z-mode align --z-hardneg-prob 0.05 \
  --seed "$SEED"

echo "[pretrain] Step 4/4: predictor stats"
python make_stats_json.py \
  --data "$RUN_ROOT/data/opv.csv" \
  --label-cols homo,gap,MolMR,LogP \
  --keep-header \
  --out "$PREDICTOR_STATS" \
  --format dict2 \
  --dropna

echo "[pretrain] done"
echo "[pretrain] VGAE_CKPT=$VGAE_CKPT"
echo "[pretrain] Z_STATS=$Z_STATS"
echo "[pretrain] VALID_SELFIES=$VALID_SELFIES"
echo "[pretrain] GEN_OUT=$GEN_OUT"
echo "[pretrain] PREDICTOR_STATS=$PREDICTOR_STATS"
