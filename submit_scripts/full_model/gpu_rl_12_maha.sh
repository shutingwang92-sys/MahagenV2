#!/bin/bash
#SBATCH --job-name=rl_12_maha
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

trap 'echo "[ERROR] gpu_rl_12_maha.sh failed at line ${LINENO} with exit code $?." >&2' ERR

###
# 0. Environment
###
activate_conda generate310
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
PYBIN=$(python -c "import sys,os; print(os.path.dirname(sys.executable))")
echo "$PYBIN"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$CORE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"

###
# 1. Paths and variables
###
PROJECT_ROOT="$CORE_ROOT"
ASSET_ROOT="${FULL_ASSET_ROOT:-$REPO_ROOT/assets/full_model}"

SEED="${RL_SEED:-42}"
RL_STEPS="${RL_STEPS:-200000}"
OUT_DIR="${RL_OUT_DIR:-ckpts/rl_12_maha}"
VGAE_WEIGHT="${RL_VGAE_WEIGHT:-0.02}"
VGAE_REWARD_MODE="${RL_VGAE_REWARD_MODE:-raw}"
MIN_REWARD_TOKENS="${RL_MIN_REWARD_TOKENS:-36}"
SHORT_TOKEN_PENALTY="${RL_SHORT_TOKEN_PENALTY:-0.02}"
MIN_HEAVY_ATOMS="${RL_MIN_HEAVY_ATOMS:-26}"
LIGHT_ATOM_PENALTY="${RL_LIGHT_ATOM_PENALTY:-0.04}"
MIN_LEN="${RL_MIN_LEN:-28}"
SAMPLE_EVERY="${RL_SAMPLE_EVERY:-10}"
SAMPLE_COUNT="${RL_SAMPLE_COUNT:-10}"
SAMPLE_MODE="${RL_SAMPLE_MODE:-last_batch}"
ENTROPY_COEF="${RL_ENTROPY_COEF:-0.013}"
KL_COEF="${RL_KL_COEF:-0.12}"
EOS_BIAS="${RL_EOS_BIAS:-1.0}"
INVALID_PENALTY="${RL_INVALID_PENALTY:--1000.0}"
DUPE_PENALTY="${RL_DUPE_PENALTY:-0.25}"
CLEAN_NEUTRAL_BONUS="${RL_CLEAN_NEUTRAL_BONUS:-0.0}"
SA_BONUS="${RL_SA_BONUS:-0.0}"
SA_BONUS_THRESHOLD="${RL_SA_BONUS_THRESHOLD:-5.0}"
GATE_TIGHTEN_Q="${RL_GATE_TIGHTEN_Q:-0.3}"
OUT_ROOT="$PROJECT_ROOT/$OUT_DIR"

TRAIN_CSV="$PROJECT_ROOT/data/opv.csv"
VALID_SELFIES="$PROJECT_ROOT/data/opv_selfies_valid_seed42.csv"
SAMPLES_REL="$OUT_DIR/samples.selfies"
SAMPLES="$PROJECT_ROOT/$SAMPLES_REL"

GEN_CKPT="$ASSET_ROOT/ckpts/gen_transformer_pretrain_seed42/final_step_1000000.pt"
VGAE_CKPT="$ASSET_ROOT/ckpts/vgae_opv_4props_seed42.pt"
CHEMPROP_MODEL="$SHARED_PREDICTOR_ROOT/chemprop_DPER0_cv5_new_6_seed42/fold_0/model_0/model.pt"
PREDICTOR_STATS="$ASSET_ROOT/ckpts/OPV_predictor_stats_seed42.json"
Z_MEAN="$ASSET_ROOT/ckpts/z_stats_seed42/z_mean.npy"
Z_COV="$ASSET_ROOT/ckpts/z_stats_seed42/z_cov.npy"
Z_BANK="$ASSET_ROOT/ckpts/z_stats_seed42/z_bank.npy"

mkdir -p "$OUT_ROOT/outputs"
echo "[config] OUT_DIR=$OUT_DIR VGAE_WEIGHT=$VGAE_WEIGHT VGAE_REWARD_MODE=$VGAE_REWARD_MODE"
echo "[config] MIN_REWARD_TOKENS=$MIN_REWARD_TOKENS SHORT_TOKEN_PENALTY=$SHORT_TOKEN_PENALTY MIN_HEAVY_ATOMS=$MIN_HEAVY_ATOMS LIGHT_ATOM_PENALTY=$LIGHT_ATOM_PENALTY MIN_LEN=$MIN_LEN EOS_BIAS=$EOS_BIAS KL_COEF=$KL_COEF ENTROPY_COEF=$ENTROPY_COEF"
echo "[config] INVALID_PENALTY=$INVALID_PENALTY DUPE_PENALTY=$DUPE_PENALTY CLEAN_NEUTRAL_BONUS=$CLEAN_NEUTRAL_BONUS SA_BONUS=$SA_BONUS SA_BONUS_THRESHOLD=$SA_BONUS_THRESHOLD"
echo "[config] SAMPLE_EVERY=$SAMPLE_EVERY SAMPLE_COUNT=$SAMPLE_COUNT SAMPLE_MODE=$SAMPLE_MODE"
echo "[config] GATE_TIGHTEN_Q=$GATE_TIGHTEN_Q"
echo "[config] SEED=$SEED"

###
# 2. RL training
###
python train_rl_ppo.py \
  --vocab-csv "$VALID_SELFIES" --keep-header --seq-col 1 \
  --max-len 80 --hidden 256 --layers 1 --cell Transformer \
  --resume "$GEN_CKPT" \
  --z-dim 64 --z-source vgae --vgae-ckpt "$VGAE_CKPT" \
  --vgae-sample-mode bank \
  --predictor "$CHEMPROP_MODEL" \
  --predictor-stats "$PREDICTOR_STATS" \
  --targets homo gap MolMR LogP --goals min min max max --weights 0.3 0.3 0.30 0.20 --zscore \
  --iters "$RL_STEPS" --batch 32 --accum 1 --lr 2e-5 --cuda \
  --outdir "$OUT_DIR" \
  --vgae-mean "$Z_MEAN" \
  --vgae-cov "$Z_COV" \
  --vgae-zbank "$Z_BANK" \
  --vgae-gate off \
  --vgae-warmup 1000 --vgae-weight "$VGAE_WEIGHT" \
  --vgae-reward-mode "$VGAE_REWARD_MODE" \
  --invalid-penalty "$INVALID_PENALTY" \
  --clean-neutral-bonus "$CLEAN_NEUTRAL_BONUS" \
  --sa-bonus "$SA_BONUS" \
  --sa-bonus-threshold "$SA_BONUS_THRESHOLD" \
  --save-samples "$SAMPLES_REL" --sample-every "$SAMPLE_EVERY" --sample-count "$SAMPLE_COUNT" \
  --save-every 10000 \
  --len-target 60 --len-lambda 0.05 --ha-target 60 --ha-lambda 0.08 \
  --min-reward-tokens "$MIN_REWARD_TOKENS" --short-token-penalty "$SHORT_TOKEN_PENALTY" \
  --min-heavy-atoms "$MIN_HEAVY_ATOMS" --light-atom-penalty "$LIGHT_ATOM_PENALTY" \
  --min-len "$MIN_LEN" --no-repeat-ngram 3 --repeat-penalty 1.3 \
  --entropy-coef "$ENTROPY_COEF" --ppo-epochs 4 --kl-coef "$KL_COEF" --eos-bias "$EOS_BIAS" --temp 1.06 --top-p 0.89 \
  --unique-bonus 0.2 \
  --dupe-penalty "$DUPE_PENALTY" --dupe-escalate --dupe-window 4000 \
  --offline-csv "$VALID_SELFIES" \
  --offline-col selfies \
  --pulse-every 1 --pulse-k 5 \
  --pulse-sup-weight 1.0 \
  --sample-hard-gate --sample-report \
  --gate-metric maha \
  --gate-calibrate-teacher \
  --gate-tighten-q "$GATE_TIGHTEN_Q" \
  --heur-weight 0 \
  --teacher-pass-cover 1 \
  --dupe-canonical \
  --sample-mode "$SAMPLE_MODE" \
  --seed "$SEED"

if [ ! -s "$SAMPLES" ]; then
  echo "[ERROR] Training finished but samples file is missing or empty: $SAMPLES" >&2
  exit 2
fi

echo "Training finished. Starting Analysis..."

###
# 3. Analysis and plotting
###

# 3.1 Analyze Results
python "$PROJECT_ROOT/code/analyze_selfies_sa_reward.py" \
  --input "$SAMPLES" \
  --train "$TRAIN_CSV" \
  --train-csv \
  --train-col smiles \
  --train-type smiles \
  --predictor "$CHEMPROP_MODEL" \
  --predictor-stats "$PREDICTOR_STATS" \
  --targets homo gap MolMR LogP --goals min min max max --weights 0.3 0.3 0.30 0.20 --zscore \
  --vgae-ckpt "$VGAE_CKPT" \
  --vgae-mean "$Z_MEAN" \
  --vgae-cov "$Z_COV" \
  --vgae-zbank "$Z_BANK" \
  --vgae-gate-stats "$OUT_ROOT/gate_stats.npz" \
  --vgae-gate off \
  --vgae-weight "$VGAE_WEIGHT" \
  --vgae-reward-mode "$VGAE_REWARD_MODE" \
  --gate-metric maha \
  --len-target 60 --len-lambda 0.05 \
  --ha-target 60 --ha-lambda 0.08 \
  --min-reward-tokens "$MIN_REWARD_TOKENS" --short-token-penalty "$SHORT_TOKEN_PENALTY" \
  --min-heavy-atoms "$MIN_HEAVY_ATOMS" --light-atom-penalty "$LIGHT_ATOM_PENALTY" \
  --invalid-penalty "$INVALID_PENALTY" \
  --clean-neutral-bonus "$CLEAN_NEUTRAL_BONUS" \
  --sa-bonus "$SA_BONUS" \
  --sa-bonus-threshold "$SA_BONUS_THRESHOLD" \
  --outdir "$OUT_ROOT/outputs" \
  --n-top-mols 1000

if [ ! -s "$OUT_ROOT/outputs/all_molecules.csv" ]; then
  echo "[ERROR] Analysis did not create all_molecules.csv: $OUT_ROOT/outputs/all_molecules.csv" >&2
  exit 3
fi

# 3.2 Add RDKit LogP parity
python ./code/add_rdkit_logp_and_parity.py \
  --csv "$OUT_ROOT/outputs/all_molecules.csv" \
  --out "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --plot "$OUT_ROOT/outputs/logp_parity.png" \
  --quiet-rdkit

# 3.3 Add RDKit MolMR parity
python ./code/add_rdkit_logp_and_parity.py \
  --csv "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --out "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --plot "$OUT_ROOT/outputs/molmr_parity.png" \
  --descriptor MolMR \
  --phys-col pred_MolMR \
  --rdkit-col rdkit_MolMR \
  --quiet-rdkit

# 3.4 Make Paper Figs
python "$PROJECT_ROOT/code/make_all_paper_figs.py" \
  --gen_csv "$OUT_ROOT/outputs/all_molecules.csv" \
  --train_csv "$TRAIN_CSV" \
  --samples "$SAMPLES" \
  --log "$PROJECT_ROOT/${SLURM_JOB_ID:-manual}.out" \
  --out_dir "$OUT_ROOT/outputs/paper_figs_all"

# 3.5 Radar Plot
python "$PROJECT_ROOT/code/radar_six_axes.py" \
  --csv "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --prop-cols homo pred_homo gap pred_gap MolMR pred_MolMR LogP pred_LogP \
  --manual-range homo -7.0 -4.0 gap 3 8 MolMR 0 200 LogP 0 15 SA 1 8 Reward 0 2.5 \
  --outdir "$OUT_ROOT/outputs" \
  --units homo eV gap eV MolMR a.u. LogP a.u. SA score Reward a.u. --dedup

# 3.6 Plot B
python "$PROJECT_ROOT/code/plt_b.py" \
  --train "$TRAIN_CSV" \
  --gen "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --train-col smiles --gen-col smiles \
  --train-mode smiles --gen-mode smiles \
  --out "$OUT_ROOT/outputs/figure_b_chemspace_gen.png"

# 3.7 Plot C-F
python "$PROJECT_ROOT/code/plt_c_f.py" \
  --train "$TRAIN_CSV" \
  --gen "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --outdir "$OUT_ROOT/outputs/" \
  --bins 50

echo "All jobs completed."
