#!/bin/bash
#SBATCH --job-name=gcn_tr_maha25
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
trap 'echo "[ERROR] gpu_ablation_maha_rl25.sh failed at line ${LINENO} with exit code $?." >&2' ERR
activate_conda generate310
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PYTHONUNBUFFERED=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"

RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/ablations/gcn_transformer_reinforce}"
cd "$RUN_ROOT"
ASSET_ROOT="${ASSET_ROOT:-$REPO_ROOT/assets/ablations/gcn_transformer_reinforce}"
export PYTHONPATH="$RUN_ROOT${PYTHONPATH:+:$PYTHONPATH}"

SEED=42
RL_STEPS="${RL_STEPS:-200000}"
OUT_NAME="gcn_transformer_reinforce_maha_rl25_s42"
OUT_ROOT="$RUN_ROOT/ckpts/$OUT_NAME"
SAMPLES="$OUT_ROOT/samples.selfies"

TRAIN_CSV="$RUN_ROOT/data/opv.csv"
VALID_SELFIES="$RUN_ROOT/data/opv_selfies_valid_seed42.csv"
GEN_CKPT="${GEN_CKPT:-$ASSET_ROOT/ckpts/gen_transformer_pretrain_seed42/final_step_1000000.pt}"
VGAE_CKPT="${VGAE_CKPT:-$ASSET_ROOT/ckpts/vgae_opv_4props_seed42.pt}"
CHEMPROP_MODEL="$SHARED_PREDICTOR_ROOT/chemprop_DPER0_cv5_new_6_seed42/fold_0/model_0/model.pt"
PREDICTOR_STATS="${PREDICTOR_STATS:-$ASSET_ROOT/ckpts/OPV_predictor_stats_seed42.json}"
Z_MEAN="${Z_MEAN:-$ASSET_ROOT/ckpts/z_stats_seed42/z_mean.npy}"
Z_COV="${Z_COV:-$ASSET_ROOT/ckpts/z_stats_seed42/z_cov.npy}"
Z_BANK="${Z_BANK:-$ASSET_ROOT/ckpts/z_stats_seed42/z_bank.npy}"

mkdir -p "$OUT_ROOT/outputs"

for required in "$GEN_CKPT" "$VGAE_CKPT" "$CHEMPROP_MODEL" "$PREDICTOR_STATS" "$Z_MEAN" "$Z_COV" "$Z_BANK" "$VALID_SELFIES" "$TRAIN_CSV"; do
  if [[ ! -s "$required" ]]; then
    echo "[preflight][error] missing required file: $required" >&2
    echo "[preflight][hint] Run ./gpu_pretrain.sh first, or override the corresponding path variable before submitting." >&2
    exit 1
  fi
done

echo "[preflight] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

python -m train_rl_multiobj \
  --vocab-csv "$VALID_SELFIES" --keep-header --seq-col 1 \
  --max-len 80 --hidden 256 --layers 1 --cell Transformer \
  --resume "$GEN_CKPT" \
  --z-dim 64 --z-source bank --z-bank "$Z_BANK" --vgae-ckpt "$VGAE_CKPT" \
  --predictor "$CHEMPROP_MODEL" \
  --predictor-stats "$PREDICTOR_STATS" \
  --targets homo gap MolMR LogP --goals min min max max --weights 0.3 0.3 0.30 0.20 --zscore \
  --iters "$RL_STEPS" --batch 32 --accum 1 --lr 2e-5 --cuda \
  --outdir "$OUT_ROOT" \
  --vgae-mean "$Z_MEAN" \
  --vgae-cov "$Z_COV" \
  --vgae-zbank "$Z_BANK" \
  --vgae-gate off \
  --vgae-warmup 1000 --vgae-weight 0.08 \
  --vgae-reward-mode hinge_norm \
  --invalid-penalty -1000.0 \
  --clean-neutral-bonus 0.0 --sa-bonus 0.0 --sa-bonus-threshold 5.0 \
  --save-samples "$SAMPLES" --sample-every 32 --sample-count 64 \
  --save-every 10000 \
  --len-target 60 --len-lambda 0.05 --ha-target 60 --ha-lambda 0.08 \
  --min-reward-tokens 44 --short-token-penalty 0.045 \
  --min-heavy-atoms 30 --light-atom-penalty 0.100 \
  --min-len 34 --no-repeat-ngram 3 --repeat-penalty 1.3 \
  --entropy-coef 0.014   --kl-coef 0.08 --eos-bias 0.75 --temp 1.06 --top-p 0.89 \
  --unique-bonus 0.2 \
  --dupe-penalty 0.25 --dupe-escalate --dupe-window 4000 \
  --offline-csv "$VALID_SELFIES" \
  --offline-col selfies \
  --pulse-every 1 --pulse-k 5 \
  --pulse-sup-weight 1.0 \
  --sample-hard-gate --sample-report \
  --gate-metric maha \
  --gate-calibrate-teacher \
  --gate-tighten-q 0.3 \
  --heur-weight 0 \
  --teacher-pass-cover 1 \
  --dupe-canonical \
  --sample-mode new \
  --seed "$SEED"

echo "Training finished. Starting analysis..."

if [[ ! -s "$SAMPLES" ]]; then
  echo "[train][error] missing or empty samples file: $SAMPLES" >&2
  exit 2
fi

python "$RUN_ROOT/code/analyze_selfies_sa_reward.py" \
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
  --vgae-weight 0.08 \
  --vgae-reward-mode hinge_norm \
  --gate-metric maha \
  --len-target 60 --len-lambda 0.05 \
  --ha-target 60 --ha-lambda 0.08 \
  --min-reward-tokens 44 --short-token-penalty 0.045 \
  --min-heavy-atoms 30 --light-atom-penalty 0.100 \
  --invalid-penalty -1000.0 \
  --clean-neutral-bonus 0.0 \
  --sa-bonus 0.0 \
  --sa-bonus-threshold 5.0 \
  --outdir "$OUT_ROOT/outputs" \
  --n-top-mols 1000

if [[ ! -s "$OUT_ROOT/outputs/all_molecules.csv" ]]; then
  echo "[analysis][error] missing analysis output: $OUT_ROOT/outputs/all_molecules.csv" >&2
  exit 3
fi

python "$RUN_ROOT/code/add_rdkit_logp_and_parity.py" \
  --csv "$OUT_ROOT/outputs/all_molecules.csv" \
  --out "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --plot "$OUT_ROOT/outputs/logp_parity.png" \
  --quiet-rdkit

python "$RUN_ROOT/code/add_rdkit_logp_and_parity.py" \
  --csv "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --out "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --plot "$OUT_ROOT/outputs/molmr_parity.png" \
  --descriptor MolMR \
  --phys-col pred_MolMR \
  --rdkit-col rdkit_MolMR \
  --quiet-rdkit

python "$RUN_ROOT/code/make_all_paper_figs.py" \
  --gen_csv "$OUT_ROOT/outputs/all_molecules.csv" \
  --train_csv "$TRAIN_CSV" \
  --samples "$SAMPLES" \
  --log "$RUN_ROOT/${SLURM_JOB_ID:-manual}.out" \
  --out_dir "$OUT_ROOT/outputs/paper_figs_all"

python "$RUN_ROOT/code/radar_six_axes.py" \
  --csv "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --prop-cols homo pred_homo gap pred_gap MolMR pred_MolMR LogP pred_LogP \
  --manual-range homo -7.0 -4.0 gap 3 8 MolMR 0 200 LogP 0 15 SA 1 8 Reward 0 2.5 \
  --outdir "$OUT_ROOT/outputs" \
  --units homo eV gap eV MolMR a.u. LogP a.u. SA score Reward a.u. --dedup

python "$RUN_ROOT/code/plt_b.py" \
  --train "$TRAIN_CSV" \
  --gen "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --train-col smiles --gen-col smiles \
  --train-mode smiles --gen-mode smiles \
  --out "$OUT_ROOT/outputs/figure_b_chemspace_gen.png"

python "$RUN_ROOT/code/plt_c_f.py" \
  --train "$TRAIN_CSV" \
  --gen "$OUT_ROOT/outputs/all_molecules_physical_with_rdkit.csv" \
  --outdir "$OUT_ROOT/outputs/" \
  --bins 50

echo "All jobs completed."
