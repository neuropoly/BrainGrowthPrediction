#!/bin/bash
#SBATCH --job-name=adv_sweep_eval
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-12:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/adv_sweep_eval_%j.out
#SBATCH --error=logs/adv_sweep_eval_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# -----------------------------------------------------------------------------
# STEP C (after all step-B runs finished): encode train / val / test with every checkpoint at epoch 149 (the same
# point for the sweep and the paper's baseline_pre / adv_pre), then the paper's probes and SSIM.
# Resubmit-safe: models whose latents_<name>.npy already exists are not re-encoded.
# Then the frozen-head diagnostic (step A's script) on the NEW latents: what can a fresh adversary still read?
# Outputs in $OUT: adv_sweep_eval.csv, ssim_per_scan.csv, latents_<name>.npy, latent_index.csv, adv_head_probe/
# -----------------------------------------------------------------------------
set -euo pipefail

# ======================= EDIT THESE ==========================================
SCRIPTS=/home/andim/BrainGrowthPrediction/scripts/adv_sweep
TRAIN_PY=/home/andim/BrainGrowthPrediction/scripts/adv_sweep/train_autoencoder.py
SPLITS_CSV=/home/andim/projects/def-bedelb/andim/brlp-data/splits_old/datasets_splits_eval.csv    # same as training
BASE=$HOME/scratch/bgp
PAPER=$BASE/ae_midl                          # the paper's runs: <arm>_pretrained_s0
SWEEP=$BASE/adv_sweep
OUT=$BASE/adv_sweep_eval
EPOCH_CKPT=autoencoder-ep-149.pth
# =============================================================================

module load StdEnv/2023 python/3.11.5 2>/dev/null || true
source /home/andim/venvs/bgp/bin/activate
mkdir -p logs "$OUT"

CKPTS=(baseline_pre=$PAPER/baseline_pretrained_s0/$EPOCH_CKPT adv_pre=$PAPER/adv_pretrained_s0/$EPOCH_CKPT)
for d in "$SWEEP"/*/; do
  n=$(basename "$d")
  if [ -f "$d/$EPOCH_CKPT" ]; then CKPTS+=("$n=$d$EPOCH_CKPT"); else echo "[skip] $n: no $EPOCH_CKPT (not finished?)"; fi
done
for kv in "${CKPTS[@]}"; do
  [ -f "${kv#*=}" ] || { echo "[error] ${kv#*=} not found"; exit 1; }
done
printf '[ckpt] %s\n' "${CKPTS[@]}"

python "$SCRIPTS/eval_adv_sweep.py" --splits_csv "$SPLITS_CSV" --out_dir "$OUT" --ckpt "${CKPTS[@]}"

NAMES=$(for kv in "${CKPTS[@]}"; do echo -n "${kv%%=*} "; done)
python "$SCRIPTS/probe_adversary_head.py" --eval_dir "$OUT" --train_py "$TRAIN_PY" \
  --arms $NAMES --heads conv mlp linear --epochs 60 --seeds 3 --out_dir "$OUT/adv_head_probe"

echo "[done] $OUT/adv_sweep_eval.csv"
