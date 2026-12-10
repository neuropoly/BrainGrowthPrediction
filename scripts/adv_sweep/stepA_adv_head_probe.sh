#!/bin/bash
#SBATCH --job-name=adv_head_probe
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0-03:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/adv_head_probe_%j.out
#SBATCH --error=logs/adv_head_probe_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# -----------------------------------------------------------------------------
# STEP A (no training): could the adversary have beaten the prior-only classifier at all?
# Trains the training script's own SiteHead (conv = the paper's head, mlp, linear) ALONE on the frozen latents
# already saved in eval_all8_oldsplit, and compares its cross-entropy with the prior (1.416 nats).
# Outputs in $OUT: fig_adv_head.png/.pdf, adv_head_summary.csv (column beats_prior_val), adv_head_curves.csv
# -----------------------------------------------------------------------------
set -euo pipefail

# ======================= EDIT THESE ==========================================
SCRIPTS=/home/andim/BrainGrowthPrediction/scripts/adv_sweep           # this folder (all step scripts)
TRAIN_PY=/home/andim/BrainGrowthPrediction/scripts/adv_sweep/train_autoencoder.py   # patched v2 (SiteHead is read from it)
EVAL=$HOME/scratch/bgp/eval_all8_oldsplit
OUT=${OUT:-$EVAL/adv_head_probe}                 # replaces: OUT=$EVAL/adv_head_probe
HEADS=${HEADS:-conv mlp linear}
EXTRA=${EXTRA:-}
ARMS="frozen_pretrained baseline_pre adv_pre baseline_scratch adv_scratch"
# =============================================================================

module load StdEnv/2023 python/3.11.5 2>/dev/null || true
source /home/andim/venvs/bgp/bin/activate
mkdir -p logs "$OUT"

python "$SCRIPTS/probe_adversary_head.py" --eval_dir "$EVAL" --train_py "$TRAIN_PY" \
  --arms $ARMS --heads $HEADS $EXTRA --epochs 60 --seeds 3 --out_dir "$OUT"

echo "[done] $OUT/adv_head_summary.csv"
