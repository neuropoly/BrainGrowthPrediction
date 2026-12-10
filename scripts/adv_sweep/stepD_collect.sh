#!/bin/bash
# -----------------------------------------------------------------------------
# STEP D (login node: needs internet for the W&B API; takes a minute; run with `bash`, not sbatch)
# One table (adv_sweep_summary.csv/.tex) and one figure (fig_adv_sweep.png/.pdf) in $OUT:
#   did each adversary beat the prior during training, and the cohort / scanner probes, age MAE and SSIM.
# -----------------------------------------------------------------------------
set -euo pipefail

# ======================= EDIT THESE ==========================================
SCRIPTS=/home/andim/BrainGrowthPrediction/scripts/adv_sweep
BASE=$HOME/scratch/bgp
OUT=$BASE/adv_sweep_eval
WANDB_ENTITY=adimitri           # the user or team that owns the ae-midl projects
# =============================================================================

module load StdEnv/2023 python/3.11.5 2>/dev/null || true
source /home/andim/venvs/bgp/bin/activate

RUNS=(baseline_pre=$BASE/ae_midl/baseline_pretrained_s0 adv_pre=$BASE/ae_midl/adv_pretrained_s0)
for d in "$BASE"/adv_sweep/*/; do RUNS+=("$(basename "$d")=$d"); done

python "$SCRIPTS/collect_adv_sweep.py" --eval_csv "$OUT/adv_sweep_eval.csv" --out_dir "$OUT" \
  --run "${RUNS[@]}" --wandb_entity "$WANDB_ENTITY"
