#!/bin/bash
#SBATCH --job-name=long11_reanalyze
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-00:30
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long11_reanalyze_%j.out
#SBATCH --error=logs/long11_reanalyze_%j.err
# Re-run only the volume-change analysis of an existing evaluation (no sampling, no SIAM).
#   bash 11_reanalyze.sh                      (eval_v1, on the login node: ~1 min)
#   EVAL_NAME=eval_s0.35 bash 11_reanalyze.sh
#   sbatch 11_reanalyze.sh                    (same, as a job)
#   AGE_BINS="12 24 36 48 84" sbatch 11_reanalyze.sh   (custom starting-age bins; default: 12-month bins)
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5 2>/dev/null || true
source $BGP_VENV/bin/activate
EV=$L/$EVAL_NAME
[ -f "$EV/dice/volumes_per_scan_label.csv" ] || { echo "no volumes in $EV/dice: run 08 first"; exit 1; }

REF=("$E/dice/volumes_per_scan_label.csv")
[ -f "$E2/dice/volumes_per_scan_label.csv" ] && REF+=("$E2/dice/volumes_per_scan_label.csv")

python $CODE/analyze_predictions.py \
  --pred_volumes "$EV/dice/volumes_per_scan_label.csv" --pred_manifest "$EV/recon_manifest.csv" \
  --pairs "$EV/pairs_evaluated.csv" --ref_volumes "${REF[@]}" --ae_arm $ARM \
  ${AGE_BINS:+--age_bins $AGE_BINS} \
  --out_dir "$EV/analysis" | tee "$EV/analysis.log"
echo "[done] $EV/analysis.log"