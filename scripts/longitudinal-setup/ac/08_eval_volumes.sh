#!/bin/bash
#SBATCH --job-name=long08_evalvol
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=1-00:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long08_evalvol_%j.out
#SBATCH --error=logs/long08_evalvol_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# SIAM on the predictions (inputs = true follow-ups, already segmented, are skipped), Dice of
# prediction vs truth, volumes, then the volume-change analysis. Resubmit-safe (SIAM skips done files).
#   sbatch 08_eval_volumes.sh            (same EVAL_NAME / ROLES as 07)
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
EV=$L/$EVAL_NAME
ROLES_EV=${ROLES:-"test external_hc"}
[ -f "$EV/recon_manifest.csv" ] || { echo "no $EV/recon_manifest.csv: run 07 first"; exit 1; }
export OUT=$EV ROLES="$ROLES_EV" DICE_SETS="A"
D=$EV/dice

STAGE=select bash "$DICE_SH"
STAGE=seg bash "$DICE_SH"

source $BGP_VENV/bin/activate
python - "$D" <<'PY'
import sys, pandas as pd
d = sys.argv[1]
a = pd.read_csv(f"{d}/recon_manifest_selected.csv")
a.drop(columns=[c for c in ["input_seg_path"] if c in a.columns]).to_csv(f"{d}/manifest_A.csv", index=False)
PY
python - "$D/siamseg_labels_brain.json" <<'PY'
import json, sys
m = {"GM": 1, "WM": 2, "CSF": 3, "CSFv": 4, "cerGM": 5, "Thal": 6, "Pal": 7, "Put": 8, "Caud": 9,
     "Accu": 10, "Amyg": 11, "Hippo": 12}
json.dump({str(v): k for k, v in m.items()}, open(sys.argv[1], "w"), indent=1)
PY
# Dice of SIAM(prediction) vs SIAM(true follow-up), per condition
python $EVAL_SCRIPTS/dice_recon.py \
  --manifest "$D/manifest_A.csv" --out_dir "$D/A_pred_vs_truth" \
  --seg_suffix _siamseg --labels "$D/siamseg_labels_brain.json" \
  --internal_role ${INTERNAL_ROLE:-test} --n_boot 200 | tee "$D/A_pred_vs_truth.log"
# the volumes stage of dice_oldsplit.sh reads dice/A_siam_input_vs_recon
ln -sfn "$D/A_pred_vs_truth" "$D/A_siam_input_vs_recon"
deactivate
STAGE=volumes bash "$DICE_SH"

source $BGP_VENV/bin/activate
REF=("$E/dice/volumes_per_scan_label.csv")
[ -f "$E2/dice/volumes_per_scan_label.csv" ] && REF+=("$E2/dice/volumes_per_scan_label.csv")
python $CODE/analyze_predictions.py \
  --pred_volumes "$D/volumes_per_scan_label.csv" --pred_manifest "$EV/recon_manifest.csv" \
  --pairs "$EV/pairs_evaluated.csv" --ref_volumes "${REF[@]}" --ae_arm $ARM \
  ${AGE_BINS:+--age_bins $AGE_BINS} \
  --out_dir "$EV/analysis" | tee "$EV/analysis.log"
