#!/bin/bash
#SBATCH --job-name=long02_volumes_trainval
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=1-00:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long02_volumes_%j.out
#SBATCH --error=logs/long02_volumes_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# SIAM on train/val inputs + reconstructions, Dice A, then volumes_per_scan_label.csv in $E2/dice.
# Envs: dice_oldsplit.sh switches to SIAM_VENV for SIAM and BGP_VENV for the rest (both exported
# from config.sh); the Dice step below runs in BGP_VENV.
# Reuses dice_oldsplit.sh stage by stage; the native-seg step (1b, sets B/C) is skipped:
# manifest_A is written here directly. Resubmit-safe: SIAM skips images already segmented.
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
export OUT=$E2 ROLES="train val" DICE_SETS="A"
# check both environments before the long SIAM run
( source $SIAM_VENV/bin/activate && command -v siam-pred >/dev/null ) \
  || { echo "siam-pred not found in $SIAM_VENV"; exit 1; }
( source $BGP_VENV/bin/activate && python -c "import bgp, pandas" ) \
  || { echo "bgp not importable in $BGP_VENV"; exit 1; }
D=$E2/dice

# 1. select scans + list of images to segment
STAGE=select bash "$DICE_SH"
# 2. SIAM on every input and reconstruction (GPU)
STAGE=seg bash "$DICE_SH"

# 3. Dice A (SIAM input vs SIAM recon) -- needed by the volumes stage
source $BGP_VENV/bin/activate
python - "$D" <<'PY'
import sys, pandas as pd
d = sys.argv[1]
a = pd.read_csv(f"{d}/recon_manifest_selected.csv")
a.drop(columns=[c for c in ["input_seg_path"] if c in a.columns]).to_csv(f"{d}/manifest_A.csv", index=False)
print(f"[manifest_A] {len(a)} rows, roles {a.role.value_counts().to_dict()}")
PY
python - "$D/siamseg_labels_brain.json" <<'PY'
import json, sys
m = {"GM": 1, "WM": 2, "CSF": 3, "CSFv": 4, "cerGM": 5, "Thal": 6, "Pal": 7, "Put": 8, "Caud": 9,
     "Accu": 10, "Amyg": 11, "Hippo": 12}
json.dump({str(v): k for k, v in m.items()}, open(sys.argv[1], "w"), indent=1)
PY
python $EVAL_SCRIPTS/dice_recon.py \
  --manifest "$D/manifest_A.csv" --out_dir "$D/A_siam_input_vs_recon" \
  --seg_suffix _siamseg --labels "$D/siamseg_labels_brain.json" \
  --internal_role val --n_boot 200 | tee "$D/A_siam_input_vs_recon.log"
deactivate

# 4. volumes (mL) per scan x label
STAGE=volumes bash "$DICE_SH"
echo "[done] $D/volumes_per_scan_label.csv"