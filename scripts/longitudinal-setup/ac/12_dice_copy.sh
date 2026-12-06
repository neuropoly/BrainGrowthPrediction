#!/bin/bash
#SBATCH --job-name=long12_dicecopy
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=0-06:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long12_dicecopy_%j.out
#SBATCH --error=logs/long12_dicecopy_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# Dice of the NO-CHANGE baseline, to put next to the Dice of the predictions (08 has no copy row).
# For every evaluated pair, the "prediction" is the starting scan itself:
#   copy        = preprocessed input of the start scan
#   copy_recon  = autoencoder reconstruction of the start scan (rendered like the predictions)
# each compared with SIAM(true follow-up), exactly as in 08. Writes nothing in eval_s0.8.
#   sbatch 12_dice_copy.sh                     (pairs from eval_s0.8)
#   SRC=eval_v1 sbatch 12_dice_copy.sh         (same pairs; result is identical)
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
SRC=${SRC:-eval_s0.8}
EV=$L/eval_copy_dice
D=$EV/dice
mkdir -p "$D"
[ -f "$L/$SRC/recon_manifest.csv" ] || { echo "missing $L/$SRC/recon_manifest.csv"; exit 1; }

source $BGP_VENV/bin/activate
MANS=("$E/recon_manifest.csv"); [ -f "$E2/recon_manifest.csv" ] && MANS+=("$E2/recon_manifest.csv")
python - "$L/$SRC/recon_manifest.csv" "$EV/recon_manifest.csv" "$ARM" "${MANS[@]}" <<'PY'
import sys, pandas as pd
src, out, arm, mans = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
p = pd.read_csv(src)
p = p[p.k == 0].drop_duplicates("pair_id")                       # one row per evaluated pair
ref = pd.concat([pd.read_csv(m) for m in mans], ignore_index=True)
key = "image_uid" if "image_uid" in ref.columns else "orig_image_uid"
inp = ref.drop_duplicates(key).set_index(key).input_path
rec = ref[ref.arm == arm].drop_duplicates(key).set_index(key).recon_path
p["start_uid"] = p.pair_id.str.split("__from__").str[1]
miss = sorted(set(p.start_uid) - set(inp.index)) + sorted(set(p.start_uid) - set(rec.index))
if miss:
    sys.exit(f"[error] {len(miss)} start scans not found in {mans}, e.g. {miss[:3]}")
rows = []
for cond, path in [("copy", inp), ("copy_recon", rec)]:
    q = p.copy()
    q["arm"] = cond
    q["recon_path"] = q.start_uid.map(path)
    q["image_uid"] = q.pair_id + "_" + cond
    rows.append(q.drop(columns="start_uid"))
pd.concat(rows).to_csv(out, index=False)
print(f"[copy] {len(p)} pairs x 2 baselines -> {out}")
PY
deactivate

export OUT=$EV ROLES="test external_hc" DICE_SETS="A"
STAGE=select bash "$DICE_SH"
STAGE=seg bash "$DICE_SH"          # SIAM; skips images already segmented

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
python $EVAL_SCRIPTS/dice_recon.py \
  --manifest "$D/manifest_A.csv" --out_dir "$D/A_copy_vs_truth" \
  --seg_suffix _siamseg --labels "$D/siamseg_labels_brain.json" \
  --internal_role test --n_boot 200 | tee "$D/A_copy_vs_truth.log"

echo
echo "== Dice vs true follow-up: no change and predictions =="
cat "$D/A_copy_vs_truth/dice_summary.csv"
grep -E "^(arm|nohist|hist|edit)," "$L/$SRC/dice/A_pred_vs_truth/dice_summary.csv" || true
