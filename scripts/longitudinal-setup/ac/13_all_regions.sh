#!/bin/bash
#SBATCH --job-name=long13_regions
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-00:30
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long13_regions_%j.out
#SBATCH --error=logs/long13_regions_%j.err
# Results for ALL SIAM regions (not only GM / WM / ventricles), from volumes that 08 already computed:
# no new predictions, no new segmentation. Writes to separate folders, so the main analysis
# (analysis/, figures/, analysis.log, used for the paper's GM/WM/ventricle numbers) is not touched:
#   $L/$EVAL_NAME/analysis_allregions/   analysis_allregions.log
#   $L/$EVAL_NAME/figures_allregions/    fig_regions_*, fig_regions_by_age_*, table_regions_*.tex
#   EVAL_NAME=eval_s0.8 sbatch 13_all_regions.sh
#   EVAL_NAME=eval_v1   sbatch 13_all_regions.sh      (sampling from noise, for comparison)
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
EVAL_NAME=${EVAL_NAME:-eval_s0.8}
EV=$L/$EVAL_NAME
CONDS_PLOT=${CONDS_PLOT:-"nohist hist hist_diff"}
REF=("$E/dice/volumes_per_scan_label.csv")
[ -f "$E2/dice/volumes_per_scan_label.csv" ] && REF+=("$E2/dice/volumes_per_scan_label.csv")

# regions present in both the predictions' and the reference volumes
LABELS=$(python - "$EV/dice/volumes_per_scan_label.csv" "${REF[@]}" <<'PY'
import sys, pandas as pd
want = ["GM", "WM", "CSF", "CSFv", "cerGM", "Thal", "Pal", "Put", "Caud", "Accu", "Amyg", "Hippo"]
sets = [set(pd.read_csv(f, usecols=["label_name"]).label_name) for f in sys.argv[1:]]
common = set(sets[0]).intersection(set.union(*sets[1:]))
print(" ".join([l for l in want if l in common] + sorted(common - set(want) - {"background", "Background"})))
PY
)
echo "[regions] $LABELS"

python $CODE/analyze_predictions.py \
  --pred_volumes "$EV/dice/volumes_per_scan_label.csv" --pred_manifest "$EV/recon_manifest.csv" \
  --pairs "$EV/pairs_evaluated.csv" --ref_volumes "${REF[@]}" --ae_arm $ARM \
  --labels $LABELS ${AGE_BINS:+--age_bins $AGE_BINS} \
  --out_dir "$EV/analysis_allregions" > "$EV/analysis_allregions.log"
echo "[analysis] $EV/analysis_allregions.log (errors there are averaged over ALL regions)"

for c in $CONDS_PLOT; do
  echo; echo "== $c =="
  python $CODE/plot_regions.py --change_csv "$EV/analysis_allregions/change_per_pair_label.csv" \
    --out_dir "$EV/figures_allregions" --role test --cond $c
done
