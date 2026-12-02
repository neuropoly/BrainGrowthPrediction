#!/bin/bash
#SBATCH --job-name=latent_fig
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=0-02:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/latent_fig_%j.out
#SBATCH --error=logs/latent_fig_%j.err
# -----------------------------------------------------------------------------
# Paper figure fig:latents: where the external cohorts fall relative to the internal cohorts in
# the frozen latents (CPU only, no re-encoding), for three sets of models:
#   baseline: baseline_scratch baseline_pre frozen_pretrained
#   adv:      adv_scratch      adv_pre      frozen_pretrained
#   aug:      aug_scratch      aug_pre      frozen_pretrained
# Single evaluation folder $EVAL (eval_autoencoder_final.sh), passed as both --internal_dir and
# --external_dir. Outputs in $OUT_DIR/<set>/ (fig_latents, fig_latents_sites, latent_neighbours*.csv),
# plus copies $OUT_DIR/fig_latents_<set>.png/.pdf and fig_latents_sites_<set>.png/.pdf.
# -----------------------------------------------------------------------------
set -euo pipefail

# ======================= EDIT THESE ==========================================
ANALY_DIR=/home/andim/BrainGrowthPrediction/scripts/evaluate        # where plot_latents_paper.py lives
EVAL=$HOME/scratch/bgp/eval_all8_oldsplit
SPLITS=/home/andim/projects/def-bedelb/andim/brlp-data/splits_old/datasets_splits_eval.csv
OUT_DIR=$EVAL/paper_figures
declare -A SETS=(
  [baseline]="baseline_scratch baseline_pre frozen_pretrained"
  [adv]="adv_scratch adv_pre frozen_pretrained"
  [aug]="aug_scratch aug_pre frozen_pretrained"
)
SET_ORDER="baseline adv aug"                                      # which sets to draw, in this order
SHOW_ROLES="test val"                                             # internal scans drawn (add train for more)
VENDOR_CSVS="$SPLITS"                                             # scan-level: dataset + image_uid
COHORT_VENDOR="hc-new-england=Siemens"                            # only fills scans still unknown
BARS_BY=cohort                                                    # cohort | vendor
SITE_COL=site                                                     # splits external cohorts by site (site | scanner_key)
# =============================================================================

module load StdEnv/2023 2>/dev/null || true
module load python/3.11.5 2>/dev/null || true
source /home/andim/venvs/bgp/bin/activate
mkdir -p logs "$OUT_DIR"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

[ -f "$EVAL/latent_index.csv" ] || { echo "[error] $EVAL/latent_index.csv not found"; exit 1; }
for s in $SET_ORDER; do
  for a in ${SETS[$s]}; do
    [ -f "$EVAL/latents_$a.npy" ] || { echo "[error] $EVAL/latents_$a.npy not found (set $s)"; exit 1; }
  done
done
if [ -d "$EVAL/fix_shared_ids" ]; then
  echo "[error] $EVAL/fix_shared_ids exists: not needed with unique scan_ids; move it away"; exit 1
fi

python - "$EVAL" <<'PY'
import sys, numpy as np, pandas as pd
d = sys.argv[1]
i = pd.read_csv(f"{d}/latent_index.csv")
print("[check] roles:", i.role.value_counts().to_dict())
assert (i.role == "train").any(), "no training scans in the run"
ext = i[i.role.isin(["external_tbi", "external_hc"])]
print("[check] external scans per cohort:", ext.dataset.value_counts().to_dict())
z = np.load(f"{d}/latents_baseline_pre.npy", mmap_mode="r")
assert z.shape[0] == len(i), f"latents {z.shape[0]} rows vs index {len(i)}"
PY

for s in $SET_ORDER; do
  echo "===== set $s: ${SETS[$s]} ====="
  mkdir -p "$OUT_DIR/$s"
  python "$ANALY_DIR/plot_latents_paper.py" \
    --internal_dir "$EVAL" --external_dir "$EVAL" --splits_csv "$SPLITS" \
    --out_dir "$OUT_DIR/$s" --arms ${SETS[$s]} --show_roles $SHOW_ROLES \
    --vendor_csv $VENDOR_CSVS --cohort_vendor $COHORT_VENDOR --bars_by "$BARS_BY" --site_col "$SITE_COL"
  for f in fig_latents fig_latents_sites; do                      # tagged copies, side by side in $OUT_DIR
    for e in png pdf; do
      [ -f "$OUT_DIR/$s/$f.$e" ] && cp "$OUT_DIR/$s/$f.$e" "$OUT_DIR/${f}_${s}.$e"
    done
  done
done

echo "[done] $OUT_DIR/fig_latents_{baseline,adv,aug}.png, fig_latents_sites_{baseline,adv,aug}.png"