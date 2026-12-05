#!/bin/bash
# Full test evaluation at one starting-noise level chosen with 10_sweep_strength.sh:
#   07 predictions -> 08 SIAM + volume analysis -> 09 figures, chained with dependencies.
# Usage (from this folder):   bash submit_eval_strength.sh 0.35      (or: sbatch submit_eval_strength.sh 0.35)
#   optional: NSAMP=5 bash submit_eval_strength.sh 0.35
# Output: $L/eval_s<level>/ (analysis.log, analysis/, figures/)
# 'pop' is left out: it has no starting scan, so it does not depend on the level (use eval_v1's).
# Cohort-hidden and history-hidden runs are left out too (no effect in eval_v1); the *_self runs give the
# self-referenced change (nohist_diff, hist_diff) that cancels each region's generation bias.
# Strength 1.0 is allowed: it tests the self-referenced change alone, without starting from the scan.
# Default: 5 samples per pair, averaged in latent space and decoded once (DECODE_MEAN=1), as selected on
# validation: ~6 conditions x 256 pairs ~ 1,600 images for SIAM. DECODE_MEAN=0 decodes every sample.
set -euo pipefail
S=${1:?give the starting-noise level, e.g. bash submit_eval_strength.sh 0.35}
NSAMP=${NSAMP:-5}
DECODE_MEAN=${DECODE_MEAN:-1}   # 1 = decode the average of the NSAMP latents (what validation selected on)
CONDS=${CONDS:-"edit nohist nohist_self hist hist_self nohist_chain"}
NAME=eval_s$S
mkdir -p logs
source "${CONFIG:-config.sh}"
[ -e "$L/$NAME/recon_manifest.csv" ] && echo "[note] $L/$NAME already has predictions; existing NIfTIs are kept"

p=$(EVAL_NAME=$NAME STRENGTH=$S NSAMP=$NSAMP DECODE_MEAN=$DECODE_MEAN CONDS="$CONDS" sbatch --parsable 07_predict.sh)
q=$(EVAL_NAME=$NAME sbatch --parsable --dependency=afterok:$p 08_eval_volumes.sh)
r=$(EVAL_NAME=$NAME sbatch --parsable --dependency=afterok:$q 09_plots.sh)
echo "strength $S ($NSAMP samples, decode_mean=$DECODE_MEAN): predict $p -> SIAM + analysis $q -> figures $r"
echo "results: $L/$NAME/analysis.log  |  compare with: $L/eval_v1/analysis.log"