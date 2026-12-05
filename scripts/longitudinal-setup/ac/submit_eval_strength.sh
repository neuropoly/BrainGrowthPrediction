#!/bin/bash
# Full test evaluation at one starting-noise level chosen with 10_sweep_strength.sh:
#   07 predictions -> 08 SIAM + volume analysis -> 09 figures, chained with dependencies.
# Usage (from this folder):   bash submit_eval_strength.sh 0.35
#   optional: NSAMP=5 bash submit_eval_strength.sh 0.35
# Output: $L/eval_s<level>/ (analysis.log, analysis/, figures/)
# 'pop' is left out: it has no starting scan, so it does not depend on the level (use eval_v1's).
# 3 samples x 5 conditions x 250 test pairs (+ chained pairs) ~ 4,000 images for SIAM, as for eval_v1;
# NSAMP=5 roughly doubles the SIAM time (08 may then need a resubmission: it skips finished files).
set -euo pipefail
S=${1:?give the starting-noise level, e.g. bash submit_eval_strength.sh 0.35}
NSAMP=${NSAMP:-3}
CONDS=${CONDS:-"edit nohist nohist_nocohort hist hist_masked nohist_chain"}
NAME=eval_s$S
mkdir -p logs
source "${CONFIG:-config.sh}"
[ -e "$L/$NAME/recon_manifest.csv" ] && echo "[note] $L/$NAME already has predictions; existing NIfTIs are kept"

p=$(EVAL_NAME=$NAME STRENGTH=$S NSAMP=$NSAMP CONDS="$CONDS" sbatch --parsable 07_predict.sh)
q=$(EVAL_NAME=$NAME sbatch --parsable --dependency=afterok:$p 08_eval_volumes.sh)
r=$(EVAL_NAME=$NAME sbatch --parsable --dependency=afterok:$q 09_plots.sh)
echo "strength $S ($NSAMP samples): predict $p -> SIAM + analysis $q -> figures $r"
echo "results: $L/$NAME/analysis.log  |  compare with: $L/eval_v1/analysis.log"
