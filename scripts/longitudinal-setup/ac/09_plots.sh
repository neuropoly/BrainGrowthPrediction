#!/bin/bash
#SBATCH --job-name=long09_plots
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-00:30
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long09_plots_%j.out
#SBATCH --error=logs/long09_plots_%j.err
# Paper figures (PDF + PNG) and LaTeX tables from $L/$EVAL_NAME/analysis -> $L/$EVAL_NAME/figures
#   sbatch 09_plots.sh                          (eval_v1, main model = hist)
#   EVAL_NAME=eval_vol MAIN=hist_oracle sbatch 09_plots.sh
# Small enough to run on the login node too:  bash 09_plots.sh
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
EV=$L/$EVAL_NAME
MAIN=${MAIN:-hist}
for role in test external_hc; do
  extra=""; [ "$role" = external_hc ] && extra="--no_examples"
  python $CODE/plot_results.py --analysis_dir "$EV/analysis" --eval_dir "$EV" \
    --ae_recon_dir "$E/recon_nifti/$ARM" --role $role --main_cond $MAIN \
    --out_dir "$EV/figures" $extra
done
echo "[done] $EV/figures"
