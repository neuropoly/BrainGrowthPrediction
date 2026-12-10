#!/bin/bash
#SBATCH --job-name=long14_growth
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-00:30
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long14_growth_%j.out
#SBATCH --error=logs/long14_growth_%j.err
# Population growth baseline (change predicted from age alone with training growth curves, chosen on val)
# vs no change and the diffusion model, on the pairs of one eval folder. CPU only, minutes.
#   EVAL_NAME=eval_s0.8 sbatch 14_growth_baseline.sh
# Output: $L/$EVAL_NAME/growth/ and $L/$EVAL_NAME/growth.log
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
EVAL_NAME=${EVAL_NAME:-eval_s0.8}
EV=$L/$EVAL_NAME
REF=("$E/dice/volumes_per_scan_label.csv")
[ -f "$E2/dice/volumes_per_scan_label.csv" ] && REF+=("$E2/dice/volumes_per_scan_label.csv")
BC=${BC:-$L/brainchart_median.csv}     # from export_brainchart.R (optional external reference)
BCARG=""; [ -f "$BC" ] && BCARG="--brainchart_csv $BC"
cd "$CODE"
python growth_baseline.py --ref_volumes "${REF[@]}" --ae_arm $ARM $BCARG \
  --change_csv "$EV/analysis/change_per_pair_label.csv" --out_dir "$EV/growth" | tee "$EV/growth.log"
