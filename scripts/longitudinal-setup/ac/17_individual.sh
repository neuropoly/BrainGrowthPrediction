#!/bin/bash
#SBATCH --job-name=long17_indiv
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-01:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long17_indiv_%j.out
#SBATCH --error=logs/long17_indiv_%j.err
# Statistical baseline (chart + the child's own volumes and previous growth rate) and shrinkage of the
# diffusion model towards the chart / the statistical baseline, on the test pairs of eval_s0.8. CPU, minutes.
#   sbatch 17_individual.sh                       lambda by 5-fold CV over test children (exploratory)
#   VAL=1 sbatch 17_individual.sh                 lambda fitted on eval_val_s0.8 (run_individual.sh)
# Output: $L/eval_s0.8/individual[_val]/ and individual[_val].log
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
EV=$L/${EVAL_NAME:-eval_s0.8}
REF=("$E/dice/volumes_per_scan_label.csv")
[ -f "$E2/dice/volumes_per_scan_label.csv" ] && REF+=("$E2/dice/volumes_per_scan_label.csv")
TAG=""; VALARG=""
if [ "${VAL:-0}" = 1 ]; then
  TAG="_val"; VALARG="--val_change $L/eval_val_s0.8/analysis/change_per_pair_label.csv"
fi
cd "$CODE"
python individual_baselines.py --ref_volumes "${REF[@]}" --ae_arm $ARM \
  --test_change "$EV/analysis/change_per_pair_label.csv" $VALARG --per_age \
  --out_dir "$EV/individual$TAG" | tee "$EV/individual$TAG.log"
