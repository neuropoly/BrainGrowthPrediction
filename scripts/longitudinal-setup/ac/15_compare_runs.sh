#!/bin/bash
#SBATCH --job-name=long15_compare
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-00:30
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long15_compare_%j.out
#SBATCH --error=logs/long15_compare_%j.err
# Matched ablation, once eval_s1.0 is done (bash submit_eval_strength.sh 1.0):
#   noise + K=5 latent averaging (s10)  vs  child's latent + K=5 (s08)  vs  noise + K=3 volume averaging (v1)
# separates the effect of averaging from the effect of starting from the child's latent. CPU only.
#   sbatch 15_compare_runs.sh
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
A=analysis/change_per_pair_label.csv
OUT=$L/compare_s10_s08
mkdir -p "$OUT"
cd "$CODE"
python compare_evals.py --runs s08=$L/eval_s0.8/$A s10=$L/eval_s1.0/$A v1=$L/eval_v1/$A \
  --show s08:copy v1:nohist v1:hist s10:nohist s10:hist s08:nohist s08:hist v1:nohist_chain s10:nohist_chain s08:nohist_chain s10:hist_diff s08:hist_diff s08:ae_roundtrip \
  --compare s10:nohist,v1:nohist s10:hist,v1:hist s08:nohist,s10:nohist s08:hist,s10:hist \
            s10:nohist,s08:copy s10:hist,s08:copy s10:nohist_chain,s08:nohist_chain s10:hist_diff,s08:copy \
  --out_dir "$OUT" | tee "$OUT/compare.log"
