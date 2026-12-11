#!/bin/bash
# Submits every run needed for the revised paper, with dependencies, and packs the results in one file:
#   1. population baselines (growth curves + BrainChart) on eval_s0.8 and eval_v1        (CPU, minutes)
#   2. matched ablation: noise + K=5 latent mean (eval_s1.0): predict -> SIAM + analysis -> figures,
#      then the cross-run comparison with eval_s0.8 / eval_v1                               (GPU)
#   3. K=20 test on validation at s = 0.8, 0.9, 1.0 (latents only), then its summary table  (GPU)
#   4. when everything has ended (even if a job failed): $L/ipmi_new_results.tgz
# Run from this folder (it only submits jobs):   bash run_new_results.sh
# Needs: $L/brainchart_median.csv (export_brainchart.R) for the BrainChart reference (skipped if absent).
set -euo pipefail
source "${CONFIG:-config.sh}"
mkdir -p logs
ACC=def-bedelb
CONDS_S10="nohist nohist_self hist hist_self nohist_chain"
K20_LEVELS="0.8 0.9 1.0"
[ -f "$L/brainchart_median.csv" ] || echo "[note] $L/brainchart_median.csv not found: BrainChart reference skipped"

# 1. population baselines
g1=$(EVAL_NAME=eval_s0.8 sbatch --parsable 14_growth_baseline.sh)
g2=$(EVAL_NAME=eval_v1   sbatch --parsable 14_growth_baseline.sh)

# 2. matched ablation (same chain as submit_eval_strength.sh 1.0) + comparison across runs
p=$(EVAL_NAME=eval_s1.0 STRENGTH=1.0 NSAMP=5 DECODE_MEAN=1 CONDS="$CONDS_S10" sbatch --parsable 07_predict.sh)
q=$(EVAL_NAME=eval_s1.0 sbatch --parsable --dependency=afterok:$p 08_eval_volumes.sh)
r=$(EVAL_NAME=eval_s1.0 sbatch --parsable --dependency=afterok:$q 09_plots.sh)
c=$(sbatch --parsable --dependency=afterok:$q 15_compare_runs.sh)

# 3. K=20 on validation, then the summary table
kj=""
for s in $K20_LEVELS; do
  j=$(EVAL_NAME=val_K20_s$s ROLES=val NO_DECODE=1 NSAMP=20 STRENGTH=$s CONDS="hist" sbatch --parsable 07_predict.sh)
  kj="$kj:$j"
done
ks=$(sbatch --parsable --dependency=afterok$kj --account=$ACC --time=0-00:15 --mem=4G --cpus-per-task=1 \
      --job-name=long_k20sum --output=logs/long_k20sum_%j.out \
      --wrap="cd $PWD && PREFIX=val_K20_s LEVELS='$K20_LEVELS' bash 10_sweep_strength.sh summary > $L/val_K20_summary.txt 2>&1")

# 4. pack whatever exists once everything has ended (afterany: also after a failure)
PACK="cd $L && ls -d eval_s0.8/growth.log eval_s0.8/growth/growth_*.csv eval_v1/growth.log \
  eval_s1.0/analysis.log eval_s1.0/figures/table_main.tex compare_s10_s08/compare.log compare_s10_s08/*.csv \
  val_K20_summary.txt 2>/dev/null > .pack_list; tar czf ipmi_new_results.tgz -T .pack_list && \
  echo packed: && cat .pack_list"
t=$(sbatch --parsable --dependency=afterany:$g1:$g2:$r:$c:$ks --account=$ACC --time=0-00:10 --mem=1G \
      --cpus-per-task=1 --job-name=long_pack --output=logs/long_pack_%j.out --wrap="$PACK")

echo "population baselines: $g1 $g2"
echo "eval_s1.0: predict $p -> SIAM + analysis $q -> figures $r ; comparison $c"
echo "K=20 validation: ${kj#:} -> summary $ks"
echo "pack: $t   ->   $L/ipmi_new_results.tgz  (list in logs/long_pack_$t.out)"
