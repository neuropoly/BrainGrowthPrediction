#!/bin/bash
# Individual-prediction analyses (bash run_individual.sh; it only submits jobs):
#   now:   statistical baseline + shrinkage with lambda from cross-validation on test children  (CPU, minutes)
#   then:  model predictions on VALIDATION pairs at s=0.8 (K=5 latent mean) -> SIAM + volume analysis,
#          then shrinkage with lambda fitted on validation (the version to report)
set -euo pipefail
source "${CONFIG:-config.sh}"
mkdir -p logs
i0=$(sbatch --parsable 17_individual.sh)
p=$(EVAL_NAME=eval_val_s0.8 ROLES=val STRENGTH=0.8 NSAMP=5 DECODE_MEAN=1 CONDS="nohist hist" sbatch --parsable 07_predict.sh)
q=$(EVAL_NAME=eval_val_s0.8 ROLES=val INTERNAL_ROLE=val sbatch --parsable --dependency=afterok:$p 08_eval_volumes.sh)
i1=$(VAL=1 sbatch --parsable --dependency=afterok:$q 17_individual.sh)
echo "individual (CV lambda): $i0 -> $L/eval_s0.8/individual.log"
echo "validation predictions: predict $p -> SIAM + analysis $q -> individual (val lambda) $i1 -> $L/eval_s0.8/individual_val.log"
