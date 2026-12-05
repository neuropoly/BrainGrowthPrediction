#!/bin/bash
# 1) quick checkpoint check on VALIDATION pairs (latent metrics only, best.pt vs last.pt)
# 2) full evaluation on test + MASiVar with best.pt: predictions -> SIAM -> volume-change analysis
# Run from this folder:  bash submit_eval.sh
set -euo pipefail
mkdir -p logs
v1=$(EVAL_NAME=val_best ROLES=val NO_DECODE=1 NSAMP=1 sbatch --parsable 07_predict.sh)
v2=$(EVAL_NAME=val_last ROLES=val NO_DECODE=1 NSAMP=1 LDM_CKPT=last.pt CNET_CKPT=last.pt sbatch --parsable 07_predict.sh)
p=$(EVAL_NAME=eval_v1 sbatch --parsable 07_predict.sh)
q=$(EVAL_NAME=eval_v1 sbatch --parsable --dependency=afterok:$p 08_eval_volumes.sh)
echo "val best.pt $v1 | val last.pt $v2 | predict $p -> SIAM + analysis $q"
