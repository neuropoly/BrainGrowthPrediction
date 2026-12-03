#!/bin/bash
# Stage 1 now (on the early scans.csv, volumes missing for training scans), then both ControlNets
# once stage 1 has a best.pt. Run after the early 03_export_pairs job has finished:  bash submit_train.sh
# Note: 05/06 resubmit themselves; the dependency below waits only for the FIRST stage-1 job, which is
# enough for a usable best.pt. Resubmit 06 later if you want it on the final stage-1 checkpoint.
set -euo pipefail
source "${CONFIG:-config.sh}"
mkdir -p logs
[ -f "$L/scans.csv" ] || { echo "run 03_export_pairs.sh first ($L/scans.csv missing)"; exit 1; }
j1=$(sbatch --parsable 05_train_ldm.sh)
j2=$(sbatch --parsable --dependency=afterany:$j1 06_train_controlnet.sh)
j3=$(HIST=0 sbatch --parsable --dependency=afterany:$j1 06_train_controlnet.sh)
echo "stage 1: $j1 | ControlNet with history: $j2 | ControlNet start only: $j3"
