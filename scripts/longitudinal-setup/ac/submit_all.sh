#!/bin/bash
# Submit the chain: 01 encode -> 02 SIAM volumes -> 03 export with volumes (scans_vol.csv, pairs_vol.csv) -> 04 check.
# Also submits an early 03 now (no train/val volumes yet) so stage-1 training can start today.
# Run from the folder holding these scripts:  bash submit_all.sh
set -euo pipefail
mkdir -p logs
j0=$(sbatch --parsable 03_export_pairs.sh)
j1=$(sbatch --parsable 01_encode_trainval.sh)
j2=$(sbatch --parsable --dependency=afterok:$j1 02_volumes_trainval.sh)
j3=$(TAG=_vol sbatch --parsable --dependency=afterok:$j2 03_export_pairs.sh)
j4=$(sbatch --parsable --dependency=afterok:$j0 04_check_latent.sh)
echo "early export $j0 | encode $j1 -> volumes $j2 -> export $j3 | check $j4"