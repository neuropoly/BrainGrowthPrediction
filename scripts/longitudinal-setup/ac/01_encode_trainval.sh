#!/bin/bash
#SBATCH --job-name=long01_encode_trainval
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=15G
#SBATCH --time=0-06:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long01_encode_%j.out
#SBATCH --error=logs/long01_encode_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# Writes preprocessed inputs + baseline_pre reconstructions of TRAIN and VAL scans as NIfTI
# (only so SIAM can measure their volumes; latents themselves are reused from $E).
# Resumes from $E2/encode_progress.pkl if requeued.
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
mkdir -p "$E2"

python $EVAL_SCRIPTS/eval_autoencoder.py \
  --dataset_csv "$CSV" \
  --out_dir "$E2" \
  --stage encode \
  --cache_dir $HOME/scratch/bgp/ae_cache \
  --num_workers 6 \
  --runs $ARM=$AE_RUN \
  --save_recon_roles train val \
  --metric_roles val

echo "[done] $(grep -c . $E2/recon_manifest.csv) manifest lines in $E2/recon_manifest.csv"
