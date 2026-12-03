#!/bin/bash
#SBATCH --job-name=long05_ldm
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=1-00:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long05_ldm_%j.out
#SBATCH --error=logs/long05_ldm_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# Stage 1: latent diffusion on single scans. Resumes from $OUT_DIR/last.pt and resubmits itself
# until early stopping writes $OUT_DIR/DONE.
#   first run (no train volumes yet):        sbatch 05_train_ldm.sh
#   fine-tune once volumes exist:  SCANS=<L>/scans_vol.csv OUT_DIR=<L>/ldm_vol INIT=<L>/ldm/best.pt sbatch 05_train_ldm.sh
# GPU line: use the same one as your autoencoder training jobs if h100:1 is not the right name.
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
OUT_DIR=${OUT_DIR:-$LDM_DIR}
INIT=${INIT:-}
SCANS=${SCANS:-$L/scans.csv}
mkdir -p "$OUT_DIR"
[ -f "$OUT_DIR/DONE" ] && { echo "already done: $OUT_DIR"; exit 0; }

python $CODE/train_ldm.py \
  --scans_csv "$SCANS" --covariates "$L/conditioning_variables.txt" --out_dir "$OUT_DIR" \
  ${INIT:+--init_ckpt "$INIT"} \
  --batch_size 16 --lr 2.5e-5 --min_epochs 100 --patience 50 --n_epochs 1000 \
  --num_workers 4 --max_hours 23 $WANDB_FLAG

if [ ! -f "$OUT_DIR/DONE" ]; then
  echo "[resubmit] not finished; continuing from last.pt"
  OUT_DIR=$OUT_DIR INIT=$INIT SCANS=$SCANS sbatch "${SLURM_SUBMIT_DIR:-.}/05_train_ldm.sh"
fi