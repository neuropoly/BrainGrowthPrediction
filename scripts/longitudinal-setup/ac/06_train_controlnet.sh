#!/bin/bash
#SBATCH --job-name=long06_cnet
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=1-00:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long06_cnet_%j.out
#SBATCH --error=logs/long06_cnet_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# Stage 2: ControlNet on pairs, on the frozen stage-1 model. Resubmits itself until DONE.
#   main model (optional history):  sbatch 06_train_controlnet.sh
#   ablation, start scan only:      HIST=0 sbatch 06_train_controlnet.sh
#   on the volume-aware stage 1:    PAIRS=<L>/pairs_vol.csv LDM=<L>/ldm_vol OUT_DIR=<L>/cnet_vol sbatch 06_train_controlnet.sh
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
HIST=${HIST:-1}
LDM=${LDM:-$LDM_DIR}
PAIRS=${PAIRS:-$L/pairs.csv}
if [ "$HIST" = 1 ]; then OUT_DIR=${OUT_DIR:-$CNET_DIR}; EXTRA=""; else OUT_DIR=${OUT_DIR:-$CNET_NOHIST_DIR}; EXTRA="--no_history"; fi
mkdir -p "$OUT_DIR"
[ -f "$OUT_DIR/DONE" ] && { echo "already done: $OUT_DIR"; exit 0; }
[ -f "$LDM/best.pt" ] || { echo "no stage-1 model in $LDM"; exit 1; }

python $CODE/train_controlnet.py \
  --pairs_csv "$PAIRS" --covariates "$L/conditioning_variables.txt" \
  --ldm_dir "$LDM" --out_dir "$OUT_DIR" $EXTRA \
  --p_hist 0.5 --batch_size 16 --lr 2.5e-5 --min_epochs 100 --patience 50 --n_epochs 1000 \
  --num_workers 4 --max_hours 23 $WANDB_FLAG

if [ ! -f "$OUT_DIR/DONE" ]; then
  echo "[resubmit] not finished; continuing from last.pt"
  HIST=$HIST LDM=$LDM PAIRS=$PAIRS OUT_DIR=$OUT_DIR sbatch "${SLURM_SUBMIT_DIR:-.}/06_train_controlnet.sh"
fi