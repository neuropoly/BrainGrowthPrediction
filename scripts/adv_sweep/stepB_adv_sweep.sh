#!/bin/bash
#SBATCH --job-name=adv_sweep
#SBATCH --array=1-5
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=25G
#SBATCH --time=00-16:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/adv_sweep_%A_%a.out
#SBATCH --error=logs/adv_sweep_%A_%a.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# -----------------------------------------------------------------------------
# STEP B: cohort-adversary sweep, fine-tuned from the UK Biobank autoencoder, cohort label (5 classes, as in the
# paper), 150 epochs without early stopping (so autoencoder-ep-149.pth exists for every run).
# Encoder strength = site_weight x grl_lambda (grl_lambda = 1, so lambda = site_weight).
#
#   runs 0-3 = the paper's v1 adversary (cohort label, conv head on raw z_mu, no age), changed one factor at a time
#   runs 4-5 = the v2 adversary (MLP head, standardised z + age, confusion loss)
#
#   id  mode       head  head steps  lambda  question
#   0   grl        conv  0 (shared)  0.01    replica of the paper (optional: --array=0)
#   1   grl        conv  1 (own opt) 0.01    same lambda, head at full rate: was the head just too slow?
#   2   grl        conv  1 (own opt) 0.1     stronger reversal
#   3   grl        conv  1 (own opt) 1       much stronger reversal (the NaN guard stops it if it diverges)
#   4   confusion  mlp   5 (own opt) 0.1     larger head, 5 head steps per generator step
#   5   confusion  mlp   5 (own opt) 1       same, strongest
#
# FIRST a 2-minute smoke test of the patched script:   DEBUG=1 sbatch --array=1 --time=00-00:30 stepB_adv_sweep.sh
# A timed-out index continues where it stopped:        sbatch --array=<i> stepB_adv_sweep.sh
# -----------------------------------------------------------------------------
set -euo pipefail

# ======================= EDIT THESE ==========================================
TRAIN_PY=/home/andim/BrainGrowthPrediction/scripts/adv_sweep/train_autoencoder.py    # the PATCHED version
PRETRAINED_CKPT="/home/andim/projects/def-bedelb/andim/all-checkpoints/ae_output/frozen_pre_trained/autoencoder_chekpoint_pretrained.pth"
DATA=/home/andim/projects/def-bedelb/andim/brlp-data
SPLITS_CSV=${DATA}/splits_old/datasets_splits_eval.csv     # the SAME split as the paper's nine models
BASE=$HOME/scratch/bgp
CACHE_DIR=${BASE}/ae_cache
# =============================================================================

module load StdEnv/2023
module load python/3.11.5
source /home/andim/venvs/bgp/bin/activate
# W&B: `wandb login` once on the login node (key stored in ~/.netrc); never put the key in this file.

MODE=(  grl  grl  grl  grl  confusion confusion)
HEAD=(  conv conv conv conv mlp       mlp)
DSTEPS=(0    1    1    1    5         5)
WEIGHT=(0.01 0.01 0.1  1    0.1       1)
WARMUP=(0    10   10   10   10        10)
i=$SLURM_ARRAY_TASK_ID
NAME=${MODE[$i]}_${HEAD[$i]}_k${DSTEPS[$i]}_lam${WEIGHT[$i]}
OUT_DIR=${BASE}/adv_sweep/${NAME}
EXTRA=(--n_epochs 150 --patience 0 --resume)
if [ "${DEBUG:-0}" = 1 ]; then
  OUT_DIR=${BASE}/adv_sweep_debug/${NAME}
  EXTRA=(--n_epochs 2 --debug_steps 20 --patience 0 --wandb_mode offline)
fi
mkdir -p "$OUT_DIR" "$CACHE_DIR" logs
echo "[sweep $i] $NAME -> $OUT_DIR"

# runs 0-3 keep the paper's v1 head exactly (conv, no head-input standardisation, no age input), so they differ
# from the paper ONLY in the head's learning rate (k=1: own optimizer) and lambda. Runs 4-5 are deliberately v2.
V1=()
if [ "$i" -le 3 ]; then V1=(--no_site_head_norm --no_site_age_input); fi

python "$TRAIN_PY" \
  --dataset_csv "$SPLITS_CSV" --arm adv --seed 0 \
  --aekl_ckpt "$PRETRAINED_CKPT" \
  --site_label dataset --site_class_weights none \
  --adv_mode "${MODE[$i]}" --site_head "${HEAD[$i]}" \
  --site_d_steps "${DSTEPS[$i]}" --site_weight "${WEIGHT[$i]}" \
  --grl_lambda 1.0 --grl_warmup_epochs "${WARMUP[$i]}" \
  --save_every 50 \
  --max_batch_size 3 --batch_size 27 --num_workers 10 \
  --cache_dir "$CACHE_DIR" --output_dir "$OUT_DIR" \
  --wandb_project_name ae-midl-adv-sweep \
  "${EXTRA[@]}" "${V1[@]}"

echo "[done] $OUT_DIR"
