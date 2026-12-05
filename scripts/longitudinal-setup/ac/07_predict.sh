#!/bin/bash
#SBATCH --job-name=long07_predict
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=0-12:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long07_predict_%j.out
#SBATCH --error=logs/long07_predict_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# Sample follow-up predictions for held-out pairs under every condition, write latent metrics,
# decode to NIfTI and write recon_manifest.csv for SIAM (08).
#   main run:                  sbatch 07_predict.sh
#   checkpoint check on VAL:   EVAL_NAME=val_best ROLES=val NO_DECODE=1 sbatch 07_predict.sh
#                              EVAL_NAME=val_last ROLES=val NO_DECODE=1 LDM_CKPT=last.pt CNET_CKPT=last.pt sbatch 07_predict.sh
#   models with volumes:       see submit_train_vol.sh (adds the *_oracle conditions)
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
EV=$L/$EVAL_NAME
PAIRS=${PAIRS:-$L/pairs.csv}
LDM=${LDM:-$LDM_DIR}; CNET=${CNET:-$CNET_DIR}; CNET_NH=${CNET_NH:-$CNET_NOHIST_DIR}
LDM_CKPT=${LDM_CKPT:-best.pt}; CNET_CKPT=${CNET_CKPT:-best.pt}
ROLES=${ROLES:-"test external_hc"}
NSAMP=${NSAMP:-3}
STRENGTH=${STRENGTH:-1.0}   # <1: start from the noised starting latent (SDEdit), see 10_sweep_strength.sh
CONDS=${CONDS:-"pop nohist nohist_nocohort hist hist_masked nohist_chain"}
EXTRA=""; [ "${NO_DECODE:-0}" = 1 ] && EXTRA="--no_decode"
[ "${DECODE_MEAN:-0}" = 1 ] && EXTRA="$EXTRA --decode_mean"   # decode the average of the samples only
MANIFESTS=()
for f in "$E/recon_manifest.csv" "$E2/recon_manifest.csv"; do [ -f "$f" ] && MANIFESTS+=("$f"); done
mkdir -p "$EV"

python $CODE/eval_predict.py \
  --pairs_csv "$PAIRS" --covariates "$L/conditioning_variables.txt" \
  --ldm_dir "$LDM" --cnet_dir "$CNET" --cnet_nohist_dir "$CNET_NH" \
  --ldm_ckpt $LDM_CKPT --cnet_ckpt $CNET_CKPT \
  --aekl_ckpt "$AE_RUN/autoencoder-best-loss.pth" --input_manifests "${MANIFESTS[@]}" \
  --roles $ROLES --conditions $CONDS --n_samples $NSAMP --start_strength $STRENGTH --steps 50 --batch_size 8 \
  --out_dir "$EV" $EXTRA | tee "$EV/predict.log"