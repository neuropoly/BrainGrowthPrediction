# Shared paths for the longitudinal pipeline. Edit here only.
CODE=/home/andim/BrainGrowthPrediction/scripts/longitudinal-setup   # where export_latents.py, make_pairs.py and these .sh live
EVAL_SCRIPTS=/home/andim/BrainGrowthPrediction/scripts/evaluate
DICE_SH=$EVAL_SCRIPTS/ac/dice_recon/dice_oldsplit.sh                         # your existing Dice/volumes script (path to check)
CSV=/home/andim/projects/def-bedelb/andim/brlp-data/splits_old/datasets_splits_eval.csv
B=$HOME/scratch/bgp/ae_midl
ARM=baseline_pre
AE_RUN=$B/baseline_pretrained_s0                               # uses autoencoder-best-loss.pth inside
E=$HOME/scratch/bgp/eval_all8_oldsplit                         # existing eval: latents of all scans + test/external volumes
E2=$HOME/scratch/bgp/eval_trainval_basepre                     # new: train/val inputs, recons, SIAM, volumes
L=$HOME/scratch/bgp/longit_baseline_pre                        # output: latents/*.npz, scans.csv, pairs.csv
VOLUME_LABELS="GM WM CSFv"
BGP_VENV=/home/andim/venvs/bgp       # models, training, export (torch, monai, generative, bgp)
SIAM_VENV=/home/andim/venvs/siam     # SIAM segmentation only (siam-pred), used by step 02
export BGP_VENV SIAM_VENV            # passed on to dice_oldsplit.sh
# training
LDM_DIR=$L/ldm                  # stage 1 (first run: volumes missing for train)
LDM_VOL_DIR=$L/ldm_vol          # stage 1 fine-tuned once train/val volumes exist
CNET_DIR=$L/cnet                # stage 2 with optional history
CNET_NOHIST_DIR=$L/cnet_nohist  # stage 2 ablation: starting scan only
WANDB_FLAG=--wandb              # set to "" to disable W&B
# evaluation
EVAL_NAME=${EVAL_NAME:-eval_v1}  # one folder per evaluated model set: $L/$EVAL_NAME