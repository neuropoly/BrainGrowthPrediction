#!/bin/bash
#SBATCH --job-name=package_weights
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --account=def-bedelb
#SBATCH --output=package_weights_%j.out
#SBATCH --error=package_weights_%j.err
# Collect the 8 trained autoencoders for the MIDL paper into one folder,
# one .tar.gz per model + SHA256 checksums, ready to upload as a GitHub release.
#
# Packs autoencoder-best-loss.pth from each run: the checkpoint eval_autoencoder.py
# loads by default (--ckpt best-loss), chosen on validation loss only.
# Discriminators, epoch snapshots, state-last.pt and wandb/ are left out.
#
#   sbatch package_weights.sh
#
# Only reads the run folders; writes to $OUT_DIR.
set -euo pipefail

B=$HOME/scratch/bgp/ae_midl
OUT_DIR=$HOME/scratch/FineTuneForKids_weights
CKPT=${CKPT:-autoencoder-best-loss.pth}   # file name eval_autoencoder.py expects

# release name = run folder (same names as eval_autoencoder.py --runs)
declare -A RUNS=(
  [baseline_scratch]=baseline_scratch_s0
  [aug_scratch]=aug_scratch_s0
  [adv_scratch]=adv_scratch_s0
  [aug_adv_scratch]=aug_adv_scratch_s0
  [baseline_pre]=baseline_pretrained_s0
  [aug_pre]=aug_pretrained_s0
  [adv_pre]=adv_pretrained_s0
  [aug_adv_pre]=aug_adv_pretrained_s0
)
# The frozen adult model is NOT packaged: it belongs to MONAI and users download it from there.

mkdir -p "$OUT_DIR"
cd "$OUT_DIR"
for name in "${!RUNS[@]}"; do
  src="$B/${RUNS[$name]}/$CKPT"
  if [ ! -f "$src" ]; then
    echo "MISSING: $src"
    echo "  files in that folder:"; ls -lh "$B/${RUNS[$name]}" | sed 's/^/    /'
    exit 1
  fi
  mkdir -p "$name"
  cp -p "$src" "$name/$CKPT"
  tar -czf "$name.tar.gz" "$name"
  rm -r "$name"
  echo "packed $name  <- $src"
done

sha256sum *.tar.gz > SHA256SUMS.txt
echo; ls -lh "$OUT_DIR"; echo; cat SHA256SUMS.txt
echo; echo "Done. Upload as a GitHub release (from inside ~/FineTuneForKids, after pushing it):"
echo "  gh release create v1.0 $OUT_DIR/* --title 'MIDL weights' --notes '8 pediatric autoencoders (autoencoder-best-loss.pth), see README.'"
echo "or on github.com: Releases -> Draft a new release -> tag v1.0 -> drag in the files above."