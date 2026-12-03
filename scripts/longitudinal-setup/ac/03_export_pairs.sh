#!/bin/bash
#SBATCH --job-name=long03_export_pairs
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-01:00
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long03_export_%j.out
#SBATCH --error=logs/long03_export_%j.err
# Unpack latents_<ARM>.npy (all scans) into per-scan .npz, build scans.csv (cohort one-hot first,
# age, sex, volumes) and pairs.csv (all forward pairs + previous scan for history).
# Works before 02 has finished: train/val scans then get volumes_missing=1.
# TAG=_vol (used for the run after 02) writes scans_vol.csv / pairs_vol.csv instead, so jobs already
# training on scans.csv / pairs.csv are never changed under them. Latent .npz files are never rewritten.
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
TAG=${TAG:-}

VOL_ARGS=()
for f in "$E/dice/volumes_per_scan_label.csv" "$E2/dice/volumes_per_scan_label.csv"; do
  if [ -f "$f" ]; then VOL_ARGS+=("$f"); else echo "[warn] missing $f (those scans get volumes_missing=1)"; fi
done
[ ${#VOL_ARGS[@]} -gt 0 ] && VOL_ARGS=(--volumes_csv "${VOL_ARGS[@]}")

python $CODE/export_latents.py \
  --eval_dir "$E" --arm $ARM --out_dir "$L" --tag "$TAG" \
  "${VOL_ARGS[@]}" --volume_labels $VOLUME_LABELS

python $CODE/make_pairs.py \
  --scans_csv "$L/scans$TAG.csv" --out_csv "$L/pairs$TAG.csv" \
  --subject_col subject_key --age_col age_bef_norm --split_col role \
  --mode all --history --min_gap 1 --scanner_col scanner_key \
  --group_cols role dataset | tee "$L/pairs_summary$TAG.txt"

echo "[done] $L/scans$TAG.csv, $L/pairs$TAG.csv, $L/conditioning_variables.txt"