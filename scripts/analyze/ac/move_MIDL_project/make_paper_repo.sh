#!/bin/bash
#SBATCH --job-name=make_paper_repo
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --account=def-bedelb
#SBATCH --output=make_paper_repo_%j.out
#SBATCH --error=make_paper_repo_%j.err
# Build a clean, paper-only repository from BrainGrowthPrediction.
#
#   sbatch make_paper_repo.sh
#     -> reads  ~/BrainGrowthPrediction (only read, never changed)
#        writes ~/FineTuneForKids
#   sbatch make_paper_repo.sh /path/to/BrainGrowthPrediction /other/place/FineTuneForKids
#   (also works without Slurm: bash make_paper_repo.sh)
#   Log: make_paper_repo_<jobid>.out in the folder you ran sbatch from
#
# - Copies only the files listed in KEEP (edit the list first!)
# - Renames the python package  src/bgp -> src/$NEW_PKG  and rewrites imports
# - Starts a fresh git history (no old commits, cluster paths or subject IDs leak)
# - Prints leftovers you must review by hand
set -euo pipefail

REPO_NAME=FineTuneForKids
SRC=${1:-$HOME/BrainGrowthPrediction}
SRC=$(cd "$SRC" && pwd)
DST=${2:-$(dirname "$SRC")/$REPO_NAME}
OLD_PKG=bgp
NEW_PKG=${NEW_PKG:-finetuneforkids}   # python package: lowercase, no dashes

echo "Source:      $SRC"
echo "Destination: $DST"
[ -e "$DST" ] && { echo "ERROR: $DST already exists (delete it first to re-run)"; exit 1; }

KEEP=(
  LICENSE
  pyproject.toml

  # ---- core library (check with grep whether sampling.py is used; drop if not)
  src/bgp/__init__.py
  src/bgp/cli.py
  src/bgp/const.py
  src/bgp/data.py
  src/bgp/gradacc.py
  src/bgp/losses.py
  src/bgp/networks.py
  src/bgp/sampling.py
  src/bgp/utils.py

  # ---- preprocessing / data splits
#   scripts/preprocess/prepare_csvs.py
#   scripts/preprocess/create_training_csvs.py
#   scripts/preprocess/extract_latents.py
#   scripts/preprocess/extract_latents_all.py

  # ---- training: scratch / fine-tune / augmentation / adversary
  scripts/train/train_autoencoder.py
#   scripts/train/train_autoencoder_folds.py
#   scripts/train/train_autoencoder_all.py
#   scripts/train/train_autoencoder_set.py

  # ---- evaluation: fidelity, Dice/Hausdorff, external cohorts, latent figure
  scripts/evaluate/eval_autoencoder.py
  scripts/evaluate/dice_recon.py
  scripts/evaluate/hausdorff_recon.py
#   scripts/evaluate/eval_dice_with_synthseg.py
  scripts/evaluate/resample_input_segs.py
#   scripts/evaluate/inspect_external_recon_per_fold.py
  scripts/evaluate/plot_latents_paper.py

  # ---- analyses: cohort/mTBI probes, putamen volumes, artefact stability, figures
#   scripts/analyze/tbi_group_probe.py
  scripts/analyze/tbi_volumes.py
  scripts/analyze/analyze_tbi_cohorts.py
#   scripts/analyze/group_contrasts.py
  scripts/analyze/augment_sensitivity.py
#   scripts/analyze/plot_eval_results.py
#   scripts/analyze/plot_recon_examples.py
)
# Deliberately dropped: longitudinal-setup/ (LDM/ControlNet), CVAE, diffusion UNet,
# ControlNet, decoder_ages/trajectory, logJa, SIAM, T2 eval, reanalyze_v1,
# all scripts/**/ac/*.sh cluster jobs, and the stray "=2.1.0" pip artefact.

mkdir -p "$DST"
missing=0
for f in "${KEEP[@]}"; do
  if [ -e "$SRC/$f" ]; then
    mkdir -p "$DST/$(dirname "$f")"
    cp -p "$SRC/$f" "$DST/$f"
  else
    echo "MISSING: $f"; missing=1
  fi
done
[ $missing -eq 1 ] && echo "(fix the KEEP list for the lines above)"

# ---- rename the package
mv "$DST/src/$OLD_PKG" "$DST/src/$NEW_PKG"
find "$DST" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.toml' -o -name '*.md' \) -print0 |
  xargs -0 perl -pi -e "s/\b(from|import)(\s+)${OLD_PKG}\b/\$1\$2${NEW_PKG}/g; s/\b${OLD_PKG}\./${NEW_PKG}./g"
# pyproject: package name / package dir / console scripts
perl -pi -e "s/\b${OLD_PKG}\b/${NEW_PKG}/g" "$DST/pyproject.toml"

mkdir -p "$DST/scripts/examples" "$DST/weights"
printf '*.pt\n*.pth\n*.ckpt\n*.safetensors\n__pycache__/\n*.egg-info/\n.ipynb_checkpoints/\n*.nii.gz\noutputs/\n' > "$DST/.gitignore"
touch "$DST/weights/.gitkeep"

# ---- report what still needs a human
cd "$DST"
echo; echo "== imports of files you did NOT keep (add them or remove the import) =="
grep -rnE "^\s*(from|import)\s+" --include='*.py' scripts src | grep -vE "\b(${NEW_PKG}|os|sys|re|json|math|glob|argparse|pathlib|typing|collections|itertools|functools|warnings|random|time|datetime|shutil|subprocess|logging|copy|dataclasses|numpy|pandas|torch|monai|nibabel|scipy|sklearn|matplotlib|seaborn|tqdm|yaml|generative|statsmodels|skimage|SimpleITK|wandb|tensorboard)\b" || true
echo; echo "== leftover old names =="
grep -rnI -e "\b${OLD_PKG}\b" -e "BrainGrowthPrediction" -e "brain-growth" . || true
echo; echo "== hard-coded paths / identities (remove: they only work on your machine) =="
grep -rnIE "/home/|/scratch/|/project/|/Users/|def-[a-z]+|@[a-z0-9.-]+\.(ca|com|edu|org)" . || true

# project name in pyproject.toml -> FineTuneForKids
perl -pi -e "s/^(name\s*=\s*)\"[^\"]*\"/\$1\"${REPO_NAME}\"/" pyproject.toml

git init -q -b main && git add -A && git commit -qm "Code for 'Fine-Tune, Don't Reuse' (MIDL submission)"
echo; echo "To publish:  gh repo create ${REPO_NAME} --public --source=. --push"
echo "   or create ${REPO_NAME} on github.com, then:"
echo "   git remote add origin git@github.com:<user>/${REPO_NAME}.git && git push -u origin main"
echo; echo "Done: $DST  (pip install -e . && python -c 'import ${NEW_PKG}')"