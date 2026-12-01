#!/bin/bash
#SBATCH --job-name=recon_examples
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-00:30
#SBATCH --account=def-bedelb
#SBATCH --output=logs/recon_examples_%j.out
#SBATCH --error=logs/recon_examples_%j.err
# -----------------------------------------------------------------------------
# Qualitative figure: best and worst reconstructions of one model by mean Dice (comparison A),
# input / reconstruction / SIAM(input) / SIAM(reconstruction) in axial, coronal and sagittal views,
# with Dice, HD95, SSIM, PSNR and L1. CPU only; reads what dice_oldsplit.sh and
# eval_autoencoder_final.sh already wrote (nothing is recomputed).
# Needs: $OUT/recon_manifest.csv, $OUT/recon_metrics_per_scan.csv,
#        $OUT/dice/A_siam_input_vs_recon/dice_per_scan_label.csv (+ hd/hd_per_scan_label.csv, optional),
#        <image>_siamseg.nii.gz next to every input and reconstruction (dice_oldsplit.sh, STAGE=seg)
# Outputs: $FIG_DIR/fig_recon_examples{,_per_group}.png/.pdf and *_cases.csv
# -----------------------------------------------------------------------------
set -euo pipefail

# ======================= EDIT THESE ==========================================
SCRIPT_DIR=/home/andim/BrainGrowthPrediction/scripts/analyze     # where plot_recon_examples.py lives
OUT=${OUT:-$HOME/scratch/bgp/eval_all8_oldsplit}
FIG_DIR=$OUT/figs
ARM=${ARM:-baseline_pre}                                          # best model (baseline, fine-tuned)
ROLES="test external_tbi external_hc"                             # held-out scans only
# =============================================================================

module load StdEnv/2023 2>/dev/null || true
module load python/3.11.5 2>/dev/null || true
source /home/andim/venvs/bgp/bin/activate
mkdir -p logs "$FIG_DIR"

for f in "$OUT/recon_manifest.csv" "$OUT/recon_metrics_per_scan.csv" \
         "$OUT/dice/A_siam_input_vs_recon/dice_per_scan_label.csv"; do
  [ -f "$f" ] || { echo "[error] $f not found"; exit 1; }
done

# 1. best (top) and worst (bottom) over all held-out scans (main figure, vertical)
python "$SCRIPT_DIR/plot_recon_examples.py" --eval_dir "$OUT" --arm "$ARM" --roles $ROLES \
  --pick best worst --blocks_per_row 1 --out "$FIG_DIR/fig_recon_examples_${ARM}"

# 2. best and worst within each group (internal test, external mTBI cohorts, MASiVar): appendix
python "$SCRIPT_DIR/plot_recon_examples.py" --eval_dir "$OUT" --arm "$ARM" --roles $ROLES \
  --pick best worst --per_group --blocks_per_row 2 --out "$FIG_DIR/fig_recon_examples_${ARM}_per_group"

echo "[done] $FIG_DIR"