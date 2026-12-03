#!/bin/bash
#SBATCH --job-name=long04_check
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-00:20
#SBATCH --account=def-bedelb
#SBATCH --output=logs/long04_check_%j.out
#SBATCH --error=logs/long04_check_%j.err
#SBATCH --export=ALL,DISABLE_DCGM=1
# Sanity check: decode a few exported .npz latents and compare with the reconstructions the
# evaluation wrote (recon_nifti/<ARM>/<scan_id>.nii.gz). Correlation ~1 = reshape order is right.
set -euo pipefail
source "${CONFIG:-config.sh}"
module load StdEnv/2023 python/3.11.5
source $BGP_VENV/bin/activate
python - "$E" "$L" "$ARM" "$AE_RUN/autoencoder-best-loss.pth" <<'PY'
import sys, numpy as np, pandas as pd, nibabel as nib, torch
from bgp import init_autoencoder
E, L, arm, ckpt = sys.argv[1:]
man = pd.read_csv(f"{E}/recon_manifest.csv")
man = man[(man.arm == arm) & (man.role == "test")].head(3)
ae = init_autoencoder(ckpt).cuda().eval()
for r in man.itertuples():
    z = np.load(f"{L}/latents/{r.image_uid}_latent.npz")["data"]
    with torch.no_grad(), torch.autocast("cuda"):
        x = ae.decode(torch.from_numpy(z)[None].cuda()).float().clamp(0, 1).squeeze().cpu().numpy()
    ref = nib.load(r.recon_path).get_fdata()
    c = np.corrcoef(x.ravel(), ref.ravel())[0, 1]
    print(f"{r.image_uid}: shape {x.shape} vs {ref.shape}, corr {c:.4f}, max abs diff {np.abs(x - ref).max():.4f}")
PY
