#!/bin/bash
#SBATCH --job-name=check_cache
#SBATCH --account=def-bedelb
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
# Remove unreadable files from the shared MONAI cache (run when no training job uses it).
module load StdEnv/2023 python/3.11.5
source /home/andim/venvs/bgp/bin/activate
python /home/andim/BrainGrowthPrediction/scripts/adv_sweep/check_cache.py --cache_dir "$HOME/scratch/bgp/ae_cache" --workers 4 --delete
