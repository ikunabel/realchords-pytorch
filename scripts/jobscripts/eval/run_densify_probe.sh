#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=densify_probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Runs scripts/eval/densify_probe.py (melody density -> chord changes, an intervention) with its defaults:
# five models, all eligible test songs of the seven corpora pooled, 2 seeds, original / dense / sparse melody.
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_densify_probe.sh

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/densify_probe.py "$@"
