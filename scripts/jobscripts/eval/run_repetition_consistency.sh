#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=repetition_consistency
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Runs scripts/eval/repetition_consistency.py (where the real song repeats a bar, does the model repeat its own
# chords?) with its defaults: five models (Online MLE, ReaLchords, GAPT, Online MLE 7 datasets, GAPT 7 datasets), all
# eligible Hooktheory test songs, seeds 0 1 2, decodings T=1.0 / T=0.8 / greedy.
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_repetition_consistency.sh [extra args, e.g.
#   --datasets hooktheory pop909 nottingham]

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/repetition_consistency.py "$@"
