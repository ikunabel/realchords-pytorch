#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=offbeat_force
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Runs scripts/eval/offbeat_force.py (journal/experiments/OFFBEAT_FORCE.md): a chord change forced once in beat 17,
# on the beat or a sixteenth / eighth / three sixteenths after it, primed start, all eligible test songs, 2 seeds.
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_offbeat_force.sh [--datasets ...] [--models ...]

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/offbeat_force.py "$@"
