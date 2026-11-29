#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=melody_quality
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Runs scripts/eval/melody_agent_quality.py (journal/experiments/MELODY_AGENT_QUALITY.md, 2026-11-29): melody MLE vs
# melody GAPT vs real melodies, free-running against real chords, all eligible test songs of the four corpora.
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_melody_quality.sh [extra args]

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/melody_agent_quality.py "$@"
