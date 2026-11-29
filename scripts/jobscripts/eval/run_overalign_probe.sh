#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=overalign_probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Runs scripts/eval/reward_overalign_probe.py (journal/experiments/REWARD_PROBE.md, "Over-alignment", 2026-11-29):
# chord edits that follow the melody more than real music, scored by all reward models; key test for the harmony models.
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_overalign_probe.sh --family hooktheory|7sets [--dataset ...]

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/reward_overalign_probe.py "$@"
