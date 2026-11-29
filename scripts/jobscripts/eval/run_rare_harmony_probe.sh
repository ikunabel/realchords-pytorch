#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=rare_harmony_probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Runs scripts/eval/rare_harmony_probe.py (journal/experiments/REWARD_PROBE.md, "Rare harmony", 2026-11-29): real songs
# with richer / borrowed chords vs a plainer version, scored by all reward models of --family.
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_rare_harmony_probe.sh --family hooktheory|7sets [--dataset ...]

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/reward_rare_harmony_probe.py "$@"
