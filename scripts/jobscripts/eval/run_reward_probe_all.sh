#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=reward_probe_all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Reward probe on all eligible test songs (journal/experiments/REWARD_PROBE.md, 2026-11-27): the Hooktheory reward models
# on all Hooktheory test songs; the 7-set reward models on the test songs of all seven corpora, pooled. 256 frames.
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_reward_probe_all.sh

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/reward_probe.py --family hooktheory --dataset hooktheory --n_songs 0 --b_songs 0
srun python scripts/eval/reward_probe.py --family 7sets --n_songs 0 --b_songs 0 \
    --dataset hooktheory pop909 emopia_plus nottingham wikifonia chord_melody_dataset jazzmus
