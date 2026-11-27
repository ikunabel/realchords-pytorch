#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=intervention_pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Runs scripts/eval/intervention_pilot.py (journal/reference/RESEARCH_QUESTIONS.md #3, pilot) with its defaults:
# five models (as Fig. 4), 100 songs x 2 seeds, conditions none / real / related / unrelated / offbeat at beat 17.
# Needs checkpoints/mle_7sets_s42/ and checkpoints/gapt_loo_7sets.alpha=0.5.seed=42 (agent_interface.py).
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_intervention_pilot.sh [extra args]

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/intervention_pilot.py "$@"
