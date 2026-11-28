#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=fig4_recovery
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Runs scripts/eval/fig4_recovery.py (journal/experiments/FIG4_RECOVERY.md) with its defaults: five models
# (Online MLE, ReaLchords, GAPT from the ReaLJam bundle; Online MLE 7 datasets and GAPT 7 datasets), all eligible
# Hooktheory test songs (200 until 2026-11-29; --datasets pools several splits) x 3 seeds, primed / cold / perturbed. Needs checkpoints/mle_7sets_s42/ and
# checkpoints/gapt_loo_7sets.alpha=0.5.seed=42 (see realchords/realjam/agent_interface.py, OPTIONAL_MODEL_PATHS).
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_fig4.sh [extra fig4_recovery.py args]

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/fig4_recovery.py "$@"
