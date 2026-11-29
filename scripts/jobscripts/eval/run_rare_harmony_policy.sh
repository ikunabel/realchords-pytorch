#!/usr/bin/zsh
#SBATCH --partition=c23g
#SBATCH --job-name=rare_harmony_policy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-gpu=24
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=scripts/jobscripts/slurm_logs/%x/%x_%j.out
#SBATCH --error=scripts/jobscripts/slurm_logs/%x/%x_%j.err
#SBATCH --account=thes2192

# Runs scripts/eval/rare_harmony_policy.py (policy half of the rare-harmony probe): share of extended / non-triad /
# slash / non-diatonic chords the models play vs real music, all eligible test songs of the 7 corpora, 2 seeds.
# Usage (from the repo root): sbatch scripts/jobscripts/eval/run_rare_harmony_policy.sh

source scripts/jobscripts/_common_env.sh

srun python scripts/eval/reward_rare_harmony_policy.py "$@"
