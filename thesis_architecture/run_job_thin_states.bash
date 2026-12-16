#!/bin/bash
#SBATCH -J thin_states
#SBATCH -t 08:00:00
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -o evaluation_full_matrix/cluster_logs/thin_states-%j.out
#SBATCH -e evaluation_full_matrix/cluster_logs/thin_states-%j.err

# CPU-only. Thins the per-iteration SVGD states in the raw mission shards (lossless,
# at most 51 states per candidate remain; E_series / rounds / init_curve untouched).
# Safe to re-run: rows with <= 51 states are skipped. Each file is VACUUMed and
# therefore needs free disk space of about its own size.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix
mkdir -p cluster_logs

find results/mission_eval_budget_sweep_*iters_20261012_sun/shards \
     results/mission_active_exploration_20261020*/shards \
     -name '*.db' | sort > /tmp/thin_states_$SLURM_JOB_ID.txt
echo "files: $(wc -l < /tmp/thin_states_$SLURM_JOB_ID.txt)"
du -sc $(cat /tmp/thin_states_$SLURM_JOB_ID.txt) | tail -1

xargs -a /tmp/thin_states_$SLURM_JOB_ID.txt -P 4 -n 1 python -u thin_mission_states.py
echo "done"
du -sc $(cat /tmp/thin_states_$SLURM_JOB_ID.txt) | tail -1
