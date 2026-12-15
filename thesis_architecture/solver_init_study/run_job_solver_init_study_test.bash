#!/bin/bash
#SBATCH -J solver_init_test
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 01:00:00
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH -C rtx3090
#SBATCH --mem=16G
#SBATCH -c 4

# Solver initialisation study: unit tests, smoke run (every code path) and a TIMING slice at the
# real budget (W1, target sun_gmm3, inits line_sun + point, all 9 optimisers, 10 seeds, 1000 its)
# -> seconds per task per solver (rows_*.csv: time_s), used to set -t of the main jobs. Own tags
# (smoke, timing), the main results are not touched.
# The analysis (analyze_study.py) runs LOCALLY after an rsync pull: the cluster env 'thesis' has no
# pandas. Measured 2026-12-01 (job 253227, RTX 3090, gn01): 3.9 min for the 18 timing tasks.
# Same GPU type (-C rtx3090) as the main jobs so the timings are comparable; override with
#   sbatch -C a5000 run_job_solver_init_study_test.bash

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
srun --unbuffered python -u -m solver_init_study.test_solver_init_study || exit 1
srun --unbuffered python -u -m solver_init_study.run_study --smoke || exit 1
srun --unbuffered python -u -m solver_init_study.run_study --tag timing --exp W1 \
    --targets sun_gmm3 --inits line_sun,point --max_minutes 40 || exit 1
echo "[job] $(date) finished"
