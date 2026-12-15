#!/bin/bash
#SBATCH -J expl_cmp_3d_fig_test
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 02:00:00
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4

# Timing / sanity test of the 3D comparison on FIGURES at the REAL budget (5 rounds, 8 candidates, 500 SVGD
# iterations) on the first figure (a thin C-shaped arch), one variant, both kernels and every method ->
# seconds per mission per method (timing_by_method.csv), collision check in 3D world coordinates and
# distance to the surface (check_obstacle_runs_3d_figures.py). OBST=none (default) or OBST=fps6 selects the
# test; FIGURES="kapsel,halbkugel" picks other figures. Own folder; the real DBs are not touched.
#   sbatch run_job_exploration_comparison_3d_figures_test.bash
#   OBST=fps6 sbatch run_job_exploration_comparison_3d_figures_test.bash

OBST=${OBST:-none}
FIG_ARG="--n_figures 1"
[ -n "${FIGURES}" ] && FIG_ARG="--figures ${FIGURES}"
OUT=plots/exploration_comparison_3d_figures_timingtest_${OBST}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) obstacles=${OBST}"
srun --unbuffered python -u run_exploration_comparison_3d_figures.py \
    --obstacles ${OBST} --walk_len 5.2 ${FIG_ARG} --n_variants 1 \
    --out_dir ${OUT} \
    --max_minutes 80 || exit 1
srun --unbuffered python -u check_obstacle_runs_3d_figures.py --db ${OUT}/exploration_comparison.db
echo "[job] $(date) finished"
