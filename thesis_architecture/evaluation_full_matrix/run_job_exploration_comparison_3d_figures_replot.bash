#!/bin/bash
#SBATCH -J expl_cmp_3d_fig_replot
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 03:00:00
#SBATCH --mem=16G
#SBATCH -c 4

# Figures (round overview, variants, 3D world view), tables, summary plots and the independent check of the
# merged figure DB, CPU only. The merged DB is built with --merge_from (see the main job script) and has to be in
#   plots/exploration_comparison_3d_figures[_obstacles_fps6_r0.08]/exploration_comparison.db
# before this job runs.  OBST=none (default) or OBST=fps6.

OBST=${OBST:-none}
NAME=exploration_comparison_3d_figures
[ "${OBST}" != "none" ] && NAME=${NAME}_obstacles_${OBST}_r0.08

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) obstacles=${OBST}"
srun --unbuffered python -u run_exploration_comparison_3d_figures.py --obstacles ${OBST} --plot_only --device cpu || exit 1
srun --unbuffered python -u plot_exploration_summary.py --dir plots/${NAME} || exit 1
srun --unbuffered python -u check_obstacle_runs_3d_figures.py --db plots/${NAME}/exploration_comparison.db
echo "[job] $(date) finished"
