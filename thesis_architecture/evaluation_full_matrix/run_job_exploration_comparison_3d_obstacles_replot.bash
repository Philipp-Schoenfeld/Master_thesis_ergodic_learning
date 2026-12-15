#!/bin/bash
#SBATCH -J expl_cmp_3d_obst_replot
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 03:00:00
#SBATCH --mem=16G
#SBATCH -c 4

# Figures (round overview, variants, 3D world view), tables, summary plots and the independent
# collision check of the merged 3D obstacle DB, CPU only. The merged DB is built with
#   python run_exploration_comparison_3d.py --obstacles dice6 --merge_from \
#       plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08_<TAG>/exploration_comparison.db
# and has to be in plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08/ before this job runs.

PLANE=${PLANE:-flat}
NAME=exploration_comparison_3d_${PLANE}_obstacles_dice6_r0.08

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) plane=${PLANE}"
srun --unbuffered python -u run_exploration_comparison_3d.py --plane ${PLANE} --obstacles dice6 --plot_only --device cpu || exit 1
srun --unbuffered python -u plot_exploration_summary.py --dir plots/${NAME} || exit 1
srun --unbuffered python -u check_obstacle_runs_3d.py --db plots/${NAME}/exploration_comparison.db
echo "[job] $(date) finished"
