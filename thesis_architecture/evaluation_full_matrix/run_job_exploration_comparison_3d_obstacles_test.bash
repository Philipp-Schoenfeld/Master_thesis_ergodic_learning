#!/bin/bash
#SBATCH -J expl_cmp_3d_obst_test
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 01:30:00
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4

# Timing / sanity test of the 3D comparison WITH OBSTACLES at the REAL budget (5 rounds, 8 candidates,
# 500 SVGD iterations) on one shape, one variant, both kernels and every method -> seconds per mission
# per method (runs.seconds, timing_by_method.csv), collision check in 3D world coordinates, detour
# share and violation before the clearance step (obstacle_summary.csv). Own folder; the real DBs are
# not touched.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

OUT=plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08_timingtest
echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
srun --unbuffered python -u run_exploration_comparison_3d.py \
    --obstacles dice6 --walk_len 5.2 \
    --n_shapes 1 --n_variants 1 \
    --out_dir ${OUT} \
    --max_minutes 80 || exit 1
srun --unbuffered python -u check_obstacle_runs_3d.py --db ${OUT}/exploration_comparison.db
echo "[job] $(date) finished"
