#!/bin/bash
#SBATCH -J expl_cmp_3d_fig
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# 3D exploration comparison on ARBITRARY 3D FIGURES (run_exploration_comparison_3d_figures.py): the plane
# benchmark (5 rounds, 8 candidates, 500 SVGD iterations, kappa 1 -> 0.05, 7 variants x {RBF, AK}, same
# methods) with the held-out forms projected onto 25 triangle meshes (val_beides, figures_cache/), planned,
# measured and scored in 3D with the 3D networks. Two tests: without obstacles (OBST=none, default) and with
# six sphere obstacles on the lit surface (OBST=fps6).
#
# One job per method group, each with its OWN DB (TAG), merged afterwards (add-only), per test:
#   python run_exploration_comparison_3d_figures.py [--obstacles fps6] --merge_from \
#       plots/exploration_comparison_3d_figures[_obstacles_fps6_r0.08]_<TAG>/exploration_comparison.db
# Resumable: finished (figure, kernel, method, variant) rows are skipped, so after the time limit or a
# scavenger preemption the same command simply continues.
#
#   TAG=a METHODS=unet630,dits_old                                   sbatch run_job_exploration_comparison_3d_figures.bash
#   TAG=b METHODS=dit630,selfsup,lintsvec                            sbatch run_job_exploration_comparison_3d_figures.bash
#   TAG=c METHODS=nooffset200,linadam,rw,lawn,gpgoal,linray,tsp_fill sbatch run_job_exploration_comparison_3d_figures.bash
# the same with OBST=fps6 for the obstacle test; optional: N_FIGURES, N_VARIANTS (a smaller run), WALK_LEN
# (default 5.2), EXTRA="--obstacle_guidance 20 --w_obstacle 1000"

METHODS=${METHODS:?set METHODS=...}
TAG=${TAG:?set TAG=...}
OBST=${OBST:-none}
MAX_MIN=${MAX_MIN:-1380}
WALK_LEN=${WALK_LEN:-5.2}
NAME=exploration_comparison_3d_figures
[ "${OBST}" != "none" ] && NAME=${NAME}_obstacles_${OBST}_r0.08
OUT_DIR=plots/${NAME}_${TAG}
LIMIT=""
[ -n "${N_FIGURES}" ] && LIMIT="${LIMIT} --n_figures ${N_FIGURES}"
[ -n "${N_VARIANTS}" ] && LIMIT="${LIMIT} --n_variants ${N_VARIANTS}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) methods=${METHODS} tag=${TAG} obstacles=${OBST} limit='${LIMIT}'"
srun --unbuffered python -u run_exploration_comparison_3d_figures.py \
    --obstacles ${OBST} \
    --methods ${METHODS} \
    --walk_len ${WALK_LEN} \
    --out_dir ${OUT_DIR} \
    --no_plots ${LIMIT} \
    --max_minutes ${MAX_MIN} ${EXTRA} || exit 1
echo "[job] $(date) finished"
