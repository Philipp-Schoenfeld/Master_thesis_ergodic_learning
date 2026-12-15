#!/bin/bash
#SBATCH -J expl_cmp_3d_obst
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# 3D exploration comparison WITH OBSTACLES (run_exploration_comparison_3d.py --obstacles dice6): the
# same missions as the obstacle-free 3D comparison (25 heldout shapes x 7 variants x {RBF, AK}, 5 rounds,
# 8 candidates, 500 SVGD iterations, kappa 1 -> 0.05, same seeds) on the plane, six spheres of radius
# 0.08 (+ 0.01 clearance, plane units) centred on the plane like the pips of a die, obstacle avoidance
# in every method (plane_obstacles.py).
#
# One job per method group, each with its OWN DB (TAG), merged afterwards (add-only):
#   python run_exploration_comparison_3d.py --plane flat --obstacles dice6 --merge_from \
#       plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08_<TAG>/exploration_comparison.db
# Resumable: finished (shape, kernel, method, variant) rows are skipped, so after the time limit, a
# scavenger preemption -- or after the QUICK run -- the same command with the same TAG simply continues.
#
# QUICK version (first results, ~1 h per job; the first N_SHAPES shapes x N_VARIANTS variants are a
# subset of the full run, so the full run afterwards only computes what is missing):
#   TAG=a METHODS=unet630,dits_old                                        N_SHAPES=12 N_VARIANTS=2 MAX_MIN=200 sbatch -t 04:00:00 run_job_exploration_comparison_3d_obstacles.bash
#   TAG=b METHODS=dit630,selfsup,lintsvec                                 N_SHAPES=12 N_VARIANTS=2 MAX_MIN=200 sbatch -t 04:00:00 run_job_exploration_comparison_3d_obstacles.bash
#   TAG=c METHODS=nooffset200,linadam,rw,lawn,gpgoal,linray,tsp_fill      N_SHAPES=12 N_VARIANTS=2 MAX_MIN=200 sbatch -t 04:00:00 run_job_exploration_comparison_3d_obstacles.bash
# FULL version (same TAGs, no N_SHAPES / N_VARIANTS):
#   TAG=a METHODS=unet630,dits_old sbatch run_job_exploration_comparison_3d_obstacles.bash   (etc.)
# optional: PLANE=tilted (default flat), WALK_LEN (default 5.2 as in the obstacle-free 3D run),
#           EXTRA="--obstacle_guidance 20 --w_obstacle 1000"

METHODS=${METHODS:?set METHODS=...}
TAG=${TAG:?set TAG=...}
PLANE=${PLANE:-flat}
MAX_MIN=${MAX_MIN:-1380}
WALK_LEN=${WALK_LEN:-5.2}
OUT_DIR=plots/exploration_comparison_3d_${PLANE}_obstacles_dice6_r0.08_${TAG}
LIMIT=""
[ -n "${N_SHAPES}" ] && LIMIT="${LIMIT} --n_shapes ${N_SHAPES}"
[ -n "${N_VARIANTS}" ] && LIMIT="${LIMIT} --n_variants ${N_VARIANTS}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) methods=${METHODS} tag=${TAG} plane=${PLANE} limit='${LIMIT}'"
srun --unbuffered python -u run_exploration_comparison_3d.py \
    --plane ${PLANE} \
    --obstacles dice6 \
    --methods ${METHODS} \
    --walk_len ${WALK_LEN} \
    --out_dir ${OUT_DIR} \
    --no_plots ${LIMIT} \
    --max_minutes ${MAX_MIN} ${EXTRA} || exit 1
echo "[job] $(date) finished"
