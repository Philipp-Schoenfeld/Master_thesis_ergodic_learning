#!/bin/bash
#SBATCH -J svgd_inference
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 05:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx3090
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# TSVEC-SVGD forces during the CFM integration (svgd_inference.py, methods unet630_isvgd / dit630_isvgd),
# known target (--condition ground_truth), path budget L=4.0 per round. Only the two new variants are
# computed; every other candidate already sits in the existing ground-truth DBs and is merged in locally.
# Seeds, shapes and settings match the existing runs (seed = shape index * 100 + variant).
# RTX 3090 on purpose: the existing showcase25 mission timings come from an RTX 3090 as well.
#
#   sbatch run_job_svgd_inference.bash                        # all parts in order (~2.5 h)
#   PARTS=plan,mission_stress sbatch run_job_svgd_inference.bash
#   ISVGD_ARGS="--isvgd_t_start 0.6 --isvgd_weight 3" sbatch ...   # override the defaults of svgd_inference.py
#
# timing           -> results/svgd_inference_timing/            (all init methods, n_init 2 and 8, 25 showcase shapes)
# mission_showcase -> plots/exploration_comparison_showcase25_L40_isvgd/   (2 x 175 missions)
# plan             -> results/stress_test_L40_isvgd/plans.db                (2 x 252 plans, 1000-iteration traces)
# mission_stress   -> plots/exploration_comparison_stress_L40_isvgd/       (2 x 252 missions)
# calib            -> results/svgd_inference_calibration/dit630.csv          (documentation only)
# Missions and plans are resumable: re-submitting the same command continues where it stopped.
# Analysis afterwards (locally): merge into copies of the original DBs with
#   run_exploration_comparison.py --merge_from <new DB> ..., then plot_exploration_summary.py --known_target
#   and plot_svgd_inference.py.

PARTS=${PARTS:-timing,mission_showcase,plan,mission_stress,calib}
L=${L:-4.0}
LT=$(echo ${L} | tr -d '.')
METHODS=unet630_isvgd,dit630_isvgd
ISVGD_ARGS=${ISVGD_ARGS:-}
MISSION_ARGS="--split stress --methods ${METHODS} --kernels rbf --no_plots --condition ground_truth \
    --seg_budget ${L} --walk_len ${L} --tsp_source phi --gp_goal_source phi --n_iters 25 --n_init 2"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) parts=${PARTS} L=${L} isvgd_args='${ISVGD_ARGS}'"
for PART in ${PARTS//,/ }; do
  echo "[job] $(date) part=${PART}"
  case ${PART} in
    timing)
      srun --unbuffered python -u time_svgd_inference.py --walk_len ${L} ${ISVGD_ARGS} || exit 1 ;;
    mission_showcase)
      srun --unbuffered python -u run_exploration_comparison.py ${MISSION_ARGS} ${ISVGD_ARGS} \
          --truth_db stress_shapes/showcase_25.db --n_variants 7 \
          --tag showcase25_L${LT}_isvgd --out_dir plots/exploration_comparison_showcase25_L${LT}_isvgd || exit 1 ;;
    plan)
      srun --unbuffered python -u run_stress_test.py --parts plan --methods ${METHODS} --walk_len ${L} \
          --n_variants 2 --truth_db stress_shapes/stress_shapes.db --tag L${LT}_isvgd ${ISVGD_ARGS} || exit 1 ;;
    mission_stress)
      srun --unbuffered python -u run_exploration_comparison.py ${MISSION_ARGS} ${ISVGD_ARGS} \
          --truth_db stress_shapes/stress_shapes.db --n_variants 2 \
          --tag stress_L${LT}_isvgd --out_dir plots/exploration_comparison_stress_L${LT}_isvgd || exit 1 ;;
    calib)
      srun --unbuffered python -u calibrate_svgd_inference.py --net dit630 || exit 1 ;;
    *) echo "unknown PART ${PART}"; exit 1 ;;
  esac
done
echo "[job] $(date) finished"
