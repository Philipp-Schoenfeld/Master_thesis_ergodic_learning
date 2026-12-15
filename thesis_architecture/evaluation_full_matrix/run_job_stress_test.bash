#!/bin/bash
#SBATCH -J stress_test
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 04:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# Stress test of the learned initialisation on the systematic target families of stress_shapes.py
# (7 families x 3 difficulty levels x 6 instances = 126 fresh shapes, stress_shapes/stress_shapes.db).
# Known target density, the same path budget L per round for every method.
#
#   PART=mission L=4.0 sbatch run_job_stress_test.bash   # 5-round missions, all methods (~1.5 h)
#   PART=plan    L=4.0 sbatch run_job_stress_test.bash   # single plans, anytime traces (~45 min)
#
# mission -> plots/exploration_comparison_stress_L<L>/exploration_comparison_stress_L<L>.db
# plan    -> results/stress_test_L<L>/plans.db
# Analysis afterwards (locally): python run_stress_test.py --parts analysis --walk_len <L> --mission_db <mission DB>
#   (plan and analysis share the folder results/stress_test_L<L without dot>, e.g. L40)
# Resumable: finished missions / plans are skipped, re-submitting the same command continues.
#
# Opt-in (mission part only): another truth DB and run name, e.g. the showcase subset of
# select_showcase_shapes.py (25 shapes with the largest network advantage, 7 variants as in the 3D runs):
#   PART=mission L=4.0 N_VAR=7 TRUTH_DB=stress_shapes/showcase_25.db NAME=showcase25 sbatch run_job_stress_test.bash
#   -> plots/exploration_comparison_showcase25_L40/ ; summary figures afterwards (locally):
#      python plot_exploration_summary.py --known_target --dir plots/exploration_comparison_showcase25_L40/extended \
#          --db plots/exploration_comparison_showcase25_L40/exploration_comparison_showcase25_L40.db
#
# Opt-in (plan part, 2026-12-07): TRUTH_DB / NAME also apply to the plan part. With the default NAME=stress the
# plan folder stays results/stress_test_L<L>; any other NAME gives results/stress_test_<NAME>_L<L>, e.g. the
# target-group families of `stress_shapes.py --set groups` (letters, cracks; 36 shapes, ~15 min):
#   PART=plan L=4.0 TRUTH_DB=stress_shapes/stress_groups.db NAME=groups sbatch run_job_stress_test.bash
#   -> results/stress_test_groups_L40/plans.db ; analysis afterwards (locally):
#      python run_stress_test.py --parts analysis --truth_db stress_shapes/stress_groups.db --out_dir results/stress_test_groups_L40
#      python analyze_target_groups.py

PART=${PART:?set PART=mission|plan}
L=${L:-4.0}
LT=$(echo ${L} | tr -d '.')
N_VAR=${N_VAR:-2}
TRUTH_DB=${TRUTH_DB:-stress_shapes/stress_shapes.db}
NAME=${NAME:-stress}
MISSION_METHODS=${MISSION_METHODS:-unet630,dit630,smc,cgreedy,tsp,tsp_fill,lintsvec,lintsvec_full,linadam_full,gpgoal,linray,rw,lawn}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) part=${PART} L=${L} name=${NAME} truth_db=${TRUTH_DB} n_var=${N_VAR}"
case ${PART} in
  mission)
    srun --unbuffered python -u run_exploration_comparison.py \
        --truth_db ${TRUTH_DB} --split stress \
        --methods ${MISSION_METHODS} --kernels rbf --n_variants ${N_VAR} --no_plots \
        --condition ground_truth --seg_budget ${L} --walk_len ${L} --tsp_source phi --gp_goal_source phi \
        --n_iters 25 --n_init 2 \
        --tag ${NAME}_L${LT} --out_dir plots/exploration_comparison_${NAME}_L${LT} || exit 1 ;;
  plan)
    if [ "${NAME}" = "stress" ]; then PLAN_TAG=L${LT}; else PLAN_TAG=${NAME}_L${LT}; fi
    srun --unbuffered python -u run_stress_test.py --parts plan --walk_len ${L} --n_variants ${N_VAR} \
        --truth_db ${TRUTH_DB} --tag ${PLAN_TAG} || exit 1 ;;
  *) echo "unknown PART ${PART}"; exit 1 ;;
esac
echo "[job] $(date) finished"
