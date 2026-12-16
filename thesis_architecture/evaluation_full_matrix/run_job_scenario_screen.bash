#!/bin/bash
#SBATCH -J scen_screen
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 05:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# Scenario screening for the 2D showcase benchmark (run_exploration_comparison.py, opt-in flags):
# which mission settings let the learned initialisation show its advantage? Every configuration is a
# reduced comparison (RBF belief, 25 heldout shapes x 2 variants, 5 rounds, nets dit630 / unet630 /
# old500 against lintsvec, linadam, gpgoal, tsp_fill, linray), tables only, own DB per configuration:
#   plots/exploration_comparison_screen_<config>/exploration_comparison_screen_<config>.db
# Analysis afterwards (locally): python analyze_scenario_screen.py
#
# GROUP selects the configurations of this job (one GPU each, ~1.5-2.5 h):
#   GROUP=1 sbatch run_job_scenario_screen.bash    # s0_ref s1_bud s2_bud_it25 s7_gt_bud_it0
#   GROUP=2 sbatch run_job_scenario_screen.bash    # s3_ten_bud s4_half_bud s8_gt_bud_it25_c2
#   GROUP=3 sbatch run_job_scenario_screen.bash    # s5_gt_bud s6_gt_bud_it25 s9_gt
# Second stage (2026-12-01): known target, 25 iterations / 2 candidates, EQUAL path length per round
# for every method (--walk_len = --seg_budget = L), with the myopic baselines and the full-budget
# references (500 iterations / 8 candidates); s8 only gets the methods it still lacks (~1 h):
#   GROUP=4 sbatch run_job_scenario_screen.bash    # s8_gt_bud_it25_c2 s10_gt_L35 s11_gt_L40 s12_gt_L50
# Third stage (2026-12-14): ACTIVE SENSING (zero prior knowledge, the benchmark setting) with EQUAL path
# length per round for every method (--walk_len = --seg_budget = L; in the benchmark lintsvec drives ~6.8
# per round, the networks ~5.0, and E_truth falls with the driven length), benchmark solver budget
# (500 iterations / 8 candidates) and the fast budget (25 iterations); ~2 h per configuration:
#   GROUP=5 sbatch -t 08:00:00 run_job_scenario_screen.bash   # s13_as_L40 s14_as_L50 s15_as_L40_it25
#   GROUP=5 KERNELS=ak sbatch -t 08:00:00 run_job_scenario_screen.bash   # same with the AK belief
# Resumable: finished missions are skipped, re-submitting the same command continues.

GROUP=${GROUP:?set GROUP=1|2|3|4|5}
KERNELS=${KERNELS:-rbf}
N_VAR=${N_VAR:-2}
BUD="--seg_budget 6.1"
KNOWN_SRC="--tsp_source phi --gp_goal_source phi"   # known density: debt-aware baseline goals
GT_FAST="--condition ground_truth ${KNOWN_SRC} --n_iters 25 --n_init 2"

DEFAULT_METHODS=dit630,unet630,old500,lintsvec,linadam,gpgoal,tsp_fill,linray
case ${GROUP} in
  1) CONFIGS="s0_ref s1_bud s2_bud_it25 s7_gt_bud_it0" ;;
  2) CONFIGS="s3_ten_bud s4_half_bud s8_gt_bud_it25_c2" ;;
  3) CONFIGS="s5_gt_bud s6_gt_bud_it25 s9_gt" ;;
  4) CONFIGS="s8_gt_bud_it25_c2 s10_gt_L35 s11_gt_L40 s12_gt_L50"
     DEFAULT_METHODS=dit630,unet630,smc,cgreedy,tsp_fill,lintsvec,lintsvec_full,linadam_full ;;
  5) CONFIGS="s13_as_L40 s14_as_L50 s15_as_L40_it25"
     DEFAULT_METHODS=dit630,unet630,lintsvec,linadam,gpgoal,tsp_fill,smc,cgreedy ;;
  *) echo "unknown GROUP ${GROUP}"; exit 1 ;;
esac
METHODS=${METHODS:-${DEFAULT_METHODS}}

config_args() {
  case $1 in
    s0_ref)            echo "" ;;
    s1_bud)            echo "${BUD}" ;;
    s2_bud_it25)       echo "${BUD} --n_iters 25" ;;
    s3_ten_bud)        echo "--condition ten_samples ${BUD}" ;;
    s4_half_bud)       echo "--condition half_known ${BUD} ${KNOWN_SRC}" ;;
    s5_gt_bud)         echo "--condition ground_truth ${BUD} ${KNOWN_SRC}" ;;
    s6_gt_bud_it25)    echo "--condition ground_truth ${BUD} ${KNOWN_SRC} --n_iters 25" ;;
    s7_gt_bud_it0)     echo "--condition ground_truth ${BUD} ${KNOWN_SRC} --n_iters 0" ;;
    s8_gt_bud_it25_c2) echo "--condition ground_truth ${BUD} ${KNOWN_SRC} --n_iters 25 --n_init 2" ;;
    s9_gt)             echo "--condition ground_truth ${KNOWN_SRC}" ;;
    s10_gt_L35)        echo "${GT_FAST} --seg_budget 3.5 --walk_len 3.5" ;;
    s11_gt_L40)        echo "${GT_FAST} --seg_budget 4.0 --walk_len 4.0" ;;
    s12_gt_L50)        echo "${GT_FAST} --seg_budget 5.0 --walk_len 5.0" ;;
    s13_as_L40)        echo "--seg_budget 4.0 --walk_len 4.0" ;;
    s14_as_L50)        echo "--seg_budget 5.0 --walk_len 5.0" ;;
    s15_as_L40_it25)   echo "--seg_budget 4.0 --walk_len 4.0 --n_iters 25" ;;
  esac
}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) group=${GROUP}"
for C in ${CONFIGS}; do
  [ "${KERNELS}" = "rbf" ] && TAG=${C} || TAG=${C}_${KERNELS//,/_}
  OUT_DIR=plots/exploration_comparison_screen_${TAG}
  echo "[job] $(date) config ${C}: $(config_args ${C})"
  srun --unbuffered python -u run_exploration_comparison.py \
      --methods ${METHODS} --kernels ${KERNELS} --n_variants ${N_VAR} --no_plots \
      --tag screen_${TAG} --out_dir ${OUT_DIR} \
      $(config_args ${C}) || exit 1
done
echo "[job] $(date) finished"
