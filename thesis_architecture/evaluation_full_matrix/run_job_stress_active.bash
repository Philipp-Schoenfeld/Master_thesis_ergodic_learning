#!/bin/bash
#SBATCH -J stress_active
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 12:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# Stress families of stress_shapes.py (7 families x 3 levels x 6 instances = 126 shapes) in the
# ACTIVE-SENSING benchmark: target density unknown, GP belief from the sensor measurements (RBF or
# Attentive Kernel), default mission settings of run_exploration_comparison.py (5 rounds, 500 SVGD
# iterations, 8 candidates, walk_len 6.1, no path cap, TSP / GP-goal on the posterior mean) --
# i.e. no --condition and no --seg_budget.
#
# One job per (kernel, method group), each with its own DB (runs in parallel, GPU limit 3):
#   KERNEL=rbf GROUP=all  sbatch run_job_stress_active.bash     # every method, RBF belief (~3.5 h)
#   KERNEL=ak  GROUP=nets sbatch run_job_stress_active.bash     # networks, AK belief (~4 h)
#   KERNEL=ak  GROUP=solv sbatch run_job_stress_active.bash     # SVGD solvers + greedy, AK (~4 h)
#   KERNEL=ak  GROUP=path sbatch run_job_stress_active.bash     # path baselines, AK (~3 h)
# -> plots/exploration_comparison_stress_active_<KERNEL>_<GROUP>/exploration_comparison_stress_active_<KERNEL>_<GROUP>.db
# Merge afterwards (add-only) into plots/exploration_comparison_stress_active/ with
#   run_exploration_comparison.py --tag stress_active ... --kernels rbf,ak --no_plots --merge_from <the 4 DBs>
# Resumable: finished missions are skipped, re-submitting the same command continues.
#
# Opt-in (2026-12-07): another truth DB and run name (defaults reproduce the runs above), e.g. the
# target-group families of `stress_shapes.py --set groups` (letters, cracks; 36 shapes x 2 variants):
#   KERNEL=rbf GROUP=all TRUTH_DB=stress_shapes/stress_groups.db NAME=groups_active sbatch -t 04:00:00 run_job_stress_active.bash
#   KERNEL=ak  GROUP=all TRUTH_DB=stress_shapes/stress_groups.db NAME=groups_active sbatch -t 08:00:00 run_job_stress_active.bash
#   -> plots/exploration_comparison_groups_active_<KERNEL>_all/exploration_comparison_groups_active_<KERNEL>_all.db
#   analysis afterwards (locally), per kernel:
#      python run_stress_test.py --parts analysis --truth_db stress_shapes/stress_groups.db --kernel <KERNEL> \
#          --out_dir results/groups_active_<KERNEL> \
#          --mission_db plots/exploration_comparison_groups_active_<KERNEL>_all/exploration_comparison_groups_active_<KERNEL>_all.db

KERNEL=${KERNEL:?set KERNEL=rbf|ak}
GROUP=${GROUP:?set GROUP=all|nets|solv|path}
N_VAR=${N_VAR:-2}
TRUTH_DB=${TRUTH_DB:-stress_shapes/stress_shapes.db}
NAME=${NAME:-stress_active}
M_NETS=unet630,dit630,old500
M_SOLV=selfsup,lintsvec,linadam,smc,cgreedy,igreedy
M_PATH=tsp,tsp_fill,gpgoal,linray,rw,lawn
# opt-in: an explicit METHODS list (GROUP is then only the tag of the own DB), e.g. to split a group
# over extra (scavenger) jobs:  KERNEL=ak GROUP=path_b METHODS=gpgoal,linray sbatch --qos=scavenger ...
if [ -z "${METHODS}" ]; then
  case ${GROUP} in
    all)  METHODS=${M_NETS},${M_SOLV},${M_PATH} ;;
    nets) METHODS=${M_NETS} ;;
    solv) METHODS=${M_SOLV} ;;
    path) METHODS=${M_PATH} ;;
    *) echo "unknown GROUP ${GROUP}"; exit 1 ;;
  esac
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) kernel=${KERNEL} group=${GROUP} methods=${METHODS} n_var=${N_VAR} truth_db=${TRUTH_DB} name=${NAME}"
srun --unbuffered python -u run_exploration_comparison.py \
    --truth_db ${TRUTH_DB} --split stress \
    --methods ${METHODS} --kernels ${KERNEL} --n_variants ${N_VAR} --no_plots \
    --tag ${NAME}_${KERNEL}_${GROUP} || exit 1
echo "[job] $(date) finished"
