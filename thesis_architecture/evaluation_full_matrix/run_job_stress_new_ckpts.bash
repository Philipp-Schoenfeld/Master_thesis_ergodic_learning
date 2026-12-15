#!/bin/bash
#SBATCH -J stress_newckpt
#SBATCH -o cluster_logs/%x-%A_%a.out
#SBATCH -e cluster_logs/%x-%A_%a.err
#SBATCH -t 03:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx3090
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --array=0-2
#SBATCH --signal=SIGTERM@120

# Executed-path evaluation of the checkpoints trained on 2026-12-10 (Kontext/2026-12-10_selfsup_unet_
# analyse_und_adam_svgd_plan.md, Sec. 6.7). Plan part of the stress test with the same protocol and
# seeds as results/stress_test_L40, _L40_solver and _L40_solver_gn (126 stress shapes x 2 variants,
# known target, start (0.5, 0.5), budget 4, 8 candidates, 1000-iteration traces), every checkpoint
# with all five refiners (TSVEC beta 1 / beta 10 / beta 100, Adam-SVGD, TSVEC without swarm
# coupling), so each new row pairs with its predecessor at the same refiner:
#
#   array index -> tag                      checkpoint                              predecessor
#     0          L40_selfsup_v2_fix         selfsup v2 (job 268780)                 selfsup
#     1          L40_selfsup_v2_unroll      selfsup v2 + unroll term (job 268781)   selfsup
#     2          L40_unroll630              U-Net λ=630 + unroll term (job 268782)  unet630
#
# Task 2 loads the network through the 'unroll630' pattern from ~/Master_thesis/transfer/ (subfolder
# 2026-12-12_unroll/, rsynced there). The unet630 pattern excludes '_UNROLL' since 2026-12-12, so
# that file never replaces the unet630 baseline.
# -C rtx3090 as for L40_solver / L40_solver_gn: the plans store wall-clock times.
#
#   cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix
#   sbatch run_job_stress_new_ckpts.bash               # all three (~1-1.5 h each, 3 GPUs)
#   sbatch --array=2 run_job_stress_new_ckpts.bash     # one of them; resumable: re-submit to continue
# -> results/stress_test_<tag>/plans.db
# Analysis afterwards (locally): python analyze_refiner_variants.py
#   (renames selfsup* of the two selfsup DBs to selfsup_v2* / selfsup_v2u*, pairs new vs. old)

I=${SLURM_ARRAY_TASK_ID:?array index}
CK=~/Master_thesis/thesis_architecture/checkpoints
SELFSUP_FIX=${CK}/selfsup_selfsup_particles_date_12_10_13h47min_nxi25_D384_N256_K8_div2_T128_DIVKER-k0.5_STARTC_RESID0.5-s0.9_final.pt
SELFSUP_UNROLL=${CK}/selfsup_selfsup_particles_date_12_10_13h47min_nxi25_D384_N256_K8_div2_T128_DIVKER-k0.5_STARTC_RESID0.5-s0.9_UNROLL-s8-w300_final.pt
UNROLL630=~/Master_thesis/transfer/2026-12-12_unroll/cond_particles_crossattn_flow_matching_particle_ergodic_date_12_10_15h42min_nxi25_D384_N256_C25_flip0.0_START_FLAT2400_CPS_INPAINT_LAMERG50_ERGLOSS-SINKHORN-w630-blur0.05-tp2_UNROLL-s8-w630_final.pt
SELFSUP_METHODS=selfsup,selfsup_b10,selfsup_b100,selfsup_adam,selfsup_gn
UNROLL_METHODS=unroll630,unroll630_b10,unroll630_b100,unroll630_adam,unroll630_gn

case ${I} in
    0) TAG=L40_selfsup_v2_fix;    METHODS=${SELFSUP_METHODS}; EXTRA="--selfsup_ckpt ${SELFSUP_FIX}";    NEED=${SELFSUP_FIX} ;;
    1) TAG=L40_selfsup_v2_unroll; METHODS=${SELFSUP_METHODS}; EXTRA="--selfsup_ckpt ${SELFSUP_UNROLL}"; NEED=${SELFSUP_UNROLL} ;;
    2) TAG=L40_unroll630;         METHODS=${UNROLL_METHODS};  EXTRA="";                                 NEED=${UNROLL630} ;;
    *) echo "unknown array index ${I}"; exit 1 ;;
esac
if [ ! -f "${NEED}" ]; then
    echo "[job] checkpoint missing: ${NEED}"
    exit 1
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix
mkdir -p cluster_logs

echo "[job] $(date) job=${SLURM_ARRAY_JOB_ID}_${I} node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) tag=${TAG} methods=${METHODS}"
echo "[job] checkpoint: ${NEED}"
srun --unbuffered python -u run_stress_test.py --parts plan --methods ${METHODS} --walk_len 4.0 \
    --n_variants 2 --truth_db stress_shapes/stress_shapes.db --tag ${TAG} ${EXTRA} || exit 1
echo "[job] $(date) finished (exit 0)"
