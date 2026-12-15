#!/bin/bash
#SBATCH -J solver_gn
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 05:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx3090
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# Which refiner should follow the learned initialisation? (2026-12-10, results/svgd_variants:
# from the same selfsup start the kernel-free TSVEC step reached the beta-1 benchmark level in a
# median of 14 iterations, beta 1 needed 335.) Plan part of the stress test, same protocol and
# seeds as results/stress_test_L40 and results/stress_test_L40_solver (126 stress shapes x 2
# variants, known target, start (0.5, 0.5), budget 4, 8 candidates, 1000-iteration traces):
#   <init>_gn     TSVEC step without the SVGD kernel (Gauss-Newton per candidate, beta 1)
#   <init>_b10    TSVEC-SVGD at beta 10 (mild; beta 100 already lives in L40_solver)
#   selfsup*      the self-supervised generator (selfsup_planner.DEFAULT_SELFSUP_CKPT) with the
#                 usual refiner (beta 1), beta 10, beta 100, Adam-SVGD and kernel-free
# Same seeds as the existing plans (seed = shape index * 100 + variant), so every plan is paired.
# -C rtx3090 as for L40_solver: the plans store wall-clock times.
#
#   sbatch run_job_solver_gn.bash        (~3-4 h, resumable: re-submit to continue)
# -> results/stress_test_L40_solver_gn/plans.db
# Analysis afterwards (locally): python analyze_refiner_variants.py --parts stress

METHODS=${METHODS:-selfsup,selfsup_b10,selfsup_b100,selfsup_adam,selfsup_gn,unet630_b10,unet630_gn,dit630_b10,dit630_gn,lintsvec_b10,lintsvec_gn}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) methods=${METHODS}"
srun --unbuffered python -u run_stress_test.py --parts plan --methods ${METHODS} --walk_len 4.0 \
    --n_variants 2 --truth_db stress_shapes/stress_shapes.db --tag L40_solver_gn || exit 1
echo "[job] $(date) finished"
