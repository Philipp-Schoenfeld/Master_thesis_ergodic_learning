#!/bin/bash
#SBATCH -J solver_variants
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 02:30:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx3090
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# Why do the initialisations end on different plateaus? (2026-12-09) Plan part of the stress test
# (126 stress shapes x 2 variants, known target, start (0.5, 0.5), budget 4, 8 candidates, 1000-
# iteration traces) with the SAME initialisations as results/stress_test_L40 but another refiner:
#   lintsvec_b100, unet630_b100, dit630_b100   TSVEC-SVGD at temperature beta = 100 instead of 1
#   unet630_adam, dit630_adam                  Adam-SVGD (beta 100, as linadam) instead of TSVEC
# Same seeds as the existing plans (seed = shape index * 100 + variant), so every plan is paired.
#
#   sbatch run_job_solver_variants.bash          (~1-1.5 h, resumable: re-submit to continue)
# -> results/stress_test_L40_solver/plans.db

METHODS=${METHODS:-lintsvec_b100,unet630_b100,dit630_b100,unet630_adam,dit630_adam}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) methods=${METHODS}"
srun --unbuffered python -u run_stress_test.py --parts plan --methods ${METHODS} --walk_len 4.0 \
    --n_variants 2 --truth_db stress_shapes/stress_shapes.db --tag L40_solver || exit 1
echo "[job] $(date) finished"
