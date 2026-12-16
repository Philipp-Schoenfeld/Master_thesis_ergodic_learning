#!/usr/bin/env bash
#SBATCH --job-name=phase01_multisolver_gpu
#SBATCH --qos=debug
#SBATCH -t 04:00:00
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH -C vram24gb
#SBATCH --signal=SIGTERM@120
#SBATCH --output=phase01_gpu-%j.out
#SBATCH --error=phase01_gpu-%j.err

# NOTE: Do NOT specify `-p stud` (closed since 2026-10-16; default `main` partition is used).
# Submit ONLY via `sbatch run_job_phase01_debug.bash` (never via `srun bash ...`).
# U-Net slot: old500 (user's recorded best U-Net); override with UNET_MODEL=unet630|lm1300 for ablations.

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

UNET_MODEL="${UNET_MODEL:-old500}"

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix/phase01_multisolver

echo "=== Phase 0.2: GPU Few-Step ODE Sweep (25 shapes x 16 cands, unet=${UNET_MODEL}) ==="
srun --unbuffered python run_phase0_fewstep.py \
    --n_shapes 25 --n_cand 16 \
    --steps 2 4 8 12 16 25 50 100 \
    --models dit630 "${UNET_MODEL}" selfsup \
    --device cuda \
    --out_dir results/phase0_fewstep_cluster_gpu

echo "=== Phase 1 (arclen_weights): GPU Static 3-Solver, Closed Obstacles & Stratified OOD ==="
srun --unbuffered python run_phase1_init_sensitivity.py \
    --sections static obstacles ood \
    --n_shapes 25 --n_cand 20 --cfm_steps 16 \
    --unet_model "${UNET_MODEL}" \
    --solvers tsvec adam sun \
    --iters_tsvec 150 --iters_adam 300 --iters_sun 600 --ref_iters 1000 --iters_obs 200 \
    --ood_cases 25 --ood_ref_iters 1000 \
    --arclen_weights \
    --device cuda \
    --out_dir results/phase1_init_sensitivity_cluster_gpu_arclen
