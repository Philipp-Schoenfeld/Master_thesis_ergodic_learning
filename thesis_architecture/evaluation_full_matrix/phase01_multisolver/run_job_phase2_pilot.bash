#!/usr/bin/env bash
#SBATCH --job-name=phase2_multisolver_pilot
#SBATCH -t 04:00:00
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH -C vram24gb
#SBATCH --signal=SIGTERM@120
#SBATCH --output=phase2_pilot-%j.out
#SBATCH --error=phase2_pilot-%j.err

# NOTE: Do NOT specify `-p stud` (closed since 2026-10-16; default `main` partition is used).
# Submit ONLY via `sbatch run_job_phase2_pilot.bash` (never via `srun bash ...`).

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

# Require explicit user choice of U-Net (do not silently override best_models.json).
UNET_MODEL="${UNET_MODEL:?Set UNET_MODEL=old500|unet630|lm1300 (e.g. sbatch --export=ALL,UNET_MODEL=old500 ...)}"

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix/phase01_multisolver

srun --unbuffered python run_phase2_pilot.py \
    --n_shapes 5 --n_variants 2 --n_rounds 5 --n_init 10 \
    --cfm_steps 16 --unet_model "${UNET_MODEL}" --seg_budget 5.0 \
    --solvers tsvec adam sun \
    --iters_tsvec 40 --iters_adam 100 --iters_sun 60 \
    --kernels rbf ak \
    --resume \
    --device cuda \
    --out_dir results/phase2_pilot_gpu
