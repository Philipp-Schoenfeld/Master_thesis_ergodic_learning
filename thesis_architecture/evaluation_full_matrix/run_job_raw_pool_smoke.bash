#!/bin/bash
#SBATCH -J raw_pool_smoke
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:30:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2

# Smoke test for generate_raw_pool_metrics.py: 1 shape, verifies real
# candidate generation + full-metric scoring of all 30 raw candidates
# before running the full 8-shape job (~35-40 min estimated).

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

srun --unbuffered python generate_raw_pool_metrics.py --shapes A \
    --spectral_ckpt ~/Master_thesis/thesis_architecture/checkpoints/cond_spectral_crossattn_ergodic_S256_nxi25_D384_flip0.0_final.pt
