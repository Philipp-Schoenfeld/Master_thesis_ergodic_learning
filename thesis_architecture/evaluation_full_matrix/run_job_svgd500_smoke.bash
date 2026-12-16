#!/bin/bash
#SBATCH -J svgd500_smoke
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:15:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2

# Smoke test for extend_svgd500.py: 1 shape only, to verify the belief/phi
# reconstruction + cached-trajectory reload + SVGD-500 refinement path
# before running the full 8-shape extension.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

srun --unbuffered python extend_svgd500.py --shapes A \
    --spectral_ckpt ~/Master_thesis/thesis_architecture/checkpoints/cond_spectral_crossattn_ergodic_S256_nxi25_D384_flip0.0_final.pt
