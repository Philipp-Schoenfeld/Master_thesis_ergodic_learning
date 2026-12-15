#!/bin/bash
#SBATCH -J svgd500_full
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 01:00:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2

# Full 8-shape run of extend_svgd500.py, after a clean 1-shape smoke test
# (job 160804: 32 rows, 5:25 elapsed, values sanity-checked -- ground_truth
# collapses toward 0 as expected since phi there IS the exact truth, other
# 3 conditions show distinct non-trivial values). Estimated ~33 min for the
# full 8 shapes (90s fixed overhead + ~235s/shape); -t 01:00:00 gives ~1.8x
# margin without over-requesting.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

srun --unbuffered python extend_svgd500.py \
    --spectral_ckpt ~/Master_thesis/thesis_architecture/checkpoints/cond_spectral_crossattn_ergodic_S256_nxi25_D384_flip0.0_final.pt
