#!/bin/bash
#SBATCH -J eval_erg_probe2
#SBATCH -t 00:20:00
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture
CKPT="checkpoints/cond_spectral_crossattn_ergodic_dfl_flow_matching_ergodic_date_10_16_14h49min_S256_nxi25_D384_C75_flip0.0_final.pt"
srun --unbuffered python evaluation_full_matrix/eval_dfl_ergodicity_svgd.py \
    --checkpoint "$CKPT" --n_per_shape 5 --n_iters 100 --shapes_limit 5 \
    --out eval_results/probe2.json
