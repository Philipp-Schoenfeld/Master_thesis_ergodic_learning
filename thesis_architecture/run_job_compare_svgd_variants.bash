#!/bin/bash
# SVGD variants as the solver of the iterations objective (compare_svgd_variants.py), GPU part:
# TSVEC beta 1 / 10 / 100, TSVEC median bandwidth, Gauss-Newton without swarm, Adam-SVGD (SVES), Adam.
# Builds and saves the shared inits (results/svgd_variants/inits.pt) that the Sun job reuses.
# ~4.6k swarms x 500 iterations per variant, budget 12 min each; expected 20-40 min. Resumable per variant.
#SBATCH -J svgd_variants
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 01:30:00
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH -C vram24gb
#SBATCH -c 4
#SBATCH --mem=24G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture

srun --unbuffered python -u compare_svgd_variants.py --variants tsvec,tsvec_b10,tsvec_b100,tsvec_med,gn,sves,adam "$@"
