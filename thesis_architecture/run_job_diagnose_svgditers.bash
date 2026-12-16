#!/bin/bash
# Diagnosis of the SVGD-iterations objective (diagnose_svgditers.py): seven experiments on the initial
# selfsup U-Net and the three trained checkpoints of jobs 262025-262027. ~16k swarms x 500 SVGD
# iterations plus 16 parameter-space gradients; expected ~15-20 min on one GPU. Resumable per part.
# Output: results/svgditers_diagnosis/*.npz (pull and analyse locally with analyze_svgditers_diagnosis.py).
#SBATCH -J svgditers_diag
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 01:00:00
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH -C vram24gb
#SBATCH -c 4
#SBATCH --mem=24G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture

srun --unbuffered python -u diagnose_svgditers.py "$@"
