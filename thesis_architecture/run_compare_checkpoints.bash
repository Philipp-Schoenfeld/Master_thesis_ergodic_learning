#!/bin/bash
#SBATCH -J cmp_ckpt
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:30:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=16G
#SBATCH -c 4

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture

echo "Knoten: $(hostname)   Start: $(date)"
python -u compare_checkpoints_cluster.py
echo "Ende: $(date)"
