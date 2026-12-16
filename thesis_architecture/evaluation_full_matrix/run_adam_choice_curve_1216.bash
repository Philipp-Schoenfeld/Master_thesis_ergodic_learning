#!/bin/bash
#SBATCH -J adam_curve
#SBATCH --output=adam_choice_curve_1216-%j.log
#SBATCH --time=00:30:00
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=12G
#SBATCH -c 4
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
srun --unbuffered python -u adam_choice_curve_1216.py "adam_choice_curve_1216-${SLURM_JOB_ID}.csv"
echo "Experiment finished"
