#!/bin/bash
# SVGD variants, Sun FM-Stein part (compare_svgd_variants.py --variants sun): JAX runs on the CPU here
# (no CUDA jaxlib on the cluster), so this job takes no GPU. ~1 ms per trajectory-iteration -> the full
# design is ~5 h; experiments are run in priority order (ref, grad, noise, families, path, chaos) and
# skipped once the 9 h budget would be exceeded. Needs results/svgd_variants/inits.pt from the GPU job:
#   sbatch --dependency=afterok:<GPU job id> run_job_compare_svgd_variants_sun.bash
#SBATCH -J svgd_variants_sun
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 10:00:00
#SBATCH -c 16
#SBATCH --mem=32G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun --unbuffered python -u compare_svgd_variants.py --variants sun --device cpu --minutes_per_variant 540 "$@"
