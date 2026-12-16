#!/bin/bash
#SBATCH -J raw_pool_full
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 03:30:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2

# Resumed 8-shape run of generate_raw_pool_metrics.py after job 160917 timed
# out at the 90min limit (dgx-station, 2026-10-01): 4/8 shapes finished in
# memory (~88min) but were never written to disk, because the old script
# only wrote the CSV once at the very end. Measured from that run's own
# per-cell timing prints: avg 37.6s generation + 1.5s scoring = ~39.1s/cell
# (not the ~6.4s/cell the earlier 1-shape smoke test suggested -- likely GPU
# contention on the shared node). generate_raw_pool_metrics.py now appends
# per-shape and skips already-done shapes on restart, so this run picks up
# wherever results/raw_pool_metrics.csv currently stands (shape A only, from
# the original smoke test) and only computes the other 7.
#
# Budget: 7 shapes x 32 cells x ~39.1s = ~146min measured expected, 210min
# (3:30:00) requested for contention margin -- a second timeout is no longer
# destructive since progress is now saved per shape, so this isn't
# over-provisioning against a one-shot risk, just slack for the already
# observed node variance.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

srun --unbuffered python generate_raw_pool_metrics.py \
    --spectral_ckpt ~/Master_thesis/thesis_architecture/checkpoints/cond_spectral_crossattn_ergodic_S256_nxi25_D384_flip0.0_final.pt
