#!/bin/bash
# Timing and smoke test of the SVGD-iterations objective (flow_matching_runner_particles_svgditers.py)
# on the debug QOS, which starts quickly. 48 training targets, 2 epochs, full budget (500 iterations,
# swarms of 8 like the benchmarks). Read off:
#   * "first step: solver ...s"         -> seconds per training step, minutes per epoch of the full run
#   * "val tau ..." at epoch 0           -> must equal the reference run's numbers (paired check)
#   * train/val tau over the 2 epochs    -> sanity only, 2 epochs are no training
#SBATCH -J svgditers_test
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:45:00
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture

srun --unbuffered python -u test_svgd_iters_reward.py || { echo "[ABORT] unit tests failed"; exit 1; }

srun --unbuffered python -u flow_matching_runner_particles_svgditers.py \
    --n_train_shapes 48 \
    --epochs 2 \
    --viz_every 1 \
    --save_every 0 \
    --timestamp test${SLURM_JOB_ID} \
    --save_model checkpoints/svgditers_test/selfsup.pt
