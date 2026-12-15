#!/bin/bash
# Self-supervised fine-tuning of the selfsup U-Net on "SVGD iterations until the ergodic error has
# converged" (flow_matching_runner_particles_svgditers.py, math in svgd_iters_reward.py).
# Starts from the trained selfsup checkpoint (the benchmarks' `selfsup`), 750-shape train split,
# 25 held-out shapes evaluated every epoch, W&B logging.
#
# Usage:  sbatch [-J name] run_job_selfsup_svgditers.bash [TAG] [extra runner args ...]
#   TAG defaults to v1. The runner appends every non-default setting to the run name
#   (_kl1, _lr3e-06, _B16, ...), so several configurations can share one TAG. Examples:
#     sbatch -J svgditers_base run_job_selfsup_svgditers.bash v1
#     sbatch -J svgditers_kl1  run_job_selfsup_svgditers.bash v1 --kl_weight 1
#     sbatch -J svgditers_slow -C vram24gb run_job_selfsup_svgditers.bash v1 --kl_weight 1 --lr 3e-6 --mini_batch 16
#
# Resume: submitting the same command again continues the latest checkpoint of that run (SIGTERM
# 120 s before the time limit saves the last completed epoch).
# Wall-time: test job 262001 (RTX 2080 Ti) measured 1.3 s solver time per step of 32 swarms
# -> ~3 min per epoch over 750 shapes, ~2 h for 40 epochs; 4 h leaves room for slower steps.
#SBATCH -J svgditers
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 04:00:00
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --signal=SIGTERM@120

TAG=${1:-v1}
[ $# -gt 0 ] && shift

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture

echo "TAG=${TAG}  extra args: $*"
srun --unbuffered python -u flow_matching_runner_particles_svgditers.py \
    --epochs 40 \
    --timestamp "${TAG}" \
    --use_wandb \
    "$@"
