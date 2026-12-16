#!/bin/bash
#SBATCH -J selfsup_v2
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 2-00:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=24G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# Self-supervised generator, retrained with the opt-in fixes of 2026-12-10
# (Kontext/2026-12-10_selfsup_unet_analyse_und_adam_svgd_plan.md, Sec. 5.4):
#   --solver_T 128                    the refiner's curve resolution (was 100: smoothness 2.1x too strong)
#   --diversity_mode curve_kernel     candidates' similarity in TSVEC's fixed kernel on the rendered
#     --diversity_weight 2              curves, hinge above k 0.5. The old reward was scale-invariant
#     --kernel_k_max 0.5                (0.886 at any spread) and measured control points; the old
#                                       candidates sit at k = 0.86-0.98. Weight: at the old checkpoint
#                                       |grad E| / |grad penalty| = 7.5 (E = 0.34 per candidate), so 2
#                                       gives the repulsion a quarter of the energy's pull.
#   --start_cond                      start point as input (FiLM) + hard pin of control point 0
#   --residual_frac 0.5               half of the targets as residuals of a random partial path,
#                                       starting where that path ended
# Variant 'unroll' adds the solver-aware term (solver_unroll.py): mean spectral error over 8
# differentiable kernel-free TSVEC steps, weight 300 (= the ergodic weight inside the energy,
# 0.5 * 600; at the old checkpoint this gives half the energy's gradient norm).
#
# Same model, data and schedule as the existing checkpoint (D384, 256 particles, K 8, 500 epochs,
# mini-batch 32). Resumes from the run's last checkpoint if one exists.
#
#   sbatch run_job_selfsup_v2.bash fix
#   sbatch run_job_selfsup_v2.bash unroll

VARIANT=${1:?variant: fix | unroll}
DIV_W=2
MARK="_K8_div${DIV_W}_T128_DIVKER-k0.5_STARTC_RESID0.5-s0.9"
EXTRA=""
if [ "$VARIANT" = "unroll" ]; then
    EXTRA="--unroll_steps 8 --unroll_weight 300"
    MARK="${MARK}_UNROLL-s8-w300"
elif [ "$VARIANT" != "fix" ]; then
    echo "unknown variant $VARIANT"; exit 1
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture

ARGS="--D 384 --n_particles 256 --n_candidates 8 --epochs 500 --mini_batch 32 \
      --save_every 20 --viz_every 50 --keep_checkpoints 1 \
      --solver_T 128 --diversity_mode curve_kernel --diversity_weight ${DIV_W} --kernel_k_max 0.5 \
      --start_cond --residual_frac 0.5 --residual_strength 0.9 ${EXTRA} --use_wandb"

FINAL_DONE=$(ls checkpoints/selfsup_selfsup_particles_*_nxi25_D384_N256${MARK}_final.pt 2>/dev/null | head -1)
LATEST=$(ls -t checkpoints/selfsup_selfsup_particles_*_nxi25_D384_N256${MARK}_ep[0-9]*.pt 2>/dev/null | head -1)

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) variant=${VARIANT}"
if [ -f "$FINAL_DONE" ]; then
    echo "Run already finished ($FINAL_DONE) -- nothing to do."
elif [ -f "$LATEST" ]; then
    echo "Resuming from: $LATEST"
    srun --unbuffered python -u flow_matching_runner_particles_selfsupervised.py --resume "$LATEST" $ARGS
else
    srun --unbuffered python -u flow_matching_runner_particles_selfsupervised.py $ARGS
fi
echo "[job] $(date) finished"
