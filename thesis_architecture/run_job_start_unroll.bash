#!/bin/bash
#SBATCH -J start_unroll
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 2-00:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=12G
#SBATCH -c 2
#SBATCH --signal=SIGTERM@120

# CFM + ErgLoss (the unet630 configuration) plus the solver-aware unroll term of 2026-12-10
# (solver_unroll.py; Kontext/2026-12-10_selfsup_unet_analyse_und_adam_svgd_plan.md, Sec. 5.4):
# the clean estimate of every training sample is passed through N differentiable kernel-free
# TSVEC steps (Gauss-Newton with TSVEC's preconditioner and damping) and the mean spectral error
# over those steps is added to the loss. It rewards starts from which the refiner moves fast,
# not only starts that are good by themselves.
#
# Everything else is identical to the unet630 run (run_job_start_lm_lambda.bash 630 ERG50):
# start-conditioned CFM, Sinkhorn ErgLoss w630, --target_cps --start_inpaint, teacher-study DB,
# 180 epochs x 25 copies, so the finished checkpoint is directly comparable to unet630.
#   steps:  8 (the selfsup analysis: GN reaches the benchmark level in a median of 14 steps)
#   weight: 630 (= lambda_erg, i.e. the unroll term enters with the same multiplier as ErgLoss)
#
#   sbatch run_job_start_unroll.bash            # steps 8, weight 630
#   sbatch run_job_start_unroll.bash 8 1260     # other steps / weight
#
# Length: the unet630 run needed 17-22 h; the 8 extra solver steps (checkpointed, float32,
# 50x50 solves) add an estimated 20-40 %, hence the 2-day limit. Resumes from its checkpoint.

STEPS=${1:-8}
WEIGHT=${2:-630}
EPOCHS=180
COPIES=25
MARK="_START_FLAT2400_CPS_INPAINT_LAMERG50_ERGLOSS-SINKHORN-w630-blur0.05-tp2_UNROLL-s${STEPS}-w${WEIGHT}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture

ARGS="--nxi 25 --D 384 --n_particles 256 --copies_per_char ${COPIES} --p_flip 0.0 \
      --epochs ${EPOCHS} --mini_batch 256 --save_every 10 --viz_every 50 \
      --lambda_erg 630 --erg_metric sinkhorn --sinkhorn_blur 0.05 --erg_t_power 2 \
      --target_cps --start_inpaint --tag LAMERG50 --keep_checkpoints 1 \
      --erg_unroll_steps ${STEPS} --erg_unroll_weight ${WEIGHT} \
      --db ergodic_dataset_lm_nxi25.db --use_wandb"

FINAL_DONE=$(ls checkpoints/*${MARK}_final.pt 2>/dev/null | head -1)
LATEST=$(ls -t checkpoints/*${MARK}_ep[0-9]*.pt 2>/dev/null | head -1)

echo "Node: $(hostname)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)  unroll steps=${STEPS} weight=${WEIGHT}  start: $(date)"
if [ -f "$FINAL_DONE" ]; then
    echo "Run already finished ($FINAL_DONE) -- nothing to do."
elif [ -f "$LATEST" ]; then
    echo "Resuming from: $LATEST"
    srun --unbuffered python flow_matching_runner_start.py --resume "$LATEST" $ARGS
else
    srun --unbuffered python flow_matching_runner_start.py $ARGS
fi
echo "end: $(date)"
