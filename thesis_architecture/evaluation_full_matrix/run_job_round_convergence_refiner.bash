#!/bin/bash
#SBATCH -J round_conv_ref
#SBATCH -o cluster_logs/%x-%A_%a.out
#SBATCH -e cluster_logs/%x-%A_%a.err
#SBATCH -t 8:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --array=0-8
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120

# Per-round convergence with ANOTHER refiner (2026-12-10, opt-in --refiner of
# replay_round_convergence.py): the stored planning rounds of an active-sensing benchmark
# (stored target, start, seed, initialisation) are replayed, but refined with
#   tsvec_gn   the TSVEC step without the SVGD kernel (Gauss-Newton per candidate, beta 1)
#   tsvec_b10  TSVEC-SVGD at beta 10
# instead of the benchmark's TSVEC beta 1. The existing benchmark replays
# (results/round_convergence/<pipeline>/<method>.db) are the paired reference; the new files are
# results/round_convergence/<pipeline>/<method>__<refiner>.db.
# Only replay tasks (stored targets): mission re-runs would let the missions diverge.
#
#   array index -> (replay task of `python replay_round_convergence.py --list`, refiner)
#     0: 3  2d            selfsup   tsvec_gn      5: 13 2d_obst       lintsvec  tsvec_gn
#     1: 3  2d            selfsup   tsvec_b10     6: 32 stress_active selfsup   tsvec_gn
#     2: 9  2d_obst       selfsup   tsvec_gn      7: 29 stress_active unet630   tsvec_gn
#     3: 9  2d_obst       selfsup   tsvec_b10     8: 33 stress_active lintsvec  tsvec_gn
#     4: 6  2d_obst       unet630   tsvec_gn
#
#   sbatch --qos=scavenger run_job_round_convergence_refiner.bash   # all 9 tasks on idle GPUs
#   sbatch --array=0,2,6 run_job_round_convergence_refiner.bash     # selected tasks, normal QOS
# Analysis afterwards (locally): python analyze_refiner_variants.py
# Resumable per mission: on preemption / time limit the task stops after the current mission and
# is requeued, the restart skips what is stored.

TASKS=(3 3 9 9 6 13 32 29 33)
REFS=(tsvec_gn tsvec_b10 tsvec_gn tsvec_b10 tsvec_gn tsvec_gn tsvec_gn tsvec_gn tsvec_gn)
I=${SLURM_ARRAY_TASK_ID:?array index}
TASK=${TASKS[$I]}
REF=${REFS[$I]}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix
mkdir -p cluster_logs

echo "[job] $(date) job=${SLURM_ARRAY_JOB_ID}_${I} replay_task=${TASK} refiner=${REF} restart=${SLURM_RESTART_COUNT:-0} node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"

on_signal() {
    echo "[job] $(date) got $1, asking the replay to stop after the current mission"
    kill -USR1 "$PID" 2>/dev/null
    wait "$PID"
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${I}" 2>/dev/null   # time limit; no-op when preempted
    exit 0
}
trap 'on_signal USR1' USR1
trap 'on_signal TERM' TERM

srun --unbuffered python -u replay_round_convergence.py --task ${TASK} --refiner ${REF} --mode replay &
PID=$!
wait "$PID"
echo "[job] $(date) finished (exit $?)"
