#!/bin/bash
#SBATCH -J round_conv
#SBATCH -o cluster_logs/%x-%A_%a.out
#SBATCH -e cluster_logs/%x-%A_%a.err
#SBATCH -t 8:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --array=0-34
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120

# Per-round SVGD convergence of the five finished active-sensing benchmarks
# (replay_round_convergence.py): one array task per (benchmark, SVGD method), see
#   python replay_round_convergence.py --list
# Tasks 0-5 = 2D, 6-14 = 2D + obstacles, 15-21 = 3D plane, 22-28 = 3D plane + obstacles, 29-34 = stress.
# Each task replays every stored planning round of its method (stored target, start, seed) with the
# SVGD states recorded; tasks 0, 1, 5 (2D unet630 / dit630 / linadam, no stored targets) re-run the
# missions instead. Output: results/round_convergence/<benchmark>/<method>.db (one file per task).
# Resumable per mission: on preemption / time limit the task stops after the current mission and is
# requeued, the restart skips what is stored.
#
#   sbatch --qos=scavenger run_job_round_convergence.bash          # all 35 tasks on idle GPUs
#   sbatch --array=15,22 run_job_round_convergence.bash            # selected tasks, normal QOS (max. 3 GPUs)
#
# -C rtx: the V100 of the dgx-station ran these pipelines ~7x slower.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix
mkdir -p cluster_logs

echo "[job] $(date) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} restart=${SLURM_RESTART_COUNT:-0} node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"

on_signal() {
    echo "[job] $(date) got $1, asking the replay to stop after the current mission"
    kill -USR1 "$PID" 2>/dev/null
    wait "$PID"
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" 2>/dev/null   # time limit; no-op when preempted
    exit 0
}
trap 'on_signal USR1' USR1
trap 'on_signal TERM' TERM

srun --unbuffered python -u replay_round_convergence.py --task ${SLURM_ARRAY_TASK_ID} &
PID=$!
wait "$PID"
echo "[job] $(date) finished (exit $?)"
