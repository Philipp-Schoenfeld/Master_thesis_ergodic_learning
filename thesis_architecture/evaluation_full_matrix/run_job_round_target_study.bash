#!/bin/bash
#SBATCH -J round_target
#SBATCH -o cluster_logs/%x-%A_%a.out
#SBATCH -e cluster_logs/%x-%A_%a.err
#SBATCH -t 4:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --array=0-13
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120

# Counterfactual round study (round_target_study.py): every stored planning round of the lintsvec
# missions of three active-sensing benchmarks is planned again from 5 initialisations (rays, tsp,
# unet630, dit630, mix) with 3 solver settings (b1 = benchmark TSVEC, gn = no swarm coupling,
# gn_arc = gn with the opt-in constant-speed objective), 500 iterations, metrics at 8 checkpoints.
# The task DBs (results/round_target_study/tasks_*.db) are extracted locally and synced.
#
# Array tasks: 0-7 stress_active (2032 rounds, 8 shards), 8-10 groups_active (592 rounds, 3 shards),
# 11-13 val2d (616 rounds, 3 shards). Estimate ~18 s per round on an RTX GPU -> ~1.3 h per shard.
# Output: results/round_target_study/<source>__lintsvec/out_sXXofYY.db. Resumable per round; on
# preemption / time limit the task stops after the current round and is requeued.
#
#   sbatch --qos=scavenger run_job_round_target_study.bash        # all 14 tasks on idle GPUs
#   sbatch --array=0-2 run_job_round_target_study.bash            # normal QOS (max. 3 GPUs)
#   INITS=rays,unet630 REFINERS=b10 sbatch --qos=scavenger run_job_round_target_study.bash   # add a refiner
#     (reuses the stored initialisations of the same shard DB)

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix
mkdir -p cluster_logs

INITS=${INITS:-rays,tsp,unet630,dit630,mix}
REFINERS=${REFINERS:-b1,gn,gn_arc}
T=${SLURM_ARRAY_TASK_ID}
if [ "$T" -lt 8 ]; then SOURCE=stress_active; SHARD=$T; NSH=8
elif [ "$T" -lt 11 ]; then SOURCE=groups_active; SHARD=$((T - 8)); NSH=3
else SOURCE=val2d; SHARD=$((T - 11)); NSH=3
fi

echo "[job] $(date) job=${SLURM_ARRAY_JOB_ID}_${T} restart=${SLURM_RESTART_COUNT:-0} node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) source=${SOURCE} shard=${SHARD}/${NSH} inits=${INITS} refiners=${REFINERS}"

on_signal() {
    echo "[job] $(date) got $1, asking the study to stop after the current round"
    kill -USR1 "$PID" 2>/dev/null
    wait "$PID"
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${T}" 2>/dev/null   # time limit; no-op when preempted
    exit 0
}
trap 'on_signal USR1' USR1
trap 'on_signal TERM' TERM

srun --unbuffered python -u round_target_study.py run --source ${SOURCE} --shard ${SHARD} --n_shards ${NSH} \
    --inits ${INITS} --refiners ${REFINERS} &
PID=$!
wait "$PID"
echo "[job] $(date) finished (exit $?)"
