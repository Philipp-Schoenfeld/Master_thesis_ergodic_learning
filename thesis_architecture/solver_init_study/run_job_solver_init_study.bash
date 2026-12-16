#!/bin/bash
#SBATCH -J solver_init
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 12:00:00
#SBATCH --gres=gpu:1
#SBATCH -C rtx3090
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH --signal=SIGTERM@120

# Solver initialisation study (W1..W8, see solver_init_study/README.md), one worker per solver
# group, all writing into results/${TAG}/ with their own rows_/trace_/done_ files (no conflicts).
# Resumable: finished tasks are skipped, so after the time limit (SIGTERM -> the runner stops after
# the current task) the same command simply continues.
# Same GPU type for all workers (-C rtx3090): W3 compares wall times across solvers.
#
#   WORKER=tsvec SOLVERS=tsvec                                          sbatch run_job_solver_init_study.bash
#   WORKER=sun   SOLVERS=sun_stein,sun_sinkhorn                         sbatch run_job_solver_init_study.bash
#   WORKER=rest  SOLVERS=svgd,fourier_gd,fourier_gn,kernel_erg,mmd,ce,smc,hedac  sbatch run_job_solver_init_study.bash
# Workers beyond the 3-GPU student limit: add --qos=scavenger --requeue --open-mode=append to the
# sbatch call (preemption: SIGTERM -> the runner stops after the current task -> Slurm requeues the
# job, which resumes from the done files; an interrupted task is recomputed).
# Measured W1 task times (10 seeds x 1000 its, RTX 3090): tsvec 24 s, svgd 22 s, sun_sinkhorn 40 s,
# sun_stein 15 s (JAX on the cluster is CPU-only), the five other optimisers 1.4-6 s.
# Analysis runs locally (no pandas in the cluster env): rsync results/${TAG} back, then
#   python -m solver_init_study.analyze_study --tag ${TAG}
# optional: TAG (default main), EXPS (default all), MAX_MIN (default 690)

SOLVERS=${SOLVERS:?set SOLVERS=...}
WORKER=${WORKER:?set WORKER=...}
TAG=${TAG:-main}
EXPS=${EXPS:-W1,W2,W3,W4,W5,W6,W7,W8}
MAX_MIN=${MAX_MIN:-690}

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis
cd ~/Master_thesis/thesis_architecture

echo "[job] $(date) node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) solvers=${SOLVERS} worker=${WORKER} tag=${TAG} exps=${EXPS}"
srun --unbuffered python -u -m solver_init_study.run_study \
    --tag ${TAG} --exp ${EXPS} --solvers ${SOLVERS} --worker ${WORKER} \
    --max_minutes ${MAX_MIN} || exit 1
echo "[job] $(date) finished"
