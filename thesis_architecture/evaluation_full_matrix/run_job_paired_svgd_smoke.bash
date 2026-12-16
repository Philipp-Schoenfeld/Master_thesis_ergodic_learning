#!/bin/bash
#SBATCH -J paired_smoke
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:20:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2
#SBATCH --signal=SIGTERM@60

# Smoke-Test fuer --paired_svgd (neu, 2026-09-18): deckt 2 der 4 Paare
# (niveau, ucb -- die beiden Familien mit UNTERSCHIEDLICHER bzw. GLEICHER
# Parametrisierung zwischen svgd0/svgd25, siehe PAIRED_SVGD_FAMILIES-Kommentar),
# eine unpaarige Strategie (eid_optuna_ideal_v2, muss unveraendert
# durchlaufen), beide Repraesentationen, und random_walk's neue
# svgd0/svgd500-Variante ab. Kein --no_viz, damit auch save_trajectory_files/
# row_done (disk-basiert) mitgetestet werden, nicht nur die In-Memory-Logik.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

SPECTRAL_CKPT=~/Master_thesis/thesis_architecture/checkpoints/cond_spectral_crossattn_ergodic_S256_nxi25_D384_flip0.0_final.pt

srun --unbuffered python run_best_of_n_matrix.py \
    --shapes A \
    --representations particles,spectral \
    --strategies niveau_svgd0,niveau_svgd25,ucb_tuned_svgd0,ucb_tuned_svgd25,eid_optuna_ideal_v2 \
    --replan_schemes no_replan,replan_1_6 \
    --n_candidates 3 \
    --selection pre_svgd \
    --paired_svgd \
    --spectral_ckpt "$SPECTRAL_CKPT" \
    --skip_heuristic_linear \
    --out_tag paired_svgd_smoke

echo "=== smoke test done ==="
