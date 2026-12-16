#!/bin/bash
#SBATCH -J final_smoke
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:30:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2
#SBATCH --signal=SIGTERM@60

# Letzter Smoke-Test vor dem Start der mehrtaegigen Ketten: deckt beide
# Repraesentationen, beide Replan-Schemata, echte SVGD-Iterationen (>0,
# nicht svgd0 wie im Checkpoint-Probe) und beide --selection-Modi ab --
# genau die Codepfade, die der svgd_refine.py-Sync-Bugfix betraf, aber vom
# Checkpoint-Probe (nur no_replan/svgd0) nicht abgedeckt waren.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

SPECTRAL_CKPT=~/Master_thesis/thesis_architecture/checkpoints/cond_spectral_crossattn_ergodic_S256_nxi25_D384_flip0.0_final.pt

echo "=== pre_svgd, both reps, both replan schemes ==="
srun --unbuffered python run_best_of_n_matrix.py \
    --pilot \
    --representations particles,spectral \
    --strategies niveau_svgd25 \
    --replan_schemes no_replan,replan_1_6 \
    --n_candidates 3 \
    --selection pre_svgd \
    --spectral_ckpt "$SPECTRAL_CKPT" \
    --skip_heuristic_linear \
    --out_tag final_smoke_presvgd \
    --no_viz

echo "=== post_svgd, both reps, both replan schemes ==="
srun --unbuffered python run_best_of_n_matrix.py \
    --pilot \
    --representations particles,spectral \
    --strategies niveau_svgd25 \
    --replan_schemes no_replan,replan_1_6 \
    --n_candidates 3 \
    --selection post_svgd \
    --spectral_ckpt "$SPECTRAL_CKPT" \
    --skip_heuristic_linear \
    --out_tag final_smoke_postsvgd \
    --no_viz

echo "=== smoke test done ==="
