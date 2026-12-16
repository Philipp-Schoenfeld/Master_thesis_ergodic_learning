#!/bin/bash
#SBATCH -J candidate_db_smoke
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:15:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2

# Smoke test for --save_candidates_db: tiny scope (1 shape, 2 strategies
# forming 1 paired family, both reps, both replan schemes, n_candidates=3)
# to verify candidates.db gets created with the expected row counts before
# considering this feature ready for the next real production job.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

SPECTRAL_CKPT=~/Master_thesis/thesis_architecture/checkpoints/cond_spectral_crossattn_ergodic_S256_nxi25_D384_flip0.0_final.pt

srun --unbuffered python run_best_of_n_matrix.py \
    --shapes A \
    --representations particles,spectral \
    --strategies niveau_svgd0,niveau_svgd25 \
    --replan_schemes no_replan,replan_1_6 \
    --n_candidates 3 \
    --selection pre_svgd \
    --paired_svgd \
    --save_candidates_db \
    --spectral_ckpt "$SPECTRAL_CKPT" \
    --skip_heuristic_linear \
    --out_tag candidate_db_smoke \
    --no_viz

echo "=== candidates.db row counts ==="
python3 -c "
import sqlite3
conn = sqlite3.connect('results/candidate_db_smoke/candidates.db')
cur = conn.execute('SELECT representation, strategy, replan_scheme, replan_round, COUNT(*), SUM(is_selected) FROM candidates GROUP BY representation, strategy, replan_scheme, replan_round ORDER BY 1,2,3,4')
for row in cur.fetchall():
    print(row)
cur2 = conn.execute('SELECT COUNT(*) FROM candidates')
print('total rows:', cur2.fetchone()[0])
"
