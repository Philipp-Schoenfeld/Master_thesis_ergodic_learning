#!/bin/bash
#SBATCH -J spectral_ckpt_probe
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:30:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2
#SBATCH --signal=SIGTERM@60

# Kurzer Vergleichs-Probe ueber alle Kandidaten fuer den fehlenden
# `cond_spectral_crossattn_ep900.pt` (existiert nirgends -- lokal/Cluster/
# Git). Testet 3 PILOT_SHAPES x 1 Strategie x no_replan x 5 Kandidaten,
# svgd_iters=0 (reine Netz-Rohqualitaet, kein SVGD-Verfeinerungs-Rauschen),
# je Checkpoint in einen eigenen --out_tag. Nur zur Auswahl -- nicht Teil
# der eigentlichen Best-of-30-Pipeline.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix

CKPT_DIR=~/Master_thesis/thesis_architecture/checkpoints
CKPT_DIR_S144=~/Master_thesis/thesis_architecture/checkpoin_resolution_S_144

declare -A CANDIDATES=(
  [nxi60_D256_ep0500]="$CKPT_DIR/cond_spectral_crossattn_S256_nxi60_D256_flip0.0_ep0500.pt"
  [nxi25_D256_final]="$CKPT_DIR/cond_spectral_crossattn_ergodic_S256_nxi25_D256_flip0.0_final.pt"
  [nxi25_D384_final]="$CKPT_DIR/cond_spectral_crossattn_ergodic_S256_nxi25_D384_flip0.0_final.pt"
  [nxi25_D384_C100_ep0100]="$CKPT_DIR/cond_spectral_crossattn_ergodic_S256_nxi25_D384_C100_flip0.0_ep0100.pt"
  [S144_ep1000]="$CKPT_DIR_S144/cond_spectral_crossattn_ep2000.pt"
)

for name in "${!CANDIDATES[@]}"; do
  ckpt="${CANDIDATES[$name]}"
  echo "=== probing $name ($ckpt) ==="
  srun --unbuffered python run_best_of_n_matrix.py \
      --pilot \
      --representations spectral \
      --strategies niveau_svgd0 \
      --replan_schemes no_replan \
      --n_candidates 5 \
      --selection pre_svgd \
      --spectral_ckpt "$ckpt" \
      --skip_heuristic_linear \
      --out_tag "ckpt_probe_${name}" \
      --no_viz
done

echo "=== done, summary tables under results/ckpt_probe_*/tables/summary_by_method.csv ==="
