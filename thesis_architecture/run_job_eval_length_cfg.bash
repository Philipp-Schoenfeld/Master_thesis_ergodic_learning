#!/bin/bash
#SBATCH -J eval_len_cfg
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 00:40:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2
#SBATCH --signal=SIGTERM@120

# Diagnose: existiert ueberhaupt ein (noch zu schwaches) Laengensignal, das
# klassifikatorfreie Fuehrung sichtbar machen koennte? Testet die bestehenden
# Checkpoints (ep0120/ep0110, unveraendert) mit target_length_cfg=0/2/5 bei
# einem klar vom Trainingsmedian (11) entfernten Ziel (30).
#
# Ressourcen: 6 Aufrufe von evaluate_models.py, ein Checkpoint pro Aufruf,
# keine Visualisierung -> spuerbar leichter als run_job_eval_length.bash
# (gemessen: 18:36 min fuer 8 Aufrufe, davon 2 mit Visualisierung). 8G/-c2
# beibehalten (gleicher Jobtyp), Zeitlimit auf 40 min statt 90 min gesenkt.
#
#   sbatch run_job_eval_length_cfg.bash

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture

CKPT_NOLOSS="checkpoints/cond_particles_crossattn_flow_matching_particle_ergodic_date_08_31_17h02min_nxi64_D384_N256_C2_flip0.0_START_FLAT7540_LEN-pd0.1_LINEARFREQ_WARMFIX_ERGLOSS-SINKHORN-w1300-blur0.05-tp2_ep0120.pt"
CKPT_LOSS="checkpoints/cond_particles_crossattn_flow_matching_particle_ergodic_date_08_31_13h42min_nxi64_D384_N256_C2_flip0.0_START_FLAT7540_LEN-pd0.1_LINEARFREQ_FROMSTART_WARMLOSS_LENLOSS-w1_ERGLOSS-SINKHORN-w1300-blur0.05-tp2_ep0110.pt"

OUT="results_length_cfg_diag_20260901"
mkdir -p "$OUT"

run_one () {
  local ckpt="$1" label="$2" cfg="$3"
  local out="$OUT/${label}_cfg${cfg}"
  echo "=== $label / target=30 / target_length_cfg=$cfg -> $out ==="
  srun --unbuffered python -u evaluate_models.py --checkpoints "$ckpt" --labels "$label" \
      --target_length 30 --target_length_cfg "$cfg" \
      --n_samples 8 --steps 100 --out "$out"
  echo
}

for cfg in 0 2 5; do run_one "$CKPT_NOLOSS" "OhneLoss" "$cfg"; done
for cfg in 0 2 5; do run_one "$CKPT_LOSS"   "MitLoss"  "$cfg"; done

echo "FERTIG: alle sechs Diagnose-Laeufe abgeschlossen."
