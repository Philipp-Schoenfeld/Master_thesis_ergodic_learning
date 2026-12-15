#!/bin/bash
#SBATCH -J eval_length
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
#SBATCH -t 01:30:00
#SBATCH -p stud
#SBATCH --gres=gpu:1
##SBATCH -C 'rtx3080|rtx3090|a5000'
#SBATCH --mem=8G
#SBATCH -c 2
#SBATCH --signal=SIGTERM@120

# Einmalige Auswertung der beiden Laengenkonditionierungs-Varianten (mit/ohne
# Laengen-Loss-Term), auf dem letzten verfuegbaren Zwischenstand (ep0120 bzw.
# ep0110, beide Laeufe noch nicht bei 200 Epochen). Auf der GPU statt lokal auf
# der CPU, wo ein einzelner Lauf schon nach 5 Minuten keine erste Form
# fertiggehabt hatte.
#
# Ressourcen: kein eigener sacct-Messwert fuer diesen Jobtyp vorhanden, daher
# an der naechstverwandten gemessenen Konfiguration ausgerichtet statt
# geschaetzt: run_job_obstacle_viz.bash (8G, -c 2, 45 min) laedt ebenfalls nur
# Inferenz + Visualisierung fuer zwei Checkpoints. Diese Kette ruft
# evaluate_models.py aber 8x statt 2x auf (4 Laengen-Bedingungen je Checkpoint,
# davon 2x mit Visualisierung) — dafuer 1:30h statt 45min Zeitlimit als Marge,
# RAM/CPU unveraendert, da pro Aufruf wie dort immer nur EIN Checkpoint geladen
# wird (nicht wie bei eval_ergloss, das 5 Checkpoints gleichzeitig haelt und
# deshalb 16G braucht). Nach diesem Lauf per `sacct -j <ID> -o
# JobID,Elapsed,TotalCPU,MaxRSS,ReqMem` pruefen und fuer folgende eval_length-
# Jobs nachziehen.
#
#   sbatch run_job_eval_length.bash

source ~/miniconda3/etc/profile.d/conda.sh
conda activate thesis

cd ~/Master_thesis/thesis_architecture

CKPT_NOLOSS="checkpoints/cond_particles_crossattn_flow_matching_particle_ergodic_date_08_31_17h02min_nxi64_D384_N256_C2_flip0.0_START_FLAT7540_LEN-pd0.1_LINEARFREQ_WARMFIX_ERGLOSS-SINKHORN-w1300-blur0.05-tp2_ep0120.pt"
CKPT_LOSS="checkpoints/cond_particles_crossattn_flow_matching_particle_ergodic_date_08_31_13h42min_nxi64_D384_N256_C2_flip0.0_START_FLAT7540_LEN-pd0.1_LINEARFREQ_FROMSTART_WARMLOSS_LENLOSS-w1_ERGLOSS-SINKHORN-w1300-blur0.05-tp2_ep0110.pt"

OUT="results_length_eval_20260901"
mkdir -p "$OUT"

run_one () {
  local ckpt="$1" label="$2" tag="$3" tlen="$4" viz="$5"
  local out="$OUT/${label}_${tag}"
  echo "=== $label / $tag (target_length=${tlen:-none}) -> $out ==="
  extra=""
  if [ -n "$tlen" ]; then extra="--target_length $tlen"; fi
  if [ "$viz" = "1" ]; then extra="$extra --visualize --viz_n_gen 5 --viz_dir $out/viz --viz_obstacle_mode off"; fi
  srun --unbuffered python -u evaluate_models.py --checkpoints "$ckpt" --labels "$label" \
      --n_samples 8 --steps 100 --out "$out" $extra
  echo
}

run_one "$CKPT_NOLOSS" "OhneLoss" "baseline" "" 1
run_one "$CKPT_NOLOSS" "OhneLoss" "L04" "4" 0
run_one "$CKPT_NOLOSS" "OhneLoss" "L11" "11" 0
run_one "$CKPT_NOLOSS" "OhneLoss" "L30" "30" 0

run_one "$CKPT_LOSS" "MitLoss" "baseline" "" 1
run_one "$CKPT_LOSS" "MitLoss" "L04" "4" 0
run_one "$CKPT_LOSS" "MitLoss" "L11" "11" 0
run_one "$CKPT_LOSS" "MitLoss" "L30" "30" 0

echo "FERTIG: alle acht Laeufe abgeschlossen."
