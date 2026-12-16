#!/usr/bin/env bash
# Local (single-GPU workstation, RTX 2070 SUPER) run of Phase 0, 1 (arclen + legacy) and 2.
# Note: uses local budgets (iters_sun=300 vs 600, ref = adam@1000 (beta=100) as on the cluster,
# Phase 2 25 shapes x 1 var at seg_budget=4.0, cfm_steps=16) and writes to distinct *_local_gpu
# directories so local runs never overwrite cluster-template outputs.
# Usage (from Git Bash):
#   bash run_local_phase012.sh [python_exe]
# Logs: results/logs_local/<phase>.log ; a phase failure stops the chain.

set -euo pipefail
cd "$(dirname "$0")"

PY="${1:-../../../.venv/Scripts/python}"
UNET_MODEL="${UNET_MODEL:-old500}"
DEVICE="${DEVICE:-cuda}"
LOG_DIR="results/logs_local"
mkdir -p "$LOG_DIR"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

echo "[$(stamp)] Phase 0.2: few-step ODE sweep (25 shapes x 16 cands, primary=${UNET_MODEL} + unet630 ablation)"
"$PY" -u run_phase0_fewstep.py \
    --n_shapes 25 --n_cand 16 \
    --steps 2 4 8 12 16 25 50 100 \
    --models dit630 "${UNET_MODEL}" unet630 selfsup \
    --device "$DEVICE" \
    --out_dir results/phase0_fewstep_local_gpu > "$LOG_DIR/phase0.log" 2>&1
echo "[$(stamp)] Phase 0 done"

echo "[$(stamp)] Phase 1 (A2a): static 3-solver, closed obstacles, stratified OOD (arclen weights)"
"$PY" -u run_phase1_init_sensitivity.py \
    --sections static obstacles ood \
    --n_shapes 25 --n_cand 20 --cfm_steps 16 \
    --unet_model "${UNET_MODEL}" \
    --solvers tsvec adam sun \
    --iters_tsvec 150 --iters_adam 300 --iters_sun 300 --ref_iters 1000 --iters_obs 200 \
    --ood_cases 25 --ood_ref_iters 1000 \
    --arclen_weights \
    --device "$DEVICE" \
    --out_dir results/phase1_init_sensitivity_local_gpu_arclen > "$LOG_DIR/phase1_arclen.log" 2>&1
echo "[$(stamp)] Phase 1 (A2a) done"

echo "[$(stamp)] Phase 1 (A2b): legacy arclen_weights=False static control (tsvec + adam)"
"$PY" -u run_phase1_init_sensitivity.py \
    --sections static \
    --n_shapes 25 --n_cand 20 --cfm_steps 16 \
    --unet_model "${UNET_MODEL}" \
    --solvers tsvec adam \
    --iters_tsvec 150 --iters_adam 300 --ref_iters 1000 \
    --device "$DEVICE" \
    --out_dir results/phase1_init_sensitivity_local_gpu_legacy > "$LOG_DIR/phase1_legacy.log" 2>&1
echo "[$(stamp)] Phase 1 (A2b) done"

echo "[$(stamp)] Phase 2 (A3): full 25-shape multi-solver active sensing (seg_budget=4.0, canonical walk_len=6.1)"
"$PY" -u run_phase2_pilot.py \
    --n_shapes 25 --n_variants 1 --n_rounds 5 --n_init 10 \
    --cfm_steps 16 --seg_budget 4.0 \
    --unet_model "${UNET_MODEL}" \
    --solvers tsvec adam sun \
    --iters_tsvec 40 --iters_adam 100 --iters_sun 60 \
    --kernels rbf ak \
    --resume \
    --device "$DEVICE" \
    --out_dir results/phase2_pilot_local_gpu > "$LOG_DIR/phase2.log" 2>&1
echo "[$(stamp)] Phase 2 done. All phases finished."
