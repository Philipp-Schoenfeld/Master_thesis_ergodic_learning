# Phase 0–2 Multi-Solver & Init-Sensitivity Suite (`phase01_multisolver`)

Implements the frozen 3-model, 3-solver harness from `.collab/plan_2026-12-15_gesamtplan.md`:

- **3-Model Lineup:**
  - DiT Flow Matching: `dit630` (2D) / `lm630dit` (3D)
  - U-Net Flow Matching: selectable via `--unet_model` (`old500` [recorded in `best_models.json`], `unet630` [1:1 `λ=630` counterpart to `dit630`], or `lm1300`) / `lm630unet` (3D)
  - Self-Supervised Single-Pass: `selfsup` (2D) / `selfsup_3d` (3D)
- **Core 3-Solver Matrix:** `tsvec` (`TsvecSvgd`, canonical `beta=1.0`), `adam` (`AdamSvgd`, canonical `beta=100.0`), `sun` (`BatchedSunTorch`, PointMassLQR native objective).
- **Arc-Length-Consistent Ergodic Energy:** Opt-in `arclen_weights=True` in `exploration/common/tsvec_svgd.py`, `adam_svgd.py`, and `svgd_batched.BatchedTsvecSvgdTorch` (analytic quotient-rule Jacobian verified against float64 finite differences in `test_phase01_multisolver.py`), plus `select_arclen=True` in `sample_annealed_mission.py`. Note: `BatchedSunTorch` optimizes its native LQR flow-matching objective and does not accept `arclen_weights`.
- **Canonical Baselines:** Billiard-reflected rays via `init_baselines.linear_ray_path` (`walk_len=6.1`) / `workspace_obstacles.ray_init_fn` and `workspace_obstacles.lawnmower_round_fn`.

## Files

| File | Purpose |
|---|---|
| `model_registry.py` | 2D/3D checkpoint registry (`old500`, `unet630`, `lm1300`, `dit630`, `selfsup`), planner loader, canonical billiard-ray and random-walk baselines. |
| `solver_adapters.py` | Synchronized batch runner for `tsvec`, `adam`, `sun`; `E_param`, `E_arclen`, Hellinger, out-of-domain fraction, strict physical-radius obstacle violation, and exact wall-segment crossing check. |
| `run_phase0_fewstep.py` | Phase 0.2 few-step ODE sweep + Pareto plot. |
| `run_phase1_init_sensitivity.py` | Phase 1.1 (within-shape Spearman), 1.2 (3-solver init-sensitivity), 1.3 (closed 2D obstacle barriers with strict physical + topological feasibility), 1.4 (stratified OOD check with per-target reference). |
| `run_phase2_pilot.py` | Phase 2 multi-solver active-sensing pilot (`seg_budget` cap + path-length parity check, joint metrics `belief_rmse`, `E_truth`, `swept06`, `t_mission`). |
| `run_job_phase01_debug.bash` | IAS Cluster `--qos=debug` (`-t 04:00:00`) GPU job template (submit via `sbatch` only after user confirmation). |
| `run_job_phase2_pilot.bash` | IAS Cluster Phase 2 GPU pilot job template (submit via `sbatch` only after user confirmation). |
| `test_phase01_multisolver.py` | Unit tests (checkpoints, `E_arclen` invariance, torch reference parity, analytic Jacobian finite-diff check, billiard ray length, strict obstacle seam/wall-crossing detection). |
