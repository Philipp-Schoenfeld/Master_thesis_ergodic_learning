# Master Plan (Status + Remaining Gaps): Proving Initialization Sensitivity, Narrowing to 3 Models, and Multi-Solver Active Sensing

**Date:** 2026-12-15 (Revised after Claude Code Round 1 Peer Review)  
**Repository:** `Master_thesis_ergodic_learning`  
**Peer-Review Trail:** Round 1 `review-plan`, `review-diff`, and `review-result` completed on 2026-12-15 (logs in `.collab/log/20261215-172550-292_plan_claude.md`, `20261215-172837-609_diff_claude.md`, `20261215-173203-013_result_claude.md`).

---

## 1. Current Repository State (What Is Already Implemented vs. Pending)

### Already Implemented & Unit-Tested
- **Arc-length-consistent ergodic optimization (opt-in, legacy defaults preserved):**
  - `arclen_weights=False` added to `exploration/common/tsvec_svgd.py` (`TsvecSvgd`, analytic quotient-rule Jacobian verified to `< 1e-5` vs `float64` finite differences, plus `_residual_fn` parity), `exploration/common/adam_svgd.py` (`AdamSvgd`), and `evaluation_full_matrix/svgd_batched.py` (`BatchedTsvecSvgdTorch`).
  - `select_arclen=False` added to `evaluation_full_matrix/sample_annealed_mission.py` (consistently applied to `E_init`, `conv_E`, and candidate selection `E`).
  - Note: `BatchedSunTorch` (`PointMassLQR` FM-Stein) optimizes its native LQR flow-matching objective and does **not** accept `arclen_weights`; all cross-solver reports state this explicitly and report both `E_arclen` and `E_param`.
- **Phase 0–2 harness under `thesis_architecture/evaluation_full_matrix/phase01_multisolver/`:**
  - `model_registry.py`: 2D/3D checkpoint registry (`dit630`, `old500`, `unet630`, `lm1300`, `selfsup`; 3D `lm630dit`, `lm630unet`, `selfsup_3d`), planner loader (`exploration/apply_cfm_belief.py::CfmPlanner`, `selfsup_planner.py::SelfsupPlanner`), canonical billiard-reflected rays (`init_baselines.linear_ray_path`, `walk_len=6.1`, and `workspace_obstacles.ray_init_fn` with obstacles).
  - `solver_adapters.py`: Unified synchronized runner wrapping `TsvecSvgd` (canonical `beta=1.0`), `AdamSvgd` (canonical `beta=100.0`), and `BatchedSunTorch`; `E_param`, `E_arclen`, Hellinger, out-of-domain fraction, strict physical-radius obstacle violation, and exact topological wall-segment crossing check.
  - `run_phase0_fewstep.py`, `run_phase1_init_sensitivity.py`, `run_phase2_pilot.py`, `test_phase01_multisolver.py`, and cluster SLURM templates (`run_job_phase01_debug.bash` [`--qos=debug`, `-t 04:00:00`], `run_job_phase2_pilot.bash`).
- **Pre-fix CPU smoke runs (6 shapes, superseded):** An initial local CPU sweep surfaced two genuine design constraints that now govern this plan:
  1. Euler CFM (`dit630`, `unet630`) does **not** meet `< 5%` Hellinger degradation at `4–8` steps (`dit630@8` is `0.321` vs `0.2535` at 50 steps, `+27%`); quality saturates around **`16–25` steps** (`0.267` at 16, `0.256` at 25). On CPU, 12-step inference takes `2.5–5.4 s` vs `0.6 s` for `tsvec`, so **GPU timing (`--qos=debug`) is the decisive Gate G0 measurement**.
  2. Raw `selfsup` has `start_err = 0.458` (`start_cond=False`, higher than the `0.17–0.38` measured after 100 SVGD iters in `selfsup_planner.py`), so raw `selfsup` curves are **not** directly comparable to start-pinned CFM curves unless explicitly marked or start-anchored.
  - **All pre-fix Phase 1/2 CPU tables are marked superseded** because Round 1 peer review identified a short-ray strawman (`0.75` vs `6.1`), `tsvec` `beta=100` mismatch, obstacle seam-threshold leak, pooled Spearman, and `n=4` OOD sample size — all now fixed in code and awaiting clean full-scale GPU execution.

---

## 2. Explicit Open User Decision: 3-Model Lineup

All remaining experiments use **exactly 3 learned models** (1 DiT, 1 U-Net, 1 Self-Supervised) plus canonical baselines (`linear` billiard rays, `random_walk`, and in active sensing `lawn`/`tsp_fill`):

| Paradigm | 2D Candidate(s) | 3D Model | Evidence & Trade-offs |
|---|---|---|---|
| **DiT (Flow)** | **`dit630`** (locked) | **`lm630dit`** *(note `dbcmpref` for refined-DB curves)* | Clear #1 in single-shot (`cfm_models_20261028`, H `0.298`, 100% win rate vs `unet630`), 2–3× faster than U-Net, #1 RBF in 3D-flat (`rank 4.59`). |
| **U-Net (Flow)** | **USER CHOICE:** **`old500`** *(current recorded default in `best_models.json`)* vs. **`unet630`** vs. **`lm1300`** | **`lm630unet`** | **`old500`** (`transfer/netz2d_startpunkt.pt`): recorded user pick in `best_models.json` (`chosen.unet`), won free-space unbudgeted `as_models_20261028` (`E_final 8.20` vs `unet630 9.19`, `lm1300 9.54`), **but** trained on older Sun-teacher DB and drops sharply on obstacles (`dice6`: RBF `rank 6.42`, AK `6.07`). **`unet630`**: exact 1:1 `λ=630` LM-DB backbone ablation against `dit630`, stronger on obstacles (`5.51 / 5.41`) and free-space AK (`4.22` vs `4.38`). **`lm1300`**: 600 ep on LM DB, #1 overall on AK obstacles (`5.04`, ahead of `lintsvec 5.16`). Runner accepts `--unet_model old500|unet630|lm1300`. |
| **Self-Supervised** | **`selfsup`** (locked) | **`selfsup_3d`** (`selfsup_3d_selfsup3d_date_08_18_15h57min_final.pt`, pull from cluster via `rsync`) | Fastest single-pass generator (`~9.3 ms/round` GPU, `~227 ms` CPU), #1 `adam_svgd` initializer in `init_comparison_20261019`, #1 `seg_budget=5` RBF (`8.06`). **Caveat:** `start_cond=False` (`start_err = 0.458` raw, `0.17–0.38` after 100 SVGD iters) and low diversity (`~0.08`). |

---

## 3. Pillar 1: Proving Initialization Sensitivity (Historical `E_param` Evidence vs. Remaining `E_arclen` Gaps)

### Existing Historical Evidence (Note: Measured under Legacy `E_param`)
- **`AdamSvgd`** (`init_comparison_20261019`, 25 shapes × 10 cands): `selfsup 0.147` (p90 `0.198`), `cfm 0.166` (p90 `0.221`, `n90=103.7`) vs `linear 0.240` (`n90=199.2`) and `random_walk 0.353` (max `0.665`, 3.7× higher within-shape std).
- **`Sun FM-Stein`** (`2026-10-08_smoothness_comparison.md`, 25 shapes, 600 iters): `cfm + Sun = 1.35` vs `cfm_only = 3.13` vs `linear + Sun = 6.54–6.71`.
- **`TsvecSvgd`** (`init_comparison_20261019` + `trace_prior_savings.csv`): `cfm` cuts p90 nearly in half (`0.342` vs `linear 0.646`, `rw 0.899`) and reaches `lintsvec@250` round energy in `0–14` iters — while unconstrained flat 2D active sensing (`sweep_by_iters.csv`) shows 2nd-order solvers escape rays within 10–25 iters.
- **Important Methodological Caveat:** Because `E_param` and `E_arclen` diverge strongly on non-uniformly parameterized curves, these historical `E_param` results must be **re-confirmed under `E_arclen`** in Phase 1 below and kept strictly distinct from `E_arclen` numbers in the thesis text.

### Remaining Gaps to Execute (Fixed Harness, GPU)
1. **Gap 0 (Gate G0 — GPU Timing & Step Selection):** Run `run_phase0_fewstep.py` on Cluster GPU (`--qos=debug`, 25 shapes × 16 cands, `steps ∈ {2, 4, 8, 12, 16, 25, 50, 100}`) with explicit user `sbatch` confirmation.
   - **Updated Gate G0 Criterion:** Determine exact GPU wall-clock `ms/round` and Hellinger/E_arclen spread across 25 shapes. Verify whether `dit630` at `16–25` steps satisfies $C_{\text{init}} + C_{\text{ref}}(N_{\text{warm}}) < C_{\text{ref}}(N_{\text{scratch}})$ on GPU. **Pre-defined fallback if Euler CFM@16–25 still fails the wall-clock inequality on GPU:** test 2nd-order Heun/RK2 ODE integration at `8–12` steps, or designate `selfsup` as the ultra-low-latency regime model.
2. **Gap 1 (Phase 1.1 & 1.2 — Within-Shape Metric Integrity & 25-Shape 3-Solver `E_arclen` Proof):**
   - Run `run_phase1_init_sensitivity.py --sections static` on Cluster GPU (25 shapes × 20 cands, canonical `walk_len=6.1` billiard rays, canonical `beta`: `tsvec=1.0`, `adam=100.0`, `Sun` at 300–600 iters, `arclen_weights=True` for `tsvec`/`adam` and native LQR for `sun`).
   - Report **within-shape** Spearman ρ with bootstrap 95% CIs, both `E_arclen` and `E_param`, equal-wall-clock controls (GPU), out-of-domain fraction, and failure defined against a **converged multi-start reference per shape** (not merely relative to the best method in the table).
3. **Gap 2 (Phase 1.3 — Strictly Closed Obstacles & 3D Curved SE(3) Regimes):**
   - **2D Closed Barriers (`narrow_gate`, `u_trap`, `diagonal_barrier`):** Tight circle spacing (`0.05`, physical radius `0.065`, seam depth `0.040 >> 1e-3`) + exact topological wall-segment intersection check (`wall_crossing_batch`). Paired inits across `tsvec` and `adam`; obstacle-reflecting `wo.ray_init_fn` for `linear`. **Sun is explicitly excluded from 1.3** unless obstacle forwarding is wired through `BatchedSunTorch`.
   - **Updated Gate G1 Pass Criterion (Feasibility Primary):** Feasibility (`max_pen_phys <= 1e-3` AND `wall_crossings == 0`) is the **primary** metric; compare `E_arclen` lexicographically among feasible trajectories only.
   - **3D Curved Surfaces + SE(3) Orientation Constraints:** Evaluate `lm630dit` / `lm630unet` / `selfsup_3d` vs 3D naive starts on heldout curved surfaces (`3D_ergodic_learning/ergodic_dataset_3d_lm.db`, `surface3d.py`, `orientation_energy.py`) once 2D Gate G1 passes.
4. **Gap 3 (Phase 1.4 — Stratified `n >= 25` OOD Diagnostic with Target-Difficulty Reference):**
   - Run `run_phase1_init_sensitivity.py --sections ood --ood_cases 25 --ood_ref_iters 80` across stratified distinct shapes/kernels/variants, comparing each model against a converged `tsvec(arclen)` reference on the exact same `(phi, start)` with bootstrap 95% CIs. Only trigger Phase 2b `debt_density` fine-tuning if the reference-adjusted gap increases significantly (`> 15%` with CI excluding 0).

---

## 4. Phases 2 & 3 (Gated Active Sensing & Final Cluster Runs)

- **Phase 2 — Active-Sensing Pilot (`5 shapes × 2 variants × {RBF, AK}`, Gate G2 → Supervisor Checkpoint 2):**
  - Uses `run_phase2_pilot.py` with canonical billiard `linear_ray_path` (`walk_len >= 6.1`), canonical `wo.lawnmower_round_fn`, `seg_budget=5.0` cap, and **explicit path-length parity enforcement/assertion** (if any method still drives `< 85%` of budget, compare via equal-distance curves over driven length rather than raw final values).
  - Joint primary metrics: `belief_rmse`, `E_truth`, `swept06`, `t_mission` (paired win-rates + bootstrap 95% CIs).
  - **Conditional Phase 2b (only if triggered):** (A) short `debt_density` fine-tune if Gap 3 confirms significant reference-adjusted OOD drop; (B) start-conditioned `selfsup_v2` if `selfsup` dominates equal-time Pareto on GPU but loses on `start_gap`.
  - **Honest Stop Rule:** If unconstrained flat 2D `tsvec` remains at parity under fair equal-distance and equal-time controls, report it honestly as a boundary condition and focus Phase 3 on winning solvers (`adam`, `sun`) and constrained domains (2D closed barriers, 3D curved SE(3)).
- **Phase 3 — Final Cluster Benchmark (`25 shapes × 7 variants`, Gate G3):**
  - Run ONLY G2-winning `(model, solver, domain)` combinations on IAS Cluster (`main` partition, no `-p stud`, explicit `-t`, `--qos=scavenger` or normal respecting 3-GPU limit, `srun --unbuffered`, explicit user confirmation before every `sbatch`), generating the 5 final thesis figures in `AGENTS.md` visual style.

---

## 5. Immediate Next Actions (Awaiting User Input)

1. **User Decision 1 (U-Net Slot):** Keep **`old500`** (recorded in `best_models.json`), switch to **`unet630`** (1:1 `λ=630` backbone parity with `dit630`), or pick **`lm1300`** (#1 AK obstacles)?
2. **User Decision 2 (Cluster GPU Confirmation):** Confirm `rsync` + `sbatch run_job_phase01_debug.bash` (with chosen `UNET_MODEL=...`) so Gate G0 (GPU timing) and Gate G1 (25-shape fixed `E_arclen` + closed-barrier + stratified OOD) run cleanly on GPU.
