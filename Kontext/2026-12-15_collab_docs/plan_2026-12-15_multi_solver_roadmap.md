# Multi-Solver Thesis Action Plan: Init-Sensitivity, Learned Warm-Starts & Active Sensing

- **Date:** 2026-12-15
- **Authors:** Antigravity (drafted in consultation with Claude Code via `peer ask`)
- **Goal:** Establish a rigorous, solver-agnostic thesis pipeline that (1) demonstrates *when and why* ergodic trajectory solvers are initialization-sensitive, (2) evaluates fast learned warm-starts fairly on both iteration count and wall-clock time across solver families, and (3) transfers the validated gains cleanly to active sensing — with strict Go/No-Go gates to avoid wasted cluster compute.

---

## 1. Core Solver Portfolio & Framing

The central thesis axis is **`init × solver × compute/iteration budget`**, not a solver-vs.-solver horse race. We explicitly avoid locking into `TsvecSvgd` alone and test **3 core solver families + 1 conditional fallback**:

| Role | Solver (Repo Module) | Why Included |
|---|---|---|
| **Core 1** | **`TsvecSvgd`** (`exploration/common/tsvec_svgd.py`, `BatchedTsvecSvgdTorch`) | 2nd-order Gauss-Newton SVGD (K=10 Fourier); downstream TSVEC target and fast baseline; acts as the preconditioned control. |
| **Core 2** | **`AdamSvgd`** (`exploration/common/adam_svgd.py`) | 1st-order SVGD wrapping **`TsvecSvgd`'s exact K=10 energy & Jacobian** (unlike legacy `linadam`/`BatchedSvgdTorch` at K=8). Gives a 100% controlled ablation: *does 2nd-order preconditioning or the learned prior resolve init-sensitivity?* Already shown to be strongly init-sensitive (`init_comparison_20261019`), yet never evaluated *with* learned priors in the active-sensing matrix. |
| **Core 3** | **`Sun FM-Stein (PointMassLQR)`** (`exploration/common/sun_refine.py`, `BatchedSunTorch`) | Dynamics-constrained 1st-order LQR flow matching (same kernel as dataset generation); strongly init-sensitive (`smoothness_comparison`: `1.35` vs `6.56`); already batched. |
| **Conditional 4** | **`Sun FM-Sinkhorn (PointMassLQR, Torch-GPU)`** (`exploration/common/sun_sinkhorn.py`) | Activate **only if** (a) Sun FM-Stein exceeds the G0 CPU/JAX cost ceiling (Sinkhorn has a GPU-Torch twin), or (b) Sun FM-Stein exhibits its known multi-mode mass-split failure (`61/39` on `75/25`) on multi-modal belief targets. Keep `pointmass` only (drop unstable `jerk`+Sinkhorn). |

**Explicitly out of scope (dropped):** `LM` (teacher generator, no swarm), `CE_Ergodic`, `LB_Ergodic`, `SigKernel_CMA` (standalone legacy 2D demos without batching, start-pinning, or `bs.run` contract).

**Init methods per solver:** `init ∈ {best fast learned prior(s) (few-step dit630 / old500, plus selfsup), linear rays, random walk / noise}`.

---

## 2. Canonical Execution & Objective Consistency Policy

- **Canonical execution model (Active Sensing):** Constant-speed robot with fixed spatial measurement density and fixed per-round driving distance (`seg_budget`) — physically aligned with `measure()` + `thin()` (dwelling produces near-duplicate GP observations discarded by `thin()`).
- **Root fix for parameter-time vs. arc-length mismatch:** In `sample_annealed_mission.py`, `TsvecSvgd` / `AdamSvgd` and candidate selection currently evaluate `c_k` via plain `.mean()` over B-spline parameter samples while execution applies `resample_arclength`.
  - In Phase 1, run a reproducible diagnostic across all 25 shapes for **every core solver + raw network outputs (`n_iters=0`)** measuring `speed_CV`, `max/min |dx/du|`, `E_param` vs. `E_arclen`, and Spearman rank correlation between candidate rankings by `E_param` vs. `E_arclen`.
  - **Trigger:** If Spearman `< 0.9` or median `E_arclen / E_param > 1.25` (as our preliminary 3-shape check on `TsvecSvgd` indicated), switch the shared `c_k` in `tsvec_svgd.py` (automatically inherited by `AdamSvgd`!) and candidate selection in `sample_annealed_mission.py` to **differentiable arc-length-weighted `c_k`**: weight sample $t$ by normalized smoothed local segment length $w_t = \frac{1}{2}(\sqrt{\|x_t - x_{t-1}\|^2 + \epsilon^2} + \sqrt{\|x_{t+1} - x_t\|^2 + \epsilon^2})$ (endpoints half-weighted), keeping both the $F_k' \cdot w_t/L$ and quotient-rule $(F_k - c_k) \cdot \nabla w_t / L$ terms in the analytic Jacobian (checked against FD to `< 1e-6`). If raw network samples (`n_iters=0`) themselves have high `speed_CV`, report that explicitly before deciding whether retraining/re-projection is needed.
  - **Sun-only sensitivity check:** Because LQR dynamics intentionally modulate speed (dwell over density peaks), run one paired check executing `Sun` on its own **time grid** (no `resample_arclength`) so we do not unfairly penalize dynamics-based solvers by execution choice alone.

---

## 3. Phased Roadmap & Go/No-Go Decision Gates

### Phase 0: Plumbing, Fast-Prior Sweep & Cost Check (Gate G0 — 1–2 days, local + 1 debug-QOS job)
1. **Few-step ODE sweep on existing checkpoints (zero training, ~1 h):**
   - `apply_cfm_belief.CfmPlanner.__init__` already exposes `steps=100` (no model changes needed). Write `eval_fewstep_cfm.py` (in `thesis_architecture/evaluation_full_matrix/`) to evaluate existing `dit630`, `unet630`, `old500` on the 25 holdout shapes at `steps ∈ {1, 2, 4, 8, 16, 100}`, logging Hellinger, K=10 error, `E_arclen`, `speed_CV`, and GPU wall-clock time per 8 candidates.
   - Goal: identify whether 4–10 step `dit630`/`old500` cuts forward latency from `4.7–7.3 s/mission` down to `< 0.5 s/mission` without losing single-shot quality, alongside `selfsup` (`50 ms/mission`).
2. **Unified `bs.run` adapter for all 3 core solvers:**
   - Add a thin `BatchedAdamSvgdTorch` adapter in `svgd_batched.py` (wrapping `exploration/common/adam_svgd.py:AdamSvgd`, same K=10 energy and hard start-pin as `BatchedTsvecSvgdTorch`).
   - Wire `BatchedSunTorch` into `run_mission` via `target_fn` (verified API difference: `BatchedSunTorch.run(init_curves, phis, start, seeds, n_iters, ...)` expects density grids `phis`, whereas `BatchedTsvecSvgdTorch.run` expects `phi_k` Fourier coefficients). Keep a thin GPU-Torch wrapper for `sun_sinkhorn.run_batch(..., device='cuda')` ready as Conditional 4.
   - Verify all core adapters satisfy: exact start-pinning, identical `n_iters=0` output (= raw init), and reproducible seeding.
3. **Timing & cost budget check (1 debug-QOS GPU job on RTX 3090 / A5000):**
   - Measure wall-clock seconds/round for each core solver at `n_iters ∈ {10, 25, 50, 100, 250, 500}` (no extrapolation!) and project total cluster cost for the planned matrix against an explicit ceiling (default: **<= 3 GPU-days per solver**, subject to Philipp's confirmation).
   - **Gate G0:** Any solver failing exact `n_iters=0` parity, start-pinning, or the cost ceiling is fixed or replaced (e.g. `Sun FM-Sinkhorn` GPU-Torch if CPU/JAX `Sun FM-Stein` exceeds budget) before Phase 1.

### Phase 1: Objective Consistency & Static Init-Sensitivity Across Solvers (Gate G1 — 2–3 days)
1. **Parametrization diagnostic (`analyze_param_vs_arclen.py`, 25 holdout shapes):**
   - Run on all 3 core solvers (`TsvecSvgd`, `AdamSvgd`, `Sun`) + raw network samples (`dit630`, `old500`, `selfsup`) on both static holdout densities and a sample of logged mission `debt_density` grids (from existing DBs/runs).
   - Apply the arc-length-weighted `c_k` fix if the trigger in Section 2 fires (unit-test analytic Jacobian vs. finite differences to `< 1e-6`, matching `test_tsvec_svgd.py`).
2. **Static init-sensitivity & warm-start benchmark (25 holdout shapes × 3–5 seeds, offline — no mission loop):**
   - Matrix: `{best fast CFM (from Phase 0), selfsup, linear rays, random walk}` × `{TsvecSvgd, AdamSvgd, Sun}` across `n_iters ∈ {0, 10, 25, 50, 100, 250, 500}`.
   - Record both **iteration-matched** and **wall-clock-matched** `E_arclen`, Hellinger, smoothness, and path length (plus Sun time-grid sensitivity check).
3. **Offline OOD check (cheap, < 30 min):**
   - Evaluate raw `dit630`, `unet630`, `unet0`, `old500`, `selfsup` on logged round-0..4 `debt_density` targets vs. clean holdout shapes (no SVGD) to test Root Cause 4 (OOD shift) directly.
4. **Hard-regime solver-only init-sensitivity diagnostic (only if `TsvecSvgd` shows weak init-sensitivity on flat 2D in step 2):**
   - Run `TsvecSvgd` (and `AdamSvgd`) **without ML** (random / ray inits only, 10–30 starts) on one genuinely non-convex constrained problem using existing repo modules:
     - **Option 1 (preferred if thesis targets 3D/SE(3)):** Curved 3D surfaces (`exploration_3d/surface3d.py`, `3D_ergodic_learning/surfaces.py`) with SE(3) surface-normal alignment (`orientation_energy.py`) + 3D obstacles.
     - **Option 2 (faster to prototype in 2D):** Topologically hard 2D obstacle layout (narrow passage / U-trap room in `workspace_obstacles.py`, where straight billiard rays get trapped).
   - Measure final-energy spread, local-minimum failure rate, and time-to-threshold.
5. **Gate G1 (Go/No-Go per solver) + Supervisor Checkpoint 1:**
   - **GO for solver X into Phase 2** iff a learned prior beats linear rays by **`>= 10%`** in `E_arclen` (or Hellinger) at matched low iteration counts (e.g. `25/50/100`) **or** strictly dominates on the wall-clock-vs.-quality Pareto curve, with paired Wilcoxon `p < 0.01` over 25 shapes.
   - Any solver that fails G1 on flat 2D is **not** pushed into full active-sensing runs (kept at most as a flat-2D negative control; if it passed the hard-regime diagnostic, discuss scope with Philipp's supervisor before building a constrained-regime training/eval track).

### Phase 2: Active-Sensing Pilot with Fixed Protocol & Primary Metric (Gate G2 — 2–3 days)
1. **Pre-register primary Active-Sensing protocol & metrics:**
   - Fixed per-round driving budget (`seg_budget = 5.0` for all methods; optional ablation `seg_budget = 2.5` or `info_gain_cutoff` if early-round belief commitment still hurts).
   - **Primary metrics (joint, reported at equal cumulative driven distance):** `belief_rmse` + `E_truth` (arc-length consistent) + `swept06` + **wall-clock seconds/mission** (so `gpgoal` cannot win on `E_truth` alone while destroying `belief_rmse`).
2. **Pilot run (5 representative shapes × 2 variants = 10 missions per cell):**
   - Run **only solvers passing G1** (plus `TsvecSvgd` as reference) × `{best fast prior(s), linear rays}` + non-ergodic baselines (`lawn`, `gpgoal`) on RBF kernel first; also run a 5-shape AK `seg_budget` check to confirm AK behaves consistently with RBF.
3. **Gate G2 (Go/No-Go) + Supervisor Checkpoint 2:**
   - **GO to Phase 3** iff the G1 direction of gain holds in the mission pilot on the primary metrics at equal driven distance and/or equal compute time (no sign reversal).
   - **Pivot / Stop Rule:**
     - If G2 fails **and** Phase 1's OOD check showed strong degradation on `debt_density` → **optional Phase 2b**: fine-tune the **single fastest** architecture (few-step `dit630` or start-conditioned `selfsup` with diversity loss) on collected active-sensing `debt_density` rollouts + mid-mission starts under `seg_budget`, then re-run G2 **once**.
     - If G2 still fails → **stop scaling up**; write up the validated multi-solver static G1 results + the honest active-sensing transfer findings without burning cluster weeks hunting for noise.

### Phase 3: Full-Scale Thesis Benchmark & Final Figures (Gate G3 — Cluster)
- Only for solver × prior combinations that passed G2:
  - Full `25 holdout shapes × 7 variants` under the frozen Phase-2 protocol (RBF first; add AK only for winning pairs).
  - Canonical thesis figures:
    1. **Init-sensitivity across solver families** (Phase 1: `AdamSvgd`, `Sun`, `TsvecSvgd` flat vs. constrained),
    2. **Wall-clock Pareto frontier** (quality vs. compute time, few-step CFM & `selfsup` vs. from-scratch),
    3. **Active-sensing equal-distance & equal-compute comparison** (`belief_rmse`, `E_truth`, `swept06`, paired bootstrap CIs over 25 shapes).

---

## 4. Verification & Risk Controls

- Every code change (new `BatchedAdamSvgdTorch`, arc-length-weighted `c_k`, few-step ODE wrapper) gets deterministic unit tests (finite-difference Jacobian check `< 1e-6`, `n_iters=0` identity check, start-pin check) and a peer code review via `peer_cli.py review-diff` before running cluster jobs.
- All cluster jobs follow `AGENTS.md` safety rules (explicit user confirmation before any `sbatch`, `--qos=debug` for G0 timing, resumable DBs for G3).
- No new model training occurs before Gates G0 and G1 are completed and reviewed with Philipp's supervisor.
