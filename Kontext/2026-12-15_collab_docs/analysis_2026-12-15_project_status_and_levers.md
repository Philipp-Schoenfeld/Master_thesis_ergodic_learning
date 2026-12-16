# Project Status Analysis & Highest-Leverage Next Steps (Master Thesis: Ergodic Learning)

- **Date:** 2026-12-15
- **Repo state inspected:** Local `main` at `1018cb38` plus uncommitted local analysis files from 2026-11-16..24 (`Kontext/2026-11-24_plane3d_equal_distance_analyse.md`, `analyze_budget_experiment.py`, `analyze_lintsvec_advantage.py`, etc.). Note: `git fetch` against `git@github.com:...` hung non-interactively (SSH auth unavailable without user prompt), so remote updates beyond `1018cb38` could not be pulled automatically.

## 1. Reframing: What Actually Works vs. What Failed

The impression "all approaches so far have failed" is too broad — the experimental record shows a sharper split:

1. **What works already:**
   - **Single-shot in-distribution generation (`results/cfm_models_20261028/report.md`, 144 holdout cases):** `dit-l630` achieves mean Hellinger `0.298` (best-of-30 `0.269` vs. ground truth `0.268`), K=10 error `0.558` vs. straight chords `96.4`, coverage `0.786` vs. `0.812`.
   - **1st-order SVGD warm-starting (`results/init_comparison_20261019/summary.csv`, `results/svgd_convergence_full4/convergence_summary_3000iters.csv`):** Under `adam_svgd` (1st-order), learned initializations (`selfsup` `0.147`, `cfm` `0.166`) clearly beat `linear` (`0.240`) and `random_walk` (`0.353`) in final ergodic error and converge in far fewer iterations.
   - **Active sensing at `n_iters=0` (`results/convergence_tests_main/sweep_by_iters.csv`, AK, 25 shapes x 3 variants):** Raw networks (`old500@0`: `5.84`, len `21.8`; `dit630@0`: `5.97`, `swept06=0.992`, len `24.5`; `selfsup@0`: `6.61`, len `21.2`) clearly beat unrefined straight rays (`lintsvec@0`: `10.47`, len `28.4`) while driving shorter paths. **Important caveat:** At matched or lower wall-clock time, `lintsvec@25` (`5.59`, len `28.8`) already beats all three `@0` networks on unadjusted `E_truth` (though with longer paths), so a fair comparison requires **both** equal path length and equal compute time.
   - **Equal per-round driving budget (`plots/exploration_comparison_budget5/analysis/budget_paired.csv`, `seg_budget=5`, RBF, 25 shapes x 3 variants):** Without the budget, networks trailed `lintsvec` by `+1.40` to `+1.74` (all significant). With `seg_budget=5`, the gap is **no longer statistically detectable** (`selfsup -0.35 [-1.18, +0.54]`, `dit630 -0.29 [-0.91, +0.49]`, `unet630 +0.16 [-0.59, +1.06]`), though CIs are wide (`±~0.8`) and `lintsvec` itself worsened slightly (`+0.48 [-0.06, +0.97]`). Note that the offline length-matched proxy still showed `+0.68..+1.01`, which the causal run showed was largely an artifact of truncating late-round replanning; AK has not yet been tested under `seg_budget`.

2. **What actually failed:** The specific claim that *"learned warm-starts + 2nd-order TSVEC-SVGD beat solving from scratch in both quality and wall-clock time in 2D / flat-3D active sensing"*.

## 2. Five Root Causes (Distinguishing Verified Facts from Hypotheses)

### Root Cause 1 (Confirmed Code Inconsistency; Causal Share Still Open): Parameter-Time Planning vs. Arc-Length Execution
- **Confirmed in code (`sample_annealed_mission.py`):**
  - `TsvecSvgd` and candidate selection (lines 313, 318–319) evaluate Fourier coefficients as a plain `.mean()` over B-spline **parameter-time** points (`B32 @ cps`), with no constant-speed constraint.
  - Execution (line 349) resamples the selected trajectory uniformly by **arc length** (`resample_arclength(winner, n_pts)`), and `E_truth` is computed on those arc-length-uniform driven points.
- **Preliminary spot check (not a full repo benchmark — 3 static shapes `A`, `organic_30`, `korean_5`, 1 seed, 8 linear rays, static target, CPU):** `TsvecSvgd` develops strong velocity variation (`speed_CV` rising from `0.00` to `0.37–0.88`), creating large `E_arclen / E_param` gaps at 250 iterations (`3.5x–13.1x`, e.g. `A`: `E_param=0.221` vs `E_arclen=2.901`; `korean_5`: `E_arclen` rises `0.742@100 -> 2.072@250`), though intermediate iterations are non-monotone (`A@25`: `0.51x`; `korean_5@100`: `0.86x`).
- **Why causal attribution to the active-sensing sweep trend is NOT yet established:**
  - In `sweep_by_iters.csv` (AK), `dit630` worsens from `5.97@0` to `6.62@25` and stays flat (`6.61–6.68` up to `1000`), while `old500` is noisy/non-monotone (`5.84@0`, `5.75@100`, `6.60@500`, `6.05@1000`), even as `E_ref_best` drops (`dit630`: `0.83 -> 0.18`; `old500`: `2.52 -> 0.20`).
  - However, `lintsvec` runs the **same** `TsvecSvgd` + `resample_arclength` pipeline and its `E_truth` stays flat from 25 to 1000 iterations (`5.59@25, 5.54@50, 5.84@250, 5.60@500, 5.52@1000`) while `path_len` grows for every method (`old500`: `21.8 -> 30.4`, `dit630`: `24.5 -> 29.8`, `lintsvec`: `26.2 -> 33.4`). (And `linadam`, which worsens `5.48@100 -> 6.46@1000`, uses the separate `Adam-SVGD` K=8 backend.)
  - **Plausible hypothesis to test:** Because networks start near low `E_ref` (`0.8–2.5`), extra SVGD iterations may primarily re-time/stretch curves (hurt by `resample_arclength` and longer paths on stale beliefs), whereas `lintsvec` starts at `E_ref ~ 11` and must reshape geometry. Confirming this requires a reproducible script over all 25 shapes on stored mission targets/inits measuring `E_param`, `E_arclen`, `speed_CV`, and paired `iter k vs 0` CIs.

### Root Cause 2 (Verified): Wall-Clock Compute Mismatch (100-Step CFM vs. 2nd-Order TSVEC)
- From `results/timing_tests_cluster_rtx3090/timing_components.csv` and `timing_missions_summary.csv` (RTX 3090, 8 candidates, 5 rounds, `n_missions=6`):
  - `tsvec_svgd` costs `~1.67–1.79 ms/iter` (`84 ms` for 50 iters; `4.16 s/mission` for 500 iters). Extrapolating linearly to 25 iterations (where `lintsvec` plateaus in `sweep_by_iters.csv`) gives **~45 ms/round (~0.22 s/mission, extrapolated, not directly timed)**.
  - 100-step CFM forward passes cost **0.93 s/round (`4.70 s/mission`, `dit630`)** to **1.48–1.52 s/round (`7.31–7.36 s/mission`, `unet630`/`old500`)**:
    - **Planning-only & RBF full-mission (`s_belief = 0.004 s`):** CFM is **~20x–30x slower** than extrapolated `lintsvec@25` (and even slower than full 500-iter `lintsvec` at `4.24 s`).
    - **AK full-mission (`s_belief ≈ 3.81 s/mission` dominates):** `dit630@0` (~`8.6 s`) is still **~2x slower** than extrapolated `lintsvec@25` (~`4.1 s`).
  - Only `selfsup` is fast (`9.3 ms/round`, `0.050 s/mission`), but its current checkpoint has `start_cond=False` (needing refinement just to close a `0.17–0.38` start gap at 100 iters) and near-collapsed candidate diversity (`~0.08`).

### Root Cause 3 (Verified): Unconstrained Flat 2D / Flat 3D Benchmarks Are Too Easy for 2nd-Order Solvers
- In single-shot LM (`results/cfm_models_20261028/report.md` Part B, K=16), straight chords overtake every learned model after 10 iterations (`0.223` vs `0.228–0.240`) and reach a better final Hellinger (`0.212` vs `0.224–0.235`).
- In flat 2D (`lintsvec`), 2D `dice6` obstacles (6 small convex circles, 12% area), and flat 3D (`plane=flat`, no curvature, no SE(3) alignment, no obstacles, no IK), 8 angular rays + Gauss-Newton TSVEC rarely get trapped in bad local minima.
- Thus the premise *"the solver is strongly init-sensitive and trapped in local minima"* holds for **1st-order SVGD (`adam_svgd`, `Sun`)** and very tight compute budgets, but does **not** hold strongly for unconstrained flat 2D/3D with 2nd-order TSVEC.

### Root Cause 4 (Hypothesis): Train-to-Mission Distribution Shift (OOD Conditioning)
- Models were trained on clean static densities (plus single-mask `unk0`), whereas active sensing conditions on `debt_density(mu, sd, visit, kappa)` (flat in round 0, UCB-broad early, carved-out visit holes later).
- **Hypothesis:** This OOD shift may explain why `dit-l630` wins in-distribution (`cfm_models_20261028`: `H=0.298` vs `unet-l0` `0.359`) yet loses to `unet-l0` (`9.05 / 8.55`) and `old500` (`8.78 / 7.62`) in `as_models_20261028` (`dit-l630`: `10.13 / 9.82`, and `+4.04` worse than linear rays at `L=9` under `ten_samples`).
- **Proposed test:** Run a quick offline ablation evaluating raw `dit-l630`, `unet-l630`, `unet-l0`, `old500` directly on logged round-0..4 `debt_density` grids vs. clean holdout shapes (no SVGD).

### Root Cause 5 (Verified): Flawed Primary Active-Sensing Metric & Unbudgeted Long-Horizon Execution
- Full-segment execution (5–7 units/round without replanning) commits heavily to noisy early beliefs; cutting to `seg_budget=5` improved all three tested networks significantly (`budget_paired.csv`: `-0.76` to `-1.55`).
- `E_truth` alone rewards greedy exploitation over exploration:
  - 2D (`plots/exploration_comparison_combined/summary/ranking.csv`, 350 missions/method): `gpgoal` gets the lowest `E_truth` (AK `4.702`, RBF `6.931`) despite having the **worst `belief_rmse`** (AK `0.1264` vs `lintsvec` `0.0785`; RBF `0.2196` vs `0.1278`) and much lower coverage (`swept03`: AK `0.861` vs `0.962`).
  - 3D (`Kontext/2026-11-24_exploration_comparison_3d.md`, 175 missions/method): `gpgoal` again gets the lowest `E_truth` (AK `2.23`, RBF `3.64`) with the worst belief RMSE (`0.217`) and lower coverage (`0.90`).

## 3. Prioritized Next Levers (Highest ROI First)

### Lever 1 (Immediate, 1–2 days): Diagnose & Fix Objective–Execution Consistency + Validate `seg_budget` on AK
1. First write a reproducible diagnostic script (e.g. `analyze_param_vs_arclen.py`) on all 25 shapes using actual mission targets/inits (including **raw network samples at `n_iters=0`**!) to measure `speed_CV`, `E_param`, and `E_arclen` for both networks and `lintsvec`.
2. Based on that diagnostic, align planning, execution, and (if needed) training consistently — either:
   - Execute time-parametrized trajectories consistently (if variable robot speed is physically desired — zero retraining needed!), OR
   - Introduce arc-length weighting / constant-speed penalty in `TsvecSvgd` + selection (and check whether raw network speed_CV is already low enough or requires matching teacher data/retraining).
3. Run the `seg_budget` causal test on **AK** as well before making a fixed per-round length budget (e.g. `seg_budget=5` or shorter receding horizon `2–3` / `info_gain_cutoff`) the universal protocol, then re-run a small `sweep_by_iters` (0..250 iters).

### Lever 2 (2–3 days, zero training first): Unlock the Wall-Clock Compute Pareto Frontier
- Evaluate existing `dit630` / `unet630` / `old500` checkpoints with **1, 2, 4, 8, 16 ODE steps** (Euler / Heun / midpoint) instead of 100 steps (`4.7–7.3 s`).
- Measure **wall-clock time vs. quality at equal path length** (both planning-only and full-mission for RBF/AK, including `selfsup@0` at `50 ms/mission` and directly timed `lintsvec@10/25/50`).
- If few-step CFM degrades too much, invest in **start-conditioned, higher-diversity `selfsup`** (already `9.3 ms/round`) or **shortcut/distilled flow matching** rather than more 100-step architectures.

### Lever 3 (Scope-defining diagnostic before any new training): Quantify Init-Sensitivity Where It Actually Matters
- Run a **solver-only** init-sensitivity study (no ML yet) on a genuinely non-convex constrained problem using modules already in the repo:
  1. Curved 3D surfaces (`3D_ergodic_learning/surfaces.py`, `exploration_3d/surface3d.py`) with **SE(3) surface-normal alignment** (`orientation_energy.py`) + 3D obstacles / Panda IK (`mujoco_3d/ik.py`), OR
  2. Topologically hard 2D/3D obstacles (narrow passages / U-traps where billiard-reflected rays get trapped), OR
  3. Real-time / dynamics-constrained solvers (`<50–100 ms/replan` or 1st-order/kinematic constraints where 2nd-order unconstrained TSVEC cannot converge in 25 steps).
- Measure final-energy spread, local-minimum failure rate, and wall-clock time-to-threshold across random/ray inits.
- **Align with supervisor early:** A clean boundary/negative finding on unconstrained flat 2D/3D with 2nd-order TSVEC paired with a strong positive result on a constrained/real-time/non-convex regime is far stronger scientifically than chasing marginal gains on flat 2D.

### Lever 4 (Only after Levers 1–3): Fix Primary Active-Sensing Metric & Close OOD Gap
- Fix one primary active-sensing metric (or Pareto pair: **Belief RMSE + Ergodic Coverage / `E_truth` at equal distance**, plus `swept_mass`) so exploit-only baselines like `gpgoal` cannot game the headline score.
- Only after confirming Lever 1–3 and the OOD ablation (Root Cause 4), fine-tune the winning fast generator (few-step DiT or start-conditioned `selfsup`) on real active-sensing rollout targets (`debt_density` + mid-mission starts, DAgger-style) under the fixed `seg_budget` protocol.
