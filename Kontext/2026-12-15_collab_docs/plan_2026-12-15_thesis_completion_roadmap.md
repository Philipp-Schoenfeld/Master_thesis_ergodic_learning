# Thesis Completion Roadmap: From Existing Results to Submission-Ready Master Thesis

**Date:** 2026-12-15  
**Repository:** `Master_thesis_ergodic_learning`  
**Context:** Integrates all findings from local `v2` verification (`phase01_multisolver`) AND the newly unpacked `transfer/15_12_26` cluster archive (`401` DBs + `UNROLL-s8-w630`).

---

## 0. Strategic Shift: Stop Exploring, Start Closing!

After evaluating `transfer/15_12_26`, the thesis **already has most of its core empirical evidence** across 25–126 shapes and >18,000 cluster runs. The primary risk to finishing is **not** a lack of models or experiments — it is scope creep.

### Hard Freeze Rules (No More New Model Variants)
- **Frozen 3-Model Lineup:**
  - **2D:** **`dit630`** (DiT Flow), **`unet630`** (U-Net Flow — decisively beats `old500` on `screen_s6..s9`, `stress_L40`, and `stress_active` AK), **`selfsup`** (Single-Pass Self-Supervised; cite `selfsup_v2_fix` from `stress_test_L40_selfsup_v2_fix`).
  - **3D:** **`lm630dit`**, **`lm630unet`**, **`selfsup_3d`**.
- **Explicitly Retired (Cite Briefly as Negative Ablations Only):**
  - `UNROLL-s8-w630` (does not beat `unet630` on `stress_test_L40` and trails `dit630` on few-step Pareto),
  - `iSVGD` (~0 improvement at +30% runtime),
  - `old500`, `unet0/210/1890`, `diff630`, `dits_old`, `dfl`, `ebm`.
- **Frozen 3-Solver Matrix:**
  - **`TsvecSvgd`** (2nd-order Gauss-Newton SVGD, `beta=1` & `beta=10`),
  - **`AdamSvgd`** (1st-order SVGD, `beta=100`),
  - **`Sun FM-Stein`** (PointMassLQR dynamics-constrained flow matching).

---

## Work Package 1 — Consolidate Existing Cluster Goldmine into Thesis Figures (2–3 Days, 100% Local)

Zero GPU time needed. Build clean, reproducible plotting & statistical summary scripts (Wilcoxon signed-rank tests + bootstrap 95% CIs, unified `AGENTS.md` style) directly from `transfer/15_12_26/unpacked/` and existing `results/`:

1. **Thesis Fig. 1 — Strong Initialization Sensitivity Across Solver Classes:**
   - Combines `smoothness_comparison_20261009` (`Sun`: ~5× error drop), `init_comparison_20261019` + `svgd_convergence_full4` (`Adam` & `TSVEC`), and the WP2 GPU `E_arclen` 25-shape curves.
2. **Thesis Fig. 2 — Known-Target & 126-Shape Stress-Test Warm-Start Dominance:**
   - Source: `showcase25_L40_with_isvgd` (25 shapes, 2,625 runs), `stress_L40_with_isvgd` (126 shapes, 3,780 runs), `screen_s5..s12` (`0 / 25 / 500` iters), and `stress_test_L40_solver` / `_solver_gn` / `_selfsup_v2_fix`.
   - Core message: At just **25 iterations**, `unet630` (`1.355`, `3.4 s`, `len 12.5`) and `dit630` (`2.294`) beat `lintsvec@500` (`2.580`, `4.7 s`, `len 18.0`), `linadam@500`, and `smc` on 30% shorter paths; at **0 iterations**, `unet630` (`0.517`) & `dit630` (`0.545`) beat `lintsvec` (`7.944`) by **15×**.
3. **Thesis Fig. 3 — Resolving Active Sensing (`walk_len=4.0` vs. Confounded `walk_len=6.1`):**
   - Source: `screen_s0..s15` + `stress_active` (126 shapes, 7,560 runs) + `groups_active_rbf/ak`.
   - Core message: Explains cleanly why `walk_len=6.1` gave `lintsvec` a 15% path-length advantage (`34–36` vs `30`), while at matched `walk_len=4.0` (`s13`/`s15`), `unet630` & `dit630` beat `lintsvec`, `linadam`, and `smc` simultaneously on `E_truth`, `belief_rmse`, and `swept06` — backed by equal-distance anytime curves extracted from saved per-round DB paths.
4. **Thesis Fig. 4 — 2D & 3D Obstacle Benchmarks:**
   - Source: `exploration_comparison_obstacles_dice6_r0.08` (4,550 runs), `exploration_comparison_3d_flat` & `3d_flat_obstacles_dice6_r0.08` (4,200 runs), plus WP2 closed 2D barrier study (`narrow_gate`, `diagonal_barrier`, and honest `u_trap` boundary).
5. **Thesis Table 1 — Compact Negative-Ablation & Architecture Summary:**
   - Summarizes `dit630` vs `unet630` vs `selfsup` alongside 1-line empirical disqualifications of `old500`, `UNROLL-s8-w630`, and `iSVGD`.

---

## Work Package 2 — Only 2 Targeted Cluster GPU Runs (2–3 Days, ~8 GPU-Hours Total)

Close every remaining methodological gap identified by peer review (GPU wall-clock timing, 25-shape `E_arclen` proof, and fair `walk_len=4.0` multi-solver active-sensing verification). Both scripts are already written and unit-tested (`9/9` passing); requires explicit user `sbatch` confirmation:

1. **GPU Job 1 — `run_job_phase01_debug.bash` (`UNET_MODEL=unet630`, 4h `--qos=debug`):**
   - **Phase 0.2 GPU Few-Step ODE Sweep** (25 shapes × 16 cands, `steps = 2..100`) → delivers true GPU wall-clock latency (`ms/round`) for `dit630`, `unet630`, `selfsup` (**Thesis Fig. 5: Speed vs. Quality GPU Pareto**).
   - **Phase 1.1–1.4 Full 25-Shape GPU Benchmark (`arclen_weights=True`):** Within-shape Spearman CIs (`n_cand=20`), 25-shape 3-solver init-sensitivity (`tsvec@150`, `adam@300`, `sun@600`, independent `ref_iters=600`), closed 2D obstacle barriers (`narrow_gate`, `diagonal_barrier`, `u_trap`), and stratified `n=25/round` OOD check with `ref_iters=200`.
2. **GPU Job 2 — `run_job_phase2_pilot.bash` (`UNET_MODEL=unet630`, update `seg_budget=4.0` + `walk_len=4.0`, `cfm_steps=16`, 4h `main`):**
   - **Fair Multi-Solver Active-Sensing Verification (`10 shapes × 2 variants × {RBF, AK}`):** Combines ALL fixes simultaneously (few-step GPU inference + `arclen_weights=True` & `select_arclen=True` + matched `walk_len=seg_budget=4.0` + `tsvec`, `adam`, `sun` + `phase2_pilot_rounds.csv` equal-distance curves) → **Thesis Fig. 6: Fair Equal-Time & Equal-Distance Multi-Solver Active Sensing**.

*(Optional contingency ONLY if Job 1 shows `dit630@16` still misses the GPU wall-clock inequality against `tsvec`: add a 2nd-order Heun/RK2 ODE integrator option in `CfmPlanner` to get `16`-step quality at `8` steps — ~30 lines of code, zero retraining!)*

---

## Work Package 3 — Focused 3D Curved-Surface / SE(3) Showcase (2–3 Days, High Thesis Value)

Connects directly to the thesis's downstream TSVEC motivation (`Li et al. 2026`, SE(3) surface coverage) without triggering another massive sweep:

- Sync `selfsup_3d` from the cluster via `rsync` (so all 3 frozen 3D models `lm630dit`, `lm630unet`, `selfsup_3d` are local/available).
- Run a clean **15-curved-surface SE(3) init-sensitivity & warm-start showcase** on `3D_ergodic_learning/ergodic_dataset_3d_lm.db` (using existing `eval_lm3d_compare.py` + `surface3d.py` + `orientation_energy.py`), comparing learned 3D priors vs. naive 3D initializations on footprint coverage, standoff deviation, and surface-normal pointing angle.
- Generate **Thesis Fig. 7** (3D curved-surface quantitative bars + 2–3 crisp qualitative 3D trajectory renders / optional MuJoCo Panda IK snapshot from `mujoco_3d/`).

---

## Work Package 4 — Thesis Outline & Storyline (Direct 1:1 Mapping to Figures)

| Chapter | Core Claim | Anchoring Figures / Tables |
|---|---|---|
| **1. Introduction** | Ergodic solvers are non-convex & init-sensitive; generative B-spline priors yield smooth, fast warm-starts for active sensing and SE(3) coverage. | Conceptual pipeline diagram |
| **2. Background & Related Work** | Spectral/Sinkhorn ergodic metrics; 1st-order (`AdamSvgd`), dynamics (`Sun FM-Stein`), and 2nd-order (`TsvecSvgd`) solvers; B-spline Flow Matching (DiT, U-Net) & Self-Supervised single-pass models; annealed GP-UCB / Attentive Kernel active sensing. | Equations + taxonomy table |
| **3. Method** | Particle-conditioned B-spline CFM (`dit630`, `unet630` with start-inpainting & Sinkhorn loss) vs. single-pass `selfsup`; **arc-length-consistent ergodic objective** (analytic quotient-rule Jacobian); few-step ODE acceleration; annealed `debt_density` active sensing. | Architecture diagram + Jacobian derivation |
| **4.1 Metric Integrity & Init-Sensitivity** | `E_param` misranks executed paths (within-shape Spearman `0.16–0.33`); under `E_arclen`, learned warm-starts beat naive starts across all 3 solvers (and crush convex/pass-through barriers, while deep concave `u_trap` defines the boundary of local gradient guidance). | **Fig. 1**, **Fig. 4 (2D barriers)** |
| **4.2 Model Architecture & Speed Pareto** | `dit630` vs. `unet630` vs. `selfsup` across GPU latency & few-step quality; why `UNROLL-s8`, `iSVGD`, and `old500` were retired. | **Fig. 5 (GPU Pareto)**, **Table 1** |
| **4.3 Known-Target & Hard Stress Benchmarks** | On 25 holdout + 126 hard stress shapes (`L=4.0`), 25-iter warm-starts beat 500-iter from-scratch solvers and SMC on 30% shorter paths; `Adam` & `TSVEC(beta=10)` amplify warm-start gains. | **Fig. 2** |
| **4.4 Online Active Sensing** | Resolving the `L=6.1` vs `L=4.0` path-length confound (`screen_s0..s15`, `stress_active` 126 shapes); equal-distance & equal-time multi-solver pilot; reference-controlled `debt_density` OOD analysis. | **Fig. 3**, **Fig. 6** |
| **4.5 3D Extension & Obstacles** | 3D flat + obstacles (`4,200` runs: learned priors win `belief_rmse`) + curved SE(3) surface showcase (`pointing`/`standoff`/coverage). | **Fig. 4 (3D)**, **Fig. 7** |
| **5. Discussion & Conclusion** | Honest synthesis of when learned warm-starts win vs. boundary conditions (unconstrained flat 2D `tsvec@500` at mismatched path lengths, deep concave U-traps, `selfsup` start-gap) + future work (global obstacle conditioning, start-conditioned `selfsup`, Heun/consistency distillation). | Summary decision matrix |

---

## Work Package 5 — Concrete 2-Week Execution Schedule

| Window | Tasks | Gate / Milestone |
|---|---|---|
| **Days 1–2** | Run WP1 local plotting & stats scripts on `transfer/15_12_26` DBs (Figs. 2, 3, 4 draft). Confirm `UNET_MODEL=unet630` and submit **GPU Job 1** (`phase01_debug`, 4h). | Claude Code `review-result` on WP1 + GPU Job 1 |
| **Days 3–4** | Inspect GPU Job 1 Pareto (check if `steps=16` passes G0 or apply 30-line Heun/RK2). Submit **GPU Job 2** (`phase2_pilot`, `seg_budget=4.0`, 4h). | **Advisor Checkpoint 1:** Present Figs. 1–6 draft! |
| **Days 5–7** | Run WP3 (3D curved SE(3) 15-surface showcase + qualitative renders → Fig. 7). Clean up repo & reproducibility README. | Claude Code `review-result` on Fig. 7 & final tables |
| **Days 8–14+** | **Experimental Freeze** — pure thesis writing (Ch. 3 → Ch. 4 → Ch. 2 → Ch. 1 & 5) using frozen, peer-verified figures and tables. | Draft complete for supervisor review |

---

## Immediate Actions While Waiting for 22:22 Claude Review (No Cluster Needed)
We can start **WP1 immediately right now locally** (writing the clean, reproducible thesis figure & statistical analysis script over `transfer/15_12_26/unpacked/` DBs — producing publication-ready **Fig. 2** [`showcase25_L40` + `stress_L40` + `stress_test_L40_solver`] and **Fig. 3** [`screen_s0..s15` equal-length active-sensing resolution + `stress_active` 126 shapes] with paired Wilcoxon p-values & bootstrap CIs!).
