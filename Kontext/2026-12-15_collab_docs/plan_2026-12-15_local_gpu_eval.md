# Local RTX 2070 SUPER Evaluation Plan: Airtight Thesis Data Package (Part A, Rev 2)

**Date:** 2026-12-15  
**User Directive:** Execute the full evaluation suite (**Part A: Evaluations-Läufe für die saubere Thesis-Datenbasis**) **locally on this workstation (`NVIDIA GeForce RTX 2070 SUPER`, `.venv\Scripts\python.exe`, `torch 2.5.1+cu121`, `geomloss` installed)** in direct coordination with Claude Code. Zero cluster `sbatch` / `ssh` commands.

---

## 0. Verified Local Baseline Facts & Key Decisions (Post Round-1 Review)
- **Primary U-Net slot (`old500`):** Keeps the user's recorded choice (`best_models.json`: `old500`) as the sole U-Net in Phase 1 and Phase 2 main tables. `unet630` is included **only** as a clearly labelled ablation in Phase 0.2 (via existing `--models`, ~2 min extra) and in the WP1 transfer DB analysis.
- **Canonical linear baseline preserved:** Phase 1 reference rays and Phase 2 primary `linear` arm keep `DEFAULT_WALK_LEN = 6.1` (`max(DEFAULT_WALK_LEN, 1.2 * seg_budget)`). Shorter rays are added **only** as a separate labelled control method `linear_L35` (`walk_len = 3.5` hard-coded for that method only) in Phase 1.2.
- **KV-Cache deferred out of Part A:** Deferred to a separate opt-in speed ablation after Part A so core network forward methods stay untouched during thesis data generation and all timing tables share one consistent sampler mode.
- **Existing 3D SE(3) results already on disk (`3D_ergodic_learning/results/`):** `lm3d_compare/summary.md` (`lm630dit` `0.00162`, `lm630unet` `0.00181` vs `DB teacher` `0.00403`) and `active_sensing_3d/report.md` (`n=27` missions with 95% CIs: `U-Net D512` `1.49e-3`, `DiT-B` `1.59e-3`/`1.87e-3` vs `linear` `2.10e-3`/`2.22e-3`). Consolidated in WP1; `selfsup_3d` noted as not synced locally.
- **`transfer/15_12_26` anomalies diagnosed:**
  1. `tsp_fill` in `stress_test_L40` vs `stress_test_L60`: `252/252` bit-for-bit identical rows (`path_len=0.19..1.76`) → flagged/excluded in L60 budget comparisons.
  2. `gpgoal` (`gp_goal_source='mean'`) in active mode: peak-camping yields #1 `E_truth` (`6.66`) with worst `belief_rmse` (`0.224`) and `swept06` (`0.909`) → report `E_truth`, `belief_rmse`, and `swept06` jointly as co-primary metrics.

---

## 1. Complete Step-by-Step Local Execution Plan

### Step A0 — All Code Changes & Tests (Completed BEFORE `review-diff` Gate and A1–A3 Runs)
1. **Fix `inpaint` overwrite bug (`thesis_architecture/flow_matching_cond_particles_start.py:467-469`):**
   - Replace with `inpaint = start_b is not None and (inpaint_start or getattr(model, 'start_inpaint', False))`.
   - Add unit test verifying `generate_particle_trajectories` honors `model.start_inpaint` without explicit `inpaint_start=True`.
   - Audit and list in the final report any existing result folders produced via `model_zoo.generate` / `visualise_set` with inpaint checkpoints (marking them pre-fix).
2. **Phase 1 upgrades (`run_phase1_init_sensitivity.py`):**
   - **Selection regret:** Compute per-shape `E_arclen(argmin E_param) - E_arclen(argmin E_arclen)` in Section 1.1 alongside within-shape Spearman rho.
   - **Matched-length linear control (`linear_L35`):** Add `linear_L35` (`walk_len=3.5` hard-coded for that method only) in Section 1.2 while asserting (and unit-testing) that the independent angle-offset reference and OOD reference remain at canonical `walk_len = DEFAULT_WALK_LEN` (`6.1`).
   - **Post-B-spline-projection init length & init hash:** Log both pre-projection `init_len_mean` and post-LSQ-projection `init_len_proj_mean`, plus a deterministic SHA-1 prefix (`init_hash`) of the generated init curves per shape/method so A2a (`arclen_weights=True`) and A2b (`arclen_weights=False`) verify identical init candidates.
   - **Random stratified OOD sampling:** Fixed-seed random sampling across distinct shapes (not alphabetical `ORDER BY`) + log round-0 pairwise `phi` RMS difference to guard against GP-prior pseudo-replication.
3. **Phase 2 upgrades (`run_phase2_pilot.py`):**
   - Add opt-in `--walk_len` (default `None` → keeps `max(DEFAULT_WALK_LEN, 1.2 * seg_budget)`).
   - Add a **25-shape panel-grid figure** (`phase2_holdout_panels_<kernel>_<solver>.png`, `AGENTS.md` white/`WHITE_INFERNO` style showing driven paths per method over each holdout shape's density heatmap) so the 25-shape run satisfies `evaluation-standard-holdout` (both figures and metrics).
4. **Report builder (`build_phase01_report.py`):**
   - Add `--mode local_gpu` reading `results/phase0_fewstep_local_gpu`, `results/phase1_init_sensitivity_local_gpu_arclen`, `results/phase1_init_sensitivity_local_gpu_legacy`, and `results/phase2_pilot_local_gpu` (reporting both `E_arclen` and `E_param` side by side for A2a vs A2b!).
5. **WP1 paired-statistics & figure builder (`phase01_multisolver/build_wp1_thesis_stats.py`):**
   - Opens all `transfer/15_12_26/unpacked/` SQLite DBs safely **read-only** via URI `file:<path>?mode=ro` (preserving `-wal`/`-shm` sidecars, or copying `.db` + sidecars together to a temporary scratch dir if WAL read-only requires `-shm` write permission — never `immutable=1`, never mutating `transfer/`), and logs exact row counts per DB.
   - Computes **median, IQR, bootstrap 95% CIs**, **effect sizes (median paired difference + 95% CI)**, and **paired per-`(shape, variant, seed)` Wilcoxon signed-rank p-values with Holm-Bonferroni correction** per benchmark family; logs `n_pairs` and counts any dropped unmatched keys.
   - Deduplicates `complete_ak.db`, prints `belief_rmse=N/A` in GT-mode tables, adds per-row `n_iters` and `path_len`, flags `tsp_fill` L40=L60, documents `gpgoal` peak-camping, consolidates 3D `lm3d_compare` + `active_sensing_3d`, and writes `wp1_thesis_stats.md` plus `AGENTS.md`-style figures (`fig2_known_stress.png`, `fig3_active_sensing.png`, `fig4_obstacles_2d3d.png`, `fig7_3d_curved_se3.png`).
6. **Tests & Peer Diff Gate:** Expand `test_phase01_multisolver.py` (inpaint auto-detection, `linear_L35` does not shrink reference `walk_len`, selection regret, Phase 2 panel helper), run full unittest suite, and run **`peer_cli.py review-diff --to claude`** BEFORE launching A1–A3.

### Step A1 — Phase 0.2 Local GPU Few-Step ODE Sweep (`~10 min`, RTX 2070 SUPER)
- Output: `results/phase0_fewstep_local_gpu/`
- `25 shapes × 16 cands`, `steps = 2 4 8 12 16 25 50 100`, `--models dit630 old500 unet630 selfsup` (`unet630` clearly labelled as ablation).

### Step A2 — Phase 1 Local GPU Re-Run + `arclen=False` Control (`~70–85 min` total, RTX 2070 SUPER)
- **A2a (`--arclen_weights`, ~55–65 min):** Output `results/phase1_init_sensitivity_local_gpu_arclen/`
  - `25 shapes × 20 cands`, `cfm_steps=16`, `unet_model=old500`, `iters_tsvec=150`, `iters_adam=300`, `iters_sun=300`, `ref_iters=250`, `iters_obs=200`, `ood_cases=25`, `ood_ref_iters=150`.
  - Methods: `dit630`, `old500`, `selfsup`, `linear` (`6.1`), `linear_L35` (`3.5`), `random_walk`.
  - All 3 sections (`static`, `obstacles`, `ood`) with the current approved code.
- **A2b (`arclen_weights=False` control, ~15 min):** Output `results/phase1_init_sensitivity_local_gpu_legacy/`
  - `--sections static`, `--solvers tsvec adam`, same 25 shapes × 20 cands, `arclen_weights=False`.
  - Reports both `E_arclen` and `E_param` for A2a and A2b side-by-side and verifies identical `init_hash` per shape/method!

### Step A3 — Phase 2 Local GPU Full 25-Shape Active Sensing (`~1.6 h`, RTX 2070 SUPER)
- Output: `results/phase2_pilot_local_gpu/`
- `n_shapes=25, n_variants=1` (explicitly labelled: variant 0 = density-sampled starts; `n=25` paired shapes per cell), `n_rounds=5`, `n_init=10`, `cfm_steps=16`, `seg_budget=4.0` (canonical `walk_len=6.1` preserved via default `None`, driven prefix scored via `select_arclen=True` + `_trim_batch_for_selection`), `unet_model=old500`, `solvers = tsvec adam sun`, `kernels = rbf ak`, plus 25-shape panel-grid figures.

### Step A4 — Final Consolidation & Claude Code `review-result`
- Run `build_phase01_report.py --mode local_gpu` and `build_wp1_thesis_stats.py`.
- Run `peer_cli.py review-result --to claude` on `results/phase01_local_gpu_report.md`, `results/wp1_thesis_stats/wp1_thesis_stats.md`, and the generated thesis figures, then report the final verified Thesis Data Package to the user!
