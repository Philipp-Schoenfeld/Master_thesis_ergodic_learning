# Resume Checkpoint: Local GPU Evaluation (Part A — Thesis Data Basis)

- **Created:** 2026-12-15 23:42 (+01:00)
- **Last Updated:** 2026-12-16 00:26 (+01:00) — **Steps A0, A1, A2a, AND A2b COMPLETED & VERIFIED (exit 0); A3 cleanly stopped; PC safe to shut down.**
- **Canonical Plan (Claude Code `APPROVE`):** `.collab/plan_2026-12-15_local_gpu_eval.md`
  - Plan Round 2 verdict: `.collab/log/20261215-225746-370_plan_claude.json` (`APPROVE`)
  - Step A0 Code Diff Round 2 verdict: `.collab/log/20261215-230620-492_diff_claude.json` (`APPROVE`, 0 findings)
- **User Directive (2026-12-15 23:42):** Run **through Step A2a only** tonight, start **nothing new** after A2a, then shut down PC and resume tomorrow from **Step A2b → A3 → A4** with zero information loss.


> **⚠️ UPDATE 2026-12-16 ~11:00 (Claude Code) — A4 MUST WAIT for the Phase 0/1 reruns.**
> The stop-hook diff review (`.collab/log/20261216-101720-424_diff_antigravity.md`) found that the
> Phase 1.2/1.4 reference optimum was not converged: `tsvec` at beta=1 diffuses back up. A check on
> 4 holdout shapes showed that `tsvec` from ray starts is not a usable reference at any beta. Reference
> values at 250 / 1000 iterations:
>
> | Reference solver | E_arclen |
> |---|---|
> | `tsvec` b1@250 | 0.65-1.82 |
> | `tsvec` b100@600 | 0.48-0.80, non-monotone |
> | `adam` b100@1000 | 0.03-0.11 |
>
> Code changes:
> - `run_phase1_init_sensitivity.py` now uses `REF_SOLVER="adam"`, `REF_BETA=100`, `--ref_iters`/`--ood_ref_iters` 1000.
> - `run_phase0_fewstep.py` now uses paired per-shape seeds and a CUDA sync before timing.
>
> A background job in Claude's session waits for A3 (PID 13376) to exit and then regenerates, sequentially on the GPU:
> - `phase0_fewstep_local_gpu`
> - `phase1_init_sensitivity_local_gpu_arclen`
> - `phase1_init_sensitivity_local_gpu_legacy`
>
> Logs: `results/logs_local/*_rerun.log`. Expected duration ~1.5 h after A3. The last log line is "All reruns done" in
> Claude's task output; `phase1_legacy_rerun.log` finishing means the chain is done.
> Only then: `build_phase01_report.py --mode local_gpu` (default mode is now `local_gpu`; `all` builds every report).
> Numbers in §3 below are from the OLD reference and are superseded for the `>2xRef` columns and all 1.4 OOD gaps.
> Also new: `_progress/` is gitignored, and `run_local_phase012.sh` / `run_job_phase2_pilot.bash` pass `--resume`.

---

## 1. Settled Constraints & Environment

- **Execution Location:** Local workstation **NVIDIA GeForce RTX 2070 SUPER** (8 GB VRAM). Do **not** run any cluster (`ssh`/`srun`/`sbatch`) commands without explicit user confirmation.
- **CUDA Python (for all eval / report scripts):**
  `c:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning\.venv\Scripts\python.exe`
  (`torch 2.5.1+cu121`, `cuda: True`, `geomloss` installed).
- **Peer CLI Python (for Claude Code reviews):**
  `C:/Users/Philipp/AppData/Local/Python/pythoncore-3.14-64/python.exe C:/Users/Philipp/Documents/Uni/Master_Thesis/AI_coding_setup/bin/peer_cli.py`
- **Primary U-Net Decision (Settled):** `old500` is the primary U-Net (`best_models.json`); `unet630` is included **only** as a labelled ablation in Phase 0.2 and in WP1 transfer DBs. Do not reopen this choice.
- **Sequential GPU Rule:** Never run two GPU jobs simultaneously on the RTX 2070 SUPER.
- **Language Rule (`AGENTS.md`):** Reply to the user in German; keep all code, comments, plots, tables, and `.collab/` docs in English.

---

## 2. Status Snapshot

| Step | Scope | Status | Output Directory / Key Artifacts |
|---|---|---|---|
| **A0** | Code fixes (`start_inpaint`, `linear_L35`, `selection_regret`, `init_hash`, OOD stratification, Phase 2 panels, `--mode local_gpu` report builder, WAL-safe Holm-Bonferroni WP1 stats) + `15/15` unit tests + WP1 Figs. 2/3/4/7 | **DONE & `APPROVE`d** | `thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/wp1_thesis_stats/` (`wp1_thesis_stats.md`, `wp1_paired_wilcoxon.csv`, `fig2_known_stress.png`, `fig3_active_sensing.png`, `fig4_obstacles_3d.png`, `fig7_3d_curved_se3.png`) |
| **A1** | Phase 0.2 Few-Step ODE Sweep (`25 shapes x 16 cands`, `dit630`, `old500`, `unet630`, `selfsup`, GPU) | **DONE** (13m 38s, exit 0) | `thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase0_fewstep_local_gpu/` (`fewstep_summary.md`, `fewstep_sweep.csv`, PNGs) |
| **A2a** | Phase 1 Arclen (`static` 25 shapes + `obstacles` + `ood` 25/round, `tsvec/adam/sun`, `--arclen_weights`, GPU) | **DONE & VERIFIED** (51m 16s, exit 0, 10 files written) | `thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase1_init_sensitivity_local_gpu_arclen/` (`phase1_static_summary.md`, `phase1_obstacles_summary.md`, `phase1_ood_summary.md`, `static_final.csv`, `static_traces.csv`, `metric_integrity_within_shape.csv`, `hard_obstacles.csv`, `debt_density_ood.csv`, `phase1_multisolver_convergence.png`, `phase1_hard_obstacles.png`) |
| **A2b** | Phase 1 Legacy Control (`static` 25 shapes, `arclen_weights=False`, `tsvec/adam`, GPU) | **DONE & VERIFIED** (7m 21s, exit 0, 5 files written) | `thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase1_init_sensitivity_local_gpu_legacy/` (`phase1_static_summary.md`, `static_final.csv`, `static_traces.csv`, `metric_integrity_within_shape.csv`, `phase1_multisolver_convergence.png`) |
| **A3** | Phase 2 Full Holdout Active Sensing (`25 shapes x 1 var`, `seg_budget=4.0`, `walk_len=6.1`, `cfm_steps=16`, `tsvec/adam/sun`, `rbf/ak`, GPU, ~1.5 h) | **PENDING (Resume tomorrow)** | `thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase2_pilot_local_gpu/` (+ 25-shape `phase2_holdout_panels_<kernel>_<solver>.png`) |
| **A4** | Build consolidated report (`--mode local_gpu`), verify `init_hash` parity between A2a & A2b, and run mandatory Claude Code `review-result` (max 2 rounds) | **PENDING (Resume tomorrow)** | `thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase01_local_gpu_final_report.md` |

---

## 3. Verified A2a & A2b Results Snapshot (2026-12-16 00:21)

All 10 artifacts in `results/phase1_init_sensitivity_local_gpu_arclen/` and all 5 artifacts in `results/phase1_init_sensitivity_local_gpu_legacy/` were written cleanly with exit code 0:
- **1.1 Metric Integrity (25 shapes x 20 cands):** `E_param` vs `E_arclen` within-shape Spearman `rho = 0.2156` (`dit630`), `0.2522` (`old500`), `0.0316` (`selfsup`), with selection regrets `0.46–1.17` raw (4–11x ratio divergence after `adam`/`tsvec` arclen refinement).
- **1.2 Static Init-Sensitivity (A2a `arclen_weights=True`, 25 shapes x 20 cands, RTX 2070 SUPER):**
  - `tsvec(arclen)`: `linear` `2.5488` (`60% >2xRef`), `linear_L35` `2.9583` (`72%`), `random_walk` `3.0710` (`72%`) vs `dit630` **`1.0157`** (`8%`), `old500` **`1.0967`** (`4%`), `selfsup` **`0.7844`** (`0%`, `551.7 ms` vs `503.8 ms` for `linear`).
  - `adam(arclen)`: `linear` `0.7655`, `linear_L35` `0.8274`, `random_walk` `0.6771` vs `dit630` **`0.1175`**, `selfsup` **`0.1343`** (`898 ms` vs `861 ms`), `old500` **`0.1472`**.
  - `sun(native LQR)`: `linear` `9.2692` (`96%`), `linear_L35` `12.7768` (`100%`), `random_walk` `13.7547` (`100%`) vs `dit630` **`1.3039`** (`16%`, `H=0.2759`), `old500` **`1.7275`** (`24%`), `selfsup` **`3.0656`** (`48%`).
- **1.2b Legacy Control (A2b `arclen_weights=False`, 7m 21s, exit 0):**
  - Exact raw init parity with A2a (`raw:dit630`, `raw:old500`, `raw:selfsup` match to 4 decimals).
  - Learned priors still beat all 3 baselines on BOTH `E_param` and `E_arclen` and Hellinger: e.g., `adam(legacy)` `E_param`: `dit630` **`0.0657`** / `selfsup` **`0.0709`** / `old500` **`0.1145`** vs `linear` `0.8961` / `linear_L35` `0.9645` (**13.6x** better!), while `E_arclen` stalls at `1.0894` (`E_arc/E_par ~ 15x`) until `arclen_weights=True` brings it down 9.3x to `0.1175`.
- **1.3 Obstacles (200 iters):** `narrow_gate` (`dit630`/`old500`: 95–100% feasible, `E_arc = 1.37` Adam / `3.09–3.17` TSVEC vs `linear` `69.5/78.8`); `diagonal_barrier` (Adam: `dit630` 95% `4.93`, `old500` 100% `7.09` vs `linear` `43.39`); `u_trap` (honest failure mode: learned priors + soft polish `0%` strict feasible vs `linear_L35` `90–95%` feasible at `E_arc = 59.5–67.9`).
- **1.4 Stratified OOD (`debt_density`, 25/round):** `r0_pairwise_rms = 0.0000` (confirms GP-prior pseudo-replication in Round 0); monotonic OOD drift through Rounds 1–4 (`dit630` beats ref in Rounds 1–3 on Hellinger and crosses over to positive `Ea` gap only in Round 4 `+0.9853 [+0.45, +1.57]`; `old500`/`selfsup` degrade by Round 3–4).

*(No compute processes are running — safe to shut down and start directly with **Step A3** tomorrow!)*

---

## 4. Exact Resume Commands for Tomorrow (Run Sequentially in Repo Root)

Working directory: `c:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning`

*(Note: Avoid PowerShell `Tee-Object` pipes — run `.venv\Scripts\python.exe -u` directly with `$env:PYTHONFAULTHANDLER='1'` so stdout/stderr stay unbuffered and reliable.)*

### Step A3 — Phase 2 Full 25-Shape Holdout Active Sensing (~1.5 h on RTX 2070 SUPER)

```powershell
$env:PYTHONFAULTHANDLER='1'
.venv\Scripts\python.exe -u thesis_architecture\evaluation_full_matrix\phase01_multisolver\run_phase2_pilot.py `
  --n_shapes 25 --n_variants 1 --n_rounds 5 --n_init 10 --cfm_steps 16 `
  --seg_budget 4.0 --unet_model old500 `
  --solvers tsvec adam sun --iters_tsvec 40 --iters_adam 100 --iters_sun 60 `
  --kernels rbf ak --device cuda `
  --out_dir thesis_architecture\evaluation_full_matrix\phase01_multisolver\results\phase2_pilot_local_gpu
```

### Step A4 — Build Final Report + Mandatory Claude Code `review-result`

```powershell
# 1. Generate consolidated report (checks init_hash parity between A2a and A2b)
.venv\Scripts\python.exe thesis_architecture\evaluation_full_matrix\phase01_multisolver\build_phase01_report.py --mode local_gpu

# 2. Mandatory peer result review by Claude Code (max 2 rounds)
C:/Users/Philipp/AppData/Local/Python/pythoncore-3.14-64/python.exe `
  C:/Users/Philipp/Documents/Uni/Master_Thesis/AI_coding_setup/bin/peer_cli.py review-result --to claude `
  --file thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase01_local_gpu_final_report.md `
  --artifact thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/wp1_thesis_stats/wp1_thesis_stats.md `
  --artifact thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase1_init_sensitivity_local_gpu_arclen/phase1_multisolver_convergence.png `
  --artifact thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase1_init_sensitivity_local_gpu_arclen/phase1_hard_obstacles.png `
  --artifact thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase2_pilot_local_gpu/phase2_holdout_panels_rbf_tsvec.png `
  --artifact thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/wp1_thesis_stats/fig2_known_stress.png `
  --artifact thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/wp1_thesis_stats/fig3_active_sensing.png `
  --artifact thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/wp1_thesis_stats/fig4_obstacles_3d.png `
  --artifact thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/wp1_thesis_stats/fig7_3d_curved_se3.png
```

---

## 5. Notes for Tomorrow's Session

- **Optional background services after reboot:**
  - `agy remote-control serve` is registered in `HKCU:\Software\Microsoft\Windows\CurrentVersion\Run` (`AntigravityCliDaemon`), so it should start automatically at Windows login.
  - If you want the AI coding relay dashboard (`http://127.0.0.1:8765`), restart `relay_cli.py start --port 8765 --no-browser`.
- **Verification checklist for A4:**
  - Verify `init_hash` parity between A2a (`arclen`) and A2b (`legacy`) static CSVs.
  - Verify no pre-fix `model_zoo.generate` artifact is cited in the thesis summary (all fresh outputs from A1–A3 supersede pre-fix artifacts).
  - Address any valid Round-1 findings from Claude Code's `review-result` (max 2 rounds) and report the peer verdict in one line to the user.
- **How to resume tomorrow in 1 prompt:**
  Tell Antigravity (or Claude Code): `"Lies .collab/resume_2026-12-16_local_gpu_eval.md und führe ab Schritt A3 fort (A3 → A4 + Claude review-result)."`
