# Track E3b — review E3a, then implement the `unet2` training increment (Codex, workspace-write)

You are Codex (GPT, reasoning effort high). You are the author of the frozen design. You work in a **separate git
worktree** on branch `unet2`, which is your current directory. Nothing is committed yet: the E3a increment is in the
working tree, and new files are marked intent-to-add. `git diff` shows the whole increment.

## Status since your last run

- Your E3a run stopped at the usage limit after writing `thesis_architecture/flow_matching_cond_particles_unet2.py`.
  Claude Code completed the rest of E3a:
  - fixes in the model module: validation order in `forward_cfg_cached`, strict bool check for `early_cross`
  - the native branch in `flow_matching_cond_particles_start.py`
  - native dispatch, `cfg_mode` and `kv_storage` in `stageA_model_probes/sampler_variants.py`
  - `a3_latency.py --untrained`
  - tests: `test_unet2.py`, `test_unet2_cache.py`, `test_unet2_integration.py`, `test_legacy_sampler_regression.py`
- Antigravity reviewed E3a in two rounds and approved it after 12 test findings had been fixed (see
  `Kontext/2026-12-16_unet_dit_research/peer_outputs/E4_antigravity_diff_review_r*.md`).
- Test results:
  - CPU: `test_unet2` 11/11, `test_unet2_cache` 8/8, `test_unet2_integration` 3/3, legacy regression 3/3,
    `test_stageA_probes` 6/6
  - GPU, RTX 2070 SUPER (Turing, no BF16): C09 passes. FP16 cached/fused vs the uncached FP16 reference: max abs
    1.7e-3 at velocity scale 0.91.
- **P0a passed.** Untrained models, 16 samples, Euler NFE 16, CFG 2, 10 shapes, median of shape medians:

  | model | params | separate CFG |
  |---|---|---|
  | unet2 | 19.8 M | 144.9 ms |
  | Candidate A | 15.5 M | 140.8 ms |
  | DiT-6 | 20.4 M | 163.2 ms |
  | DiT-12 | 40.0 M | 301.7 ms |

  Ratio unet2/DiT-12 = 0.48.
- **P0b**, same setup, ms, expand / repeat storage:

  | model | separate | split | constant |
  |---|---|---|---|
  | unet2 | 152 / 150 | 87 / 86 | 84 / 83 |
  | Candidate A | 148 / 147 | 83 / 83 | 83 / 81 |
  | DiT-12 | 322 / 317 | 204 / 206 | 185 / 186 |
  | DiT-6 | 175 / 172 | 105 / 107 | 96 / 97 |

  The torch profiler records no CUDA kernels on this Windows install (no CUPTI), so kernel counts are unavailable.
- **Stage A dev screen** (trained dit630/unet630, 25 shapes): no sampler contrast beats Euler-16/CFG 2 after Holm
  correction. unet630 samples 1.7× slower than dit630 (511 vs 296 ms), with no quality gain (median E_arclen after
  P1: 0.127 vs 0.105). Both models use the particle condition (constant / permuted / all-ones-weight interventions: median ratios 1.7–3.5× on raw metrics, 1.23–1.63× after
  200 P1 iterations).

## Part 1 — review of the E3a diff (do this first)

Review `git diff` (model module, sampler branch, Stage A harness, latency script, four test files) against your v2
design and the binding addendum in `peer_outputs/E_claude_review_r2.md`. Look for:

- deviations from the frozen design
- wrong numerics in cached/fused CFG
- cache-lifetime holes
- legacy-behaviour changes
- tests that would pass vacuously

Write your findings to `Kontext/2026-12-16_unet_dit_research/peer_outputs/E3b_codex_e3a_review.md`, each with:

- severity (blocking / major / minor)
- file:line
- a concrete failure scenario

Fix the valid ones directly. Mark in the file which you fixed. Do not reorganise code that has no finding.

## Part 2 — implement E3b (training increment)

Specification:

- `peer_outputs/E2_codex_unet2_design_v2.md` §4.3–§4.6, §5.3 (I03 training part, I04–I12), §5.4 (T01–T07), and the
  P0c helper (§6.4)
- **binding overrides** from the addendum in `peer_outputs/E_claude_review_r2.md`:
  - **No exact-resume claim (replaces I10).** Keep the existing epoch-boundary resume. The emergency checkpoint stores
    the last *committed* state: parameters, optimizer, scaler, EMA and cursor after the last complete logical update.
    A `TerminateInterrupt` during accumulation or an optimizer step discards the unfinished update before saving. The
    metadata states that bitwise RNG continuation is not promised.
    - Test: interrupt during accumulation. The saved step count equals the number of completed updates, and the weights
      equal those after the last completed update.
  - **FP16 replay (v2 §4.3).** Replay the same logical batch with the same stochastic inputs at a reduced scale, and
    advance progress, EMA and snapshots only on success. Abort with diagnostics after at most 8 consecutive retries, or
    at once if the forward loss is already nonfinite. The diagnostics are: step, loss parts, scale, and the first
    nonfinite parameter or gradient.
    - Tests: a recoverable injected overflow, and a permanent nonfinite failure that aborts.
  - **I03 training part:**
    - pinned CFM input
    - first-point exclusion from the inpainted loss
    - correct start of the endpoint passed to the auxiliary loss
- confirmation set = `val_flat` (12 base shapes, zero overlap with dev), not LM `val`, which overlaps dev 24/24. I12
  asserts disjointness.

Scope:

1. **`thesis_architecture/flow_matching_runner_start.py`.**
   - Extend the existing `--backbone` option with `unet2` and add the architecture flags of v2 §4.3. Do not add a
     second selection mechanism. `D = 384` is required, with an explicit error message. The frozen pilot commands
     must pass argument parsing.
   - Runner options:
     - `--precision {fp32,fp16,bf16}`; reject `bf16` without native support
     - `--seed`
     - `--micro_batch` with correct loss weighting for partial batches and a single clip per update
     - `--max_updates`
     - `--eval_snapshots`, `--snapshot_dir`: immutable, outside rotation, step-aware keys
   - EMA 0.999, stored separately from the raw weights.
   - `run_str` contains `UNET2-m512-d3` and the ablation flags, so ablations never collide.
   - Checkpoint metadata contains only JSON primitives (`weights_only=True` loads).
   - Legacy `--backbone` paths keep their behaviour.
2. **Shared constructor/factory** `particle_model_factory.py` (v2 §4.4). The four independent constructor sites use
   it:
   - `model_zoo.py`: used by `visualize_checkpoint.py`
   - `exploration/apply_cfm_belief.py::CfmPlanner`: used by Stage A via `phase01_multisolver/model_registry.py`
   - `exploration/common/planner.py::ModelPlanner`: its checkpoint `nxi` also determines the spline basis
   - `test_ias_logo_pipeline.py::build_model_init()`

   Requirements:
   - strict loading, with the inpainting state preserved
   - I04 exercises each of the four sites independently
   - the registry and visualisation entry points are additional integration checks
3. **Registry manifest and `run_stageA_probes.py` deployment mode** (v2 §4.5): snapshots register under distinct
   names; reruns recognise finished rows.
4. **`p0_train_throughput.py`** (v2 §4.6/§6.4): updates/s and peak memory at equal physical microbatch, fp32 and fp16,
   for unet2, DiT-12, DiT-6 and the old U-Net.
5. **Tests**, pytest-free, `python file.py`:
   - `test_unet2_training.py`: T01–T05 on CPU. Write T06/T07 as GPU tests that skip without CUDA.
   - the I03 training part and I04–I09, I11, I12 in `test_unet2_integration.py`, plus the committed-state emergency
     test that replaces I10

   Keep every existing test green.

## Environment and rules

- Python: `C:/Users/Philipp/Documents/Uni/Master_Thesis/Master_thesis_ergodic_learning/.venv/Scripts/python.exe`.
  pytest is not installed.
- **CPU only:** prefix every Python call with `CUDA_VISIBLE_DEVICES=-1`, and redirect stdin from the null device.
  `CUDA_VISIBLE_DEVICES=""` does **not** hide the GPU on this Windows setup. Claude Code runs the GPU tests and P0c
  afterwards.
- `transfer/` and `thesis_architecture/checkpoints/` are directory junctions to the main checkout. **Read only: never
  write into them.** Put temporary checkpoints in temp directories. Tests clean up after themselves.
- No real training runs beyond the short test runs, no remote, cluster, ssh or network commands, no `git push`, no
  commits. Do not modify files outside the worktree.
- All code, comments, docstrings, CLI help, logs and plot labels in English. Project rules (`AGENTS.md`):
  - no pooling of particles, also not in auxiliary paths
  - zero-initialised attention output projections
  - `sbatch` only for jobs; do not edit `#SBATCH` job scripts beyond what the new flags need
- Reuse existing modules and helpers. Keep changes minimal outside the files in scope. Do not reformat unrelated code.

## Deliverable (your final message, also written to `peer_outputs/E3b_codex_impl_report.md`)

1. Part 1 findings, with a fixed / not fixed status for each.
2. The changed and new files, with a one-line purpose each.
3. Every test command you ran, with pass/fail counts.
4. Deviations from v2 and the addendum, with reasons, and any open issues.
5. The exact commands Claude Code should run next:
   - GPU tests T06/T07
   - P0c
   - a P1 pilot command per model (unet2, DiT-12, DiT-6, old U-Net) at an equal physical microbatch and update count
