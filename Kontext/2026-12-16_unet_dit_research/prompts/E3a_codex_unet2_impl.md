# Track E3a — implement the `unet2` inference path (Codex, workspace-write)

You are Codex (GPT, reasoning effort high). You work in a **separate git worktree** on branch `unet2`. That worktree is
your current directory. Implement the first increment of the frozen design.

## Specification

- `Kontext/2026-12-16_unet_dit_research/peer_outputs/E2_codex_unet2_design_v2.md` — the frozen design (yours).
- `Kontext/2026-12-16_unet_dit_research/peer_outputs/E_claude_review_r2.md` — verification. It splits the work into
  E3a and E3b. Its **addendum is binding**: explicit P0 preset, cache owner token with a generation counter, `old500`
  as start-conditioned without inpainting. The training points of the addendum belong to E3b.
- `Kontext/2026-12-16_unet_dit_research/peer_outputs/E_antigravity_review_r2.md` — Antigravity's verification. Treat any
  blocking/major finding there as binding unless it contradicts the binding decisions in
  `prompts/E2_codex_unet2_revision.md`. If so, note it in your report.

## Scope of E3a (only this, nothing from E3b)

1. `thesis_architecture/flow_matching_cond_particles_unet2.py` (new), exactly as specified in v2 §2 and §3:
   - shifted-neighbour temporal convolution, `R(d,h)`, `X(d)`, `T(C)` with `(1 + g)` gates, aligned down/up sampling,
     positions at both levels, adaptive head
   - Candidate A via `mid_type="conv"`
   - `UNet2Condition`, `encode_condition`, `forward_cached`, `forward_cfg_cached` (modes `separate`, `split`,
     `constant`), `forward`
   - an owner token in the condition (model identity plus a generation counter, incremented on `load_state_dict` and on
     device/dtype changes, and available for explicit invalidation); foreign or stale conditions are rejected
   - the `start_inpaint_flag` convention with the parameter-device hook
   - re-export of `generate_particle_trajectories`
   - a small helper `unet2_kwargs(ckpt_or_args)` that resolves the architecture metadata; E3b's runner and loaders will
     use it
2. `thesis_architecture/flow_matching_cond_particles_start.py`: the native-cache branch in
   `generate_particle_trajectories` right after the diffusion dispatch and before legacy particle expansion (v2 §4.2,
   default CFG mode `separate`, optional `cfg_mode` keyword). The legacy body stays byte-for-byte unchanged in behaviour
   and operation order. Do **not** touch `compute_particle_cfm_loss` in E3a.
3. `thesis_architecture/evaluation_full_matrix/stageA_model_probes/sampler_variants.py`: native dispatch before
   `is_unet()`/`is_dit()` in `build_cache` and `cached_velocity`, plus `cfg_mode={separate,split,constant}` in `sample()`
   (default `separate`), including the fused modes for the DiT through the existing cached DiT adapter.
   - The existing behaviour for dit630/unet630 must stay identical in `separate` mode.
   - This file is used by a running experiment on the main checkout. You edit the copy in your worktree only.
4. `thesis_architecture/evaluation_full_matrix/stageA_model_probes/a3_latency.py`:
   - `--untrained --models unet2 unet2_conv dit12 dit6`, built from the real constructors with an explicit matched
     preset, never the runner defaults (those are `D = 256` and `start_inpaint = False`). The preset:
     - nxi 25, nd 2, D 384, 256 particles, `start_inpaint = True`
     - DiT: 6 heads, MLP ratio 4, depth 12 or 6
     - unet2: `mid_dim` 512, depth 3; Candidate A: depth 4

     Assert the preset and write it into the JSON before timing.
   - `--cfg_modes`, `--kv_storage expand|repeat`, `--warmup`, `--repeats`, `--interleave`, `--profile_kernels`
     (torch.profiler: CUDA kernel count, cumulative kernel time, copy kernels, SDPA backend)
   - export of the raw repetitions
   - the existing checkpoint-based mode keeps working
5. Tests, pytest-free (`python file.py` with plain asserts, like `stageA_model_probes/test_stageA_probes.py`), in
   `thesis_architecture/`:
   - `test_unet2.py`: U01–U12
   - `test_unet2_cache.py`: C01–C08, where C07 includes two same-shaped models with different weights and a cache
    built before `load_state_dict`; C09 is GPU and is only written, not run
   - `test_unet2_integration.py --inference_only`: I01, I02, I03 (sampling part)
   - `test_legacy_sampler_regression.py`: bitwise legacy regression (v2 §5.3 end). Use a frozen copy of the pre-change
     sampler, taken from `git show HEAD:thesis_architecture/flow_matching_cond_particles_start.py`, on the same CPU
     backend with `torch.equal`. Cover:
     - unet630 and dit630
     - old500: start-conditioned without inpainting; its production sampler with a supplied start
     - a synthetic non-inpainting model
     - diffusion dispatch

## Environment and rules

- Python: `C:/Users/Philipp/Documents/Uni/Master_Thesis/Master_thesis_ergodic_learning/.venv/Scripts/python.exe`.
  pytest is not installed.
- `transfer/` and `thesis_architecture/checkpoints/` in your worktree are directory junctions to the main checkout
  (databases, dit630/unet630/old500 checkpoints). **Read only: never write into them.** Write temporary files only to
  temp directories.
- **CPU only.** Set `CUDA_VISIBLE_DEVICES=""` for every Python call. The GPU is busy with another experiment, and GPU
  tests are run later by Claude Code.
- No training, no remote, cluster, ssh or network commands, no `git push`. Do not modify files outside your worktree.
  Commit nothing; Claude Code reviews the diff first.
- All code, comments, docstrings, CLI help, logs and plot labels in English. Follow the project rules in
  `AGENTS.md`: no pooling of particles, zero-initialised attention output projections.
- Reuse existing modules (`TimestepEmbedder`, `StartEmbedding`, `ParticleTokenizer`, …) instead of copying them.
- Keep changes minimal outside the new module. Do not reformat unrelated code.

## Deliverable (your final message)

1. The list of changed and new files, with a one-line purpose each.
2. Every test command you ran, with its result: pass/fail counts, and the maximum errors for the equivalence tests.
3. The realised parameter counts (unet2, Candidate A) and the MAC counter output.
4. Deviations from v2, with reasons, and any open issues.
5. The exact P0a and P0b commands that Claude Code should run on the GPU.
