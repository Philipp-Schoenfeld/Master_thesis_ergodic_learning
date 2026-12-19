# Track E (Codex, role: architecture design, high effort) — U-Net v2 for the particle-conditioned CFM planner

You are the lead designer for a redesigned 1D U-Net backbone ("unet2"). Claude Code (synthesis, experiments)
and Antigravity (literature) will review your design; after convergence you will implement it in a separate
git worktree. **This phase is read-only:** do not modify, create or delete repository files, do not start
training, never run ssh/srun/sbatch. Short local CPU checks (< 2 min each: instantiate models, count
parameters, count MACs, time a CPU forward) are welcome; **do not use the GPU** (a long experiment is running
on it; set `CUDA_VISIBLE_DEVICES=""`). Use the repo venv: `.venv/Scripts/python`. Answer as Markdown on stdout.

## Why

The thesis trains a conditional flow-matching (CFM) generator of 25 B-spline control points (2D) conditioned on
256 weighted particles (x, y, mu) sampled from a target density, plus a hard start point. The generator is a
warm start for an ergodic-coverage trajectory solver. Two backbones exist and were trained with the same recipe:

| | `unet630` (current U-Net) | `dit630` (DiT-S) |
|---|---|---|
| file | `thesis_architecture/flow_matching_cond_particles_start.py` (`ParticleCrossAttnFlowNetwork`, `UNetBackboneParticles`) | `thesis_architecture/flow_matching_cond_particles_dit.py` (`ParticleDiTFlowNetwork`) |
| params | 87.5 M | 40.0 M |
| 16 candidates x 16 Euler steps, CFG 2 (cached sampler, RTX 2070 SUPER, fp32) | ~450-500 ms | ~290 ms |
| quality | not clearly better than the DiT | — |

The user wants a U-Net that is genuinely state of the art for this setting: **faster than the DiT at equal or
better quality**, small-data robust (2,272 training densities, 6,816 trajectories, ~3 starts each), and a fair,
well-motivated architecture for the thesis' methods chapter.

## Read first

- `Kontext/2026-12-16_unet_dit_research/01_synthese.md` — joint 3-agent analysis (sections 0, 1, 3.1-3.4, 4.2,
  5 Stufe B). Your own earlier audit is `peer_outputs/B_codex_code_audit.md`; the literature survey is
  `peer_outputs/A_antigravity_literature.md`.
- Code: `thesis_architecture/flow_matching_cond_particles_start.py` (U-Net, tokenizer, start embedding, CFM loss
  `compute_particle_cfm_loss`, production sampler `generate_particle_trajectories`),
  `thesis_architecture/flow_matching_cond_particles_dit.py`, `thesis_architecture/flow_matching_runner_start.py`
  (training loop, `--backbone`, checkpoint metadata `_backbone_meta`), loaders
  `thesis_architecture/exploration/apply_cfm_belief.py` (~line 200-240) and `thesis_architecture/model_zoo.py`
  (~line 60-90), the experimental cached sampler
  `thesis_architecture/evaluation_full_matrix/stageA_model_probes/sampler_variants.py`.

## Measured facts to build on (from the synthesis; verify if in doubt)

- A1: 60 % of U-Net parameters (52.5 M: bot1, bot2, self_attn, bot_cross_attn) work on only 7 tokens; with enc3
  (13 -> 7) 75 %. Widths 384/768/1536 at L = 25/13/7.
- A2: the bottleneck projects all 256 particles to 1536 channels for K/V: ~1.96 G MACs per sample and forward,
  more than all 12 DiT blocks' K/V together (0.9 G). Particle tokens and K/V are recomputed every step, every
  candidate and for both CFG branches although they do not depend on x_t or t (S1).
- A3: unscaled sinusoidal time (only 15/192 frequencies rotate > 0.5 rad over t in [0,1]; DiT uses 1000 t),
  cross-attention output and FlowHead not zero-initialised, SiLU after the residual add (no identity path),
  GroupNorm(8) mixes positions.
- A4: `F.interpolate(align_corners=False)` 7 -> 13 -> 25 is misaligned with the stride-2 grid by up to 0.23
  coarse positions.
- K1: particle Fourier features sigma = 1 are very low-frequency (mean 0.8 periods per axis); the start uses up
  to 64. K2/K3: uniform particle sampling misses small peaks; mixtures need importance weights.
- Stage A (running now): RK2 integrators at equal NFE are *worse* than Euler for both trained models and farther
  from a Heun-256 reference; the learned velocity field seems to vary strongly in t. Models clearly use mu
  (constant/permuted mu worsens raw coverage 2-4x). After 200 solver iterations most sampler differences vanish.
- Control point 0 is inpainted with the start during training and sampling (`start_inpaint`); the loss excludes it.
  The `Conv1d(k=3)` input couples c0 and c1 (initial tangent) — keep that property.

## Hard constraints

1. **Interface:** `model(x, t, particles, cond_drop_mask=None, start=None) -> (v, lambda0_or_None)`, x (B, nxi, nd),
   t (B,) in [0,1], particles (B, N, 3); attributes `start_inpaint`, `null_particle_token` semantics for CFG
   (masked cloud = learned null token). **Stage A harness:** `stageA_model_probes/sampler_variants.py`
   (`build_cache` ~l. 89-111, `cached_velocity` / `_unet_forward` ~l. 146-176) dispatches to
   architecture-specific cached forwards and reaches into the old U-Net's blocks; it must dispatch through the
   new cache API *before* the legacy architecture detection, with a smoke test comparing its cached Euler output
   against the production sampler (same initial noise, same CFG settings). Must work for nxi = 25 (production) and other odd/even nxi, nd = 2
   (3D is a later port; do not block nd = 3).
2. **Conditioning cache built into the model:** expose e.g. `encode_condition(particles, cond_drop_mask)` and
   `forward_cached(x, t, start, cond)` so particle encoding and all K/V projections happen once per plan; the
   production sampler `generate_particle_trajectories` should use it when available, with **bit-for-bit (up to
   float reordering) identical results for old checkpoints** (old models do not have the API).
3. **No global average pooling of particles anywhere** (project rule, `CLAUDE.md`/`AGENTS.md`), also not in
   auxiliary paths (e.g. a mean-pooled vector into adaLN or appended to every token). If a global summary is
   wanted, use a learned attention-based aggregation (e.g. a few learned query tokens cross-attending to the
   particles, Perceiver/PMA-style) and keep token-level cross-attention as the main conditioning path.
4. **Zero-init** for every newly added residual branch / attention output projection (adaLN-Zero / FiLM-Zero),
   so the network starts as a stable convolutional model.
5. **Old checkpoints load unchanged** (`unet630`, `dit630`, older U-Net runs). New backbone is selected by
   `--backbone unet2` and stored in checkpoint metadata; all loaders must recognise it.
6. Training must fit the current recipe on an 8 GB RTX 2070 SUPER for local pilots (bf16 autocast, batch 256 or a
   documented smaller batch); production training will run on the cluster (24-48 GB GPUs).
7. **Keep the comparison attributable:** the main unet2 variant changes the architecture only; training recipe,
   data, loss and sampler settings stay identical to `unet630`/`dit630`. Optional extras (multi-scale particle RFF,
   global density summary, etc.) go behind flags that default to off, so they can be ablated separately.

## Deliverables (use these headings)

1. **Critique of the current U-Net** — concrete, with file:line, beyond what the synthesis already lists
   (e.g. where the time goes at B = 32, which blocks are redundant at L = 7).
2. **Candidate designs (2-3)** — e.g. (a) a Diffusion-Policy-style ConditionalUnet1D (Chi et al. 2023) with FiLM
   on every residual block plus cross-attention at selected resolutions; (b) a U-ViT / hourglass hybrid
   (conv stem + transformer blocks with long skips, adaLN-Zero); (c) anything you consider stronger. For each:
   architecture diagram (text), widths/depths/resolutions for nxi = 25 (how odd lengths are handled — padding,
   stride, upsampling), conditioning paths (t, start, particles), parameter count, MACs per forward at B = 32
   with and without the conditioning cache, expected latency relative to `dit630`, risks. Ground claims in the
   literature (Chi et al. 2023 Diffusion Policy; Carvalho et al. MPD; Peebles & Xie DiT; Hoogeboom et al.
   simple diffusion / U-ViT (Bao et al.); Dasari et al. 2024; Ze et al. DP3; ABPolicy (Yang et al. 2026)) and
   say where evidence is weak.
3. **Recommendation** — one design with a target budget (parameters around or below 40 M, latency below
   `dit630`), and the ablation flags you would expose.
4. **Implementation plan, file by file** — new module(s), runner flags and metadata, loaders, production sampler
   integration (cache API), Stage A sampler compatibility, keeping old checkpoints working.
5. **Test plan** — unit tests that must pass before any training: shape tests for several nxi, zero-init means
   the attention/residual branches contribute exactly 0 at init, cache API equivalence (`forward` vs
   `encode_condition` + `forward_cached`, cond and null branch), production sampler equivalence for old
   checkpoints, CFG null-branch semantics, start inpainting, bf16 forward/backward, gradient flow to every
   parameter, parameter count and MAC budget assertions, a tiny overfit test (one batch, loss decreases).
6. **Training and evaluation protocol** — (i) local pilot on the RTX 2070 SUPER: equal number of optimizer
   updates for unet2, `dit` and the old `unet` (same recipe, same seed), feasible in a few hours; (ii) the
   full-budget comparison (180 epochs, 2-3 seeds) to be run on the cluster later; (iii) metrics: latency
   (sampling 16 candidates x 16 NFE with CFG), E_arclen raw and after P1 refinement (the Stage A harness
   `stageA_model_probes/run_stageA_probes.py` can be reused once the model registry knows the checkpoint),
   parameter count.
7. **Risks and open questions** for Claude Code / Antigravity.

Be concrete and quantitative. Prefer a design you would bet on over a list of everything possible.
