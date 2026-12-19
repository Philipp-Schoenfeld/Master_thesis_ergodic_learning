# Track B (Codex, role: coding/testing) — Deep code audit of the U-Net and DiT flow-matching models

You are one of three agents (Claude Code = synthesis, Antigravity = literature, you = code audit).
**Read-only:** do not modify, create or delete repository files; do not start training or long jobs;
never run ssh/srun/sbatch. Short local Python checks (e.g. counting parameters, shape checks,
instantiating a model on CPU, < 2 min each) are fine. Answer as Markdown on stdout.

Repository root: the current working directory. Relevant files (all under `thesis_architecture/`):
- `flow_matching_cond_particles_start.py` — U-Net backbone (`ParticleCrossAttnFlowNetwork`), particle
  tokenizer, start embedding, CFM loss `compute_particle_cfm_loss`, sampler `generate_particle_trajectories`.
- `flow_matching_cond_particles_dit.py` — DiT backbone (`ParticleDiTFlowNetwork`), same interface.
- `flow_matching_runner_start.py` — training loop, augmentation (`augment_batch_torch`),
  particle sampling (`sample_particles`), dataset loading, CLI defaults.
- `ergodic_metric.py` — auxiliary ergodic loss (`ErgodicLoss`, Sinkhorn / Fourier, t-power ramp, unroll).
- `diffusion_cond_particles_start.py` — diffusion-objective variant.
- `flow_matching_particles_selfsupervised.py` (+ `flow_matching_runner_particles_selfsupervised.py`) —
  1-step self-supervised generator.
- Production configs: `run_job_start_unroll.bash`, `run_job_start_lm_dit_test.bash` (flags used for the
  `unet630` / `dit630` checkpoints: `--nxi 25 --D 384 --n_particles 256 --mini_batch 256 --lambda_erg 630
  --erg_metric sinkhorn --sinkhorn_blur 0.05 --erg_t_power 2 --target_cps --start_inpaint`, 180 epochs,
  lr 1e-4 AdamW wd 1e-4, cosine, bf16 autocast, grad-clip 1.0, p_drop 0.1, cfg 2.0).
- Prior analysis to verify (NOT to trust): `.collab/analysis_2026-12-15_learning_models_deep_dive.md`.
  Some of its claims are already outdated (e.g. the "inpaint overwrite bug" at start.py:467 looks fixed).

## Deliverables (use these headings)

1. **Verification table of the prior deep-dive's code claims**: claim | still true? | evidence (file:line) |
   real impact (high/medium/low/none) | comment. Be strict: e.g. is the unscaled-t sinusoidal embedding in
   the U-Net an actual *bug* or only a low-frequency (still learnable) encoding? Compute how many of the
   embedding channels actually vary over t in [0,1].
2. **New findings** the deep-dive missed. Look at least at:
   - architecture: U-Net down/upsampling on 25 tokens (stride-2 conv 25->13->7, linear interpolation back),
     where parameters sit (count per module, run it), non-zero-init cross-attn / FlowHead, GroupNorm
     groups, post-activation residual, attention without zero-init in the U-Net; DiT: cross-attn not gated
     by adaLN, no QK-norm, fixed sin-cos pos-emb, x_embedder conv;
   - conditioning: Gaussian Fourier feature scale 1.0 on (x,y) in [0,1] (how many cycles across the domain
     does that give? is that too low-frequency to localise narrow peaks?), `mu` as 1 of 193 input channels,
     uniform-over-support particle sampling, start embedding frequencies, CFG null token
     (does the null branch still see the start point? is that intended?), what the model sees about
     density *normalisation*;
   - training: augmentation clamps trajectory control points and particles to [0,1] after rotation/scale
     (non-rigid distortion; particles piling up on the border; mu not updated) — quantify how often this
     triggers with the production ranges; noise_std added to targets; time sampling; no EMA; bf16 autocast
     around Sinkhorn/ergodic loss; loss weighting (630 x Sinkhorn vs CFM MSE magnitude, t^2 ramp);
     ergodic loss computed on x1_hat with inpainted start; uniform-in-parameter weights in the ergodic loss
     (`ergodic_metric.py`) vs arc-length weighting;
   - sampler: CFG applied at every step, Euler only, t grid, recomputation of particle tokens / KV each
     step (cost), obstacle repulsion evaluated on x instead of x1_hat, guidance scaling.
   - anything that makes U-Net vs DiT comparisons unfair (different defaults, param counts, embeddings).
3. **Ranked improvement list**, each with: change | file:line | expected effect | needs retraining? |
   LOC estimate | risk | how to test it cheaply. Separate "bug fixes", "zero-retrain inference changes",
   "retrain-required changes".
4. **Local experiment plan** for one RTX 2070 SUPER (8 GB, ~2x slower than an RTX 3090): which ablations are
   feasible (estimate wall-clock per 180-epoch run of each backbone if you can derive it from the code/
   configs/logs such as `thesis_architecture/dit630-*.out`), which need reduced epochs/copies, and what a
   statistically sound comparison would need (seeds, holdout split, metrics: CFM val loss is NOT enough;
   use the existing evaluation, e.g. Phase 0 few-step script
   `thesis_architecture/evaluation_full_matrix/phase01_multisolver/run_phase0_fewstep.py`).

Be concrete and cite file:line for every claim. Aim for ~3000–5000 words.
