# Track A (Antigravity, role: research) — State-of-the-art survey for the thesis' U-Net and DiT trajectory models

You are one of three agents (Claude Code = synthesis/planning, Codex = code audit, you = literature).
Read-only task: do NOT edit any repository file. Write your answer as Markdown to stdout.
Use web search extensively. Every claim about a paper must carry a verifiable reference
(title, first author, venue/year, arXiv id or URL). If you are not sure a paper exists or what it
reports, say so explicitly ("unverified") instead of guessing. Prefer primary sources.
Distinguish clearly between (a) what a paper reports and (b) your extrapolation to this project.

## The project in 10 lines
- Master thesis: a conditional generative model outputs **B-spline control points** (nxi=25, 2D; also a
  3D/SE(3) variant) of a trajectory that **ergodically covers a target density**. It is used as a
  **warm start** for a downstream SVGD/Adam-based ergodic trajectory optimizer (TSVEC-like) and inside
  an active-sensing loop (belief map changes every round, the model replans from the current position).
- Conditioning: the density is given as **N=256 particles (x, y, mu)** (uniform over the support, mu =
  density value as a feature), plus a **start point** p0 (control point 0 is inpainted/held fixed).
- Training data: ~775 densities (GMMs, letters, analytic shapes; several start points per density),
  ground truth from an SVGD ergodic solver; heavy geometric augmentation; 180 epochs.
- Objective: conditional flow matching (linear path, x0 ~ N(0,I), independent coupling, uniform t)
  **plus an auxiliary ergodic loss** on the one-step endpoint estimate x1_hat = x_t + (1-t) v
  (Sinkhorn divergence between the rendered B-spline curve and the particles, weight 630, ramped by t^2).
  CFG with p_drop=0.1 and weight 2.0; Euler sampling (16-100 steps).
- Two backbones (see attached code):
  1. **1D U-Net** (`flow_matching_cond_particles_start.py`, 87.5M params): Conv1d k=3 ResBlocks with
     FiLM(t + start), 3 levels (25->13->7 tokens, widths 384/768/1536), self-attn + cross-attn to particle
     tokens in bottleneck and 2 decoder levels; sinusoidal time embedding fed with **unscaled t in [0,1]**.
  2. **DiT** (`flow_matching_cond_particles_dit.py`, 40M params): DiT-S (12 blocks, D=384, 6 heads),
     adaLN-Zero on c = t_emb(1000 t) + start_emb, PixArt-style cross-attn to particle tokens each block.
  - Particle tokenizer: pointwise MLP on Gaussian Fourier features of (x,y) (scale 1.0) concatenated with mu;
    no interaction between particles before cross-attention.
- Empirics so far (details in attached reports): DiT is ~2x faster and better in few-step sampling and
  in the active-sensing loop; the U-Net is slightly better on known-target static benchmarks; a
  1-step self-supervised generator (directly minimises an ergodic energy, no ODE) is surprisingly
  competitive after solver refinement but has collapsed diversity and does not respect the start point;
  there is a mismatch between the training metric (uniform-in-parameter time average) and the physically
  relevant arc-length-weighted ergodic metric.

## What we need from you (structure your answer with these headings)

1. **Backbones for trajectory/action generation (2023–2026).** U-Net (Diffusion Policy, MPD, Janner's
   Diffuser) vs transformer/DiT policies (DiT-Policy / "Ingredients for Robotic Diffusion Transformers",
   RDT-1B, pi0 / pi0.5 action expert, Octo, ScaleDP, MDT, Dita, FlowPolicy, Streaming Flow Policy,
   ABPolicy/B-spline action spaces, etc.). What did head-to-head comparisons find (data size, sequence
   length, conditioning type, stability)? Which design details mattered in ablations (adaLN-Zero vs
   cross-attn vs in-context conditioning, QK-norm, RMSNorm, RoPE vs learned pos-emb, depth/width, token
   count for short sequences of ~25 tokens, causal vs bidirectional)?
2. **Conditioning on sets / point clouds / densities.** PointNet/DP3 encoders, Perceiver(-IO)/resampler,
   Set Transformer/ISAB, slot/latent tokens, Fourier-feature scale choice (Tancik et al.), how density
   values/weights are best injected (feature vs weighted attention vs sampling proportional to density),
   global vector (adaLN) vs token cross-attention vs both. Any work that conditions generative models on
   **target distributions / coverage maps / occupancy or heat maps** (ergodic coverage, informative path
   planning, multi-robot coverage, neural ergodic planners).
3. **Training recipe for flow matching in low-dimensional, small-data regimes.** Time sampling
   (logit-normal, cosine, mode/shifted), loss weighting, EMA, x0- vs v- vs eps-prediction for small
   data / low dimension (e.g. "Back to Basics: Let Denoising Generative Models Denoise" / JiT, if
   relevant), minibatch OT coupling (Tong et al.; Pooladian et al.), rectified flow / reflow, consistency
   flow matching, shortcut models, MeanFlow, distillation for 1–4 step sampling. CFG for flow matching:
   interval CFG, CFG-zero*, autoguidance, guidance-free training (e.g. "model-guidance"). Which of these
   have evidence specifically in robotics/trajectory generation?
4. **Auxiliary task losses on x1_hat and physics/objective-aware training.** Papers that add a downstream
   cost (collision, smoothness, task objective) to diffusion/flow training via x0/x1 estimates, and their
   failure modes (reward hacking, mode collapse, weighting over t). Also differentiable-optimization /
   "learning to warm-start" literature: amortized optimization (Amos), diffusion/flow as warm start for
   trajectory optimization (e.g. Flow-Opt, DiffusionSeeder, EDMP, cuRobo+diffusion, "Diffusion-informed
   ... TrajOpt", constrained diffusion), and how they evaluate (cost after K solver iterations,
   time-to-target, diversity of seeds). What metric should a warm-start model be trained/selected on?
5. **Multi-modality and diversity for warm starts.** Evidence that diversity across candidates matters
   for downstream optimisers; how papers measure it; how one-step generators keep diversity
   (latent injection, repulsive/particle losses, Stein/SVGD-amortization such as amortized SVGD).
6. **Inference-time guidance and constraints.** Guidance on x1_hat (DPS-style), obstacle/constraint
   handling in flow/diffusion planners (e.g. SafeDiffuser, constrained/projected diffusion, CBF-based
   flow filters, GuideFlow if it exists, FlowMP), inpainting of start/goal.
7. **3D / SE(3)**: Riemannian flow matching on SO(3)/SE(3) for trajectories, rot6d vs geodesic, and
   whether there is evidence that it matters for small datasets.
8. **Synthesis for THIS project**: a ranked table "technique | evidence strength (strong/medium/weak) |
   expected effect here | cost (zero-retrain / fine-tune / retrain) | risk". Explicitly say which items
   you think are *over-hyped* for this setting (tiny dataset, 25 tokens, 2D, warm-start use) and why.
   Also say what a thesis examiner would consider the *expected baseline* recipe in 2026.

Keep it dense: aim for roughly 4000–7000 words, tables welcome. No filler.
