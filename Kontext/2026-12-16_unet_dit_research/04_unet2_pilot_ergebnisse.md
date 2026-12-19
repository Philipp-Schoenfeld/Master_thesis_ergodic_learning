# unet2 pilot results (P0 + P1), 2026-12-17

Status: exploratory screening. One seed. 1,998 updates ≈ 3 of 180 epochs (1.7 % of the full budget). Revised after
the Antigravity review and the Codex result review (round 1, 2026-12-18).

Code: worktree `unet2-worktree`, branch `unet2`, uncommitted.

## Setup

**Models:**

| Model | Description | Parameters |
|---|---|---|
| unet2 | 25→13→25, d = 384, 3 Transformer blocks C = 512 in the bottleneck, particle cross-attention, adaLN-Zero gates | 19.8 M |
| DiT-12 | same architecture as dit630 | 40.0 M |
| DiT-6 | DiT with 6 blocks | 20.4 M |
| old U-Net | start-conditioned, as in old500/unet630 | 87.5 M |

All four models are trained from a fresh initialisation with the same recipe, design v2 §6.5:

- LM630, Sinkhorn weight 630 with t², start inpainting, CFG dropout 0.1
- AdamW 1e-4, 180-epoch cosine horizon
- effective batch 256, physical micro-batch 64, FP32, seed 42
- shared RFF and data streams across models

**Budget rule (§6.5):** U_max = ⌊9000 s / Σ τ⌋ = 3422 → largest allowed level: 1,998 updates. Snapshots at 333, 666,
1,332 and 1,998 updates.

**Evaluation (§6.6):**

- dev set, 25 shapes, Stage A pairing (same starts, particles and noise)
- Euler 16, CFG 2 (separate branches), 16 candidates
- selection by E_param, then Adam P1 refinement (β = 100, arc-length weighting, 200 iterations)

**Hardware:** RTX 2070 SUPER (8 GB, Turing).

**Artifacts** (worktree `unet2-worktree`, uncommitted): all `results/` paths below are relative to
`thesis_architecture/evaluation_full_matrix/stageA_model_probes/`. Snapshots are in
`thesis_architecture/evaluation_snapshots/e3b/`, training logs in `thesis_architecture/pilot_checkpoints/e3b/`.

## P0 — speed of the untrained models

Inference plan: 16 candidates, NFE 16, CFG 2, median of 10 shape medians.

| Model | separate CFG | fused CFG (split / constant) | training s/update (FP32, micro 64) | peak reserved (P0c) |
|---|---|---|---|---|
| unet2 | 144.9 ms | 87 / 84 ms | 0.315 | 1.7 GB |
| Candidate A (conv bottleneck) | 140.8 ms | 83 / 83 ms | – | – |
| DiT-6 | 163.2 ms | 105 / 96 ms | 0.370 | 1.8 GB |
| DiT-12 | 301.7 ms | 204 / 185 ms | 0.647 | 3.0 GB |
| old U-Net | – | – | 1.298 | 3.9 GB |

- The P0a gate requires unet2 to be faster than DiT-12. unet2 takes 0.48× the DiT-12 time, so it passes.
- Cached vs uncached equivalence holds on the GPU (C09). FP16 max abs error: 1.7e-3 at a velocity scale of 0.91.

Source files: `results/e2_p0_primary.json`, `e2_p0_systems.json`, `e3b_p0_training.json`.

## P1 — trained pilot snapshots

**Training wall time for 1,998 updates:**

| Model | Time | Peak reserved |
|---|---|---|
| unet2 | 9.6 min | 1.7 GB |
| DiT-6 | 11.5 min | 2.0 GB |
| DiT-12 | 20.4 min | 3.2 GB |
| old U-Net | 41.8 min | 7.2 GB, close to the 8 GB limit |

Both memory columns are peak *reserved* memory, but over different measurement windows. P0c resets the peak
statistics after five warm-up updates; P1 includes start-up. For the old U-Net the P1 peak is already reached at
update 1 (7.12 GB reserved, 7.08 GB allocated) and only grows to 7.19 GB by update 666. So the gap to P0c (3.9 GB)
comes from the first update(s), not from a long run. The cause is not yet known; a post-warm-up peak measurement in the
P1 setting would be needed before any steady-state memory claim.

Training minutes at the milestones 333 / 666 / 1,332 / 1,998:

| Model | 333 | 666 | 1,332 | 1,998 |
|---|---|---|---|---|
| unet2 | 1.7 | 3.3 | 6.5 | 9.6 |
| DiT-6 | 1.9 | 3.8 | 7.7 | 11.5 |
| DiT-12 | 3.4 | 6.8 | 13.6 | 20.4 |
| old U-Net | 7.0 | 14.0 | 27.9 | 41.8 |

**Deployment latency of the trained snapshots** (median per shape, separate CFG):

| Model | Sampling | P1 total |
|---|---|---|
| unet2 | 142 ms | 560 ms |
| DiT-6 | 162 ms | 579 ms |
| DiT-12 | 298 ms | 715 ms |
| old U-Net | 426 ms | 843 ms |

**Quality: median E_arclen over 25 dev shapes after P1 (200 iterations), raw weights:**

| Updates | unet2 | DiT-12 | DiT-6 | old U-Net |
|---|---|---|---|---|
| 333 | 0.228 | 0.226 | 0.337 | 0.296 |
| 666 | **0.178** | 0.218 | 0.245 | 0.204 |
| 1,332 | 0.180 | 0.205 | **0.151** | 0.169 |
| 1,998 | 0.159 | 0.144 | 0.156 | **0.133** |

For comparison, the fully trained reference models (Stage A, euler16_cfg2) reach 0.105 (dit630) and 0.127 (unet630).

### Paired comparison with unet2

The table gives the median ratio other/unet2 with a paired bootstrap 95 % CI over shapes, and the p-value of a
two-sided Wilcoxon signed-rank test of the per-shape log(other/unet2) ratios against zero. No correction is applied,
because this comparison is exploratory. A ratio > 1 means unet2 is better.

| Updates | Metric | DiT-12 | DiT-6 | old U-Net |
|---|---|---|---|---|
| 666 | P1-200 | 1.38 [1.10, 1.73], p = 0.006 | 1.53 [1.16, 1.87], p = 0.001 | 0.95 [0.85, 1.42], p = 0.69 |
| 666 | P1-20 | 1.59 [0.95, 2.15] | 1.57 [1.36, 2.46] | 0.94 [0.67, 1.29] |
| 1,998 | P1-200 | 0.92 [0.65, 1.06], p = 0.085 | 0.99 [0.83, 1.19], p = 0.81 | 0.84 [0.68, 1.06], p = 0.090 |
| 1,998 | raw, selected | 0.76 [0.58, 0.97], p = 0.007 | 1.01 [0.68, 1.30] | 0.94 [0.74, 1.25] |
| 1,998 | P1-20 | 0.83 [0.76, 0.97], p = 0.045 | 0.90 [0.74, 1.41] | 0.96 [0.81, 1.18] |

**EMA (0.999) at 1,998 updates has higher observed medians than the raw weights for every model.** P1-200: unet2
0.207, DiT-12 0.298, DiT-6 0.256, old U-Net 0.152. Paired EMA/raw ratios: unet2 1.36 [1.13, 1.48], DiT-12 2.53
[1.56, 3.35], DiT-6 1.77 [1.44, 2.24] (all p < 0.001); for the old U-Net the disadvantage is uncertain, 1.12
[0.96, 1.64], p = 0.148. A worse EMA is expected this early, because with a 1,000-update time constant it still carries
a large share of the initialisation. Raw weights stay primary, as pre-registered.

Figure: `results/e3b_p1_learning.png`, quality against updates and against elapsed training time (each point is a
snapshot; the right panels are not a matched-wall-time evaluation).

## Interpretation (exploratory)

1. **Speed.**
   - **Against DiT-12 and the old U-Net the goal is met.** Sampling alone (untrained P0a plan): unet2 takes 0.48× the
     time of DiT-12; trained snapshots: 0.48× DiT-12 and 0.33× the old U-Net. Including the P1 refinement (200 Adam
     iterations, which cost the same for every model) the deployment pipeline takes 0.78× DiT-12 and 0.66× the old
     U-Net. Per training update unet2 takes 0.49× DiT-12 and 0.24× the old U-Net.
   - **Peak reserved memory:** about 53–55 % of DiT-12 and 24 % of the old U-Net (P1).
   - **Against the parameter-matched DiT-6 the advantage is small:** 0.89× sampling time (untrained P0a; trained
     0.88×), 0.97× P1 total, 0.85× per training update, about 85 % of the memory.
2. **Early learning at matched updates.**
   - At 333 updates unet2 (0.228) is level with DiT-12 (0.226) and ahead of DiT-6 (0.337) and the old U-Net (0.296).
   - At 666 updates it leads all four models, and in P1-200 it is significantly better than both DiTs.
3. **At 1,998 updates the gap has closed.** No P1-200 difference is resolvable; every CI contains 1. DiT-12 is somewhat
   better before refinement: raw-selected 0.76×, P1-20 0.83×. With n = 25 and one seed this is an early-training
   observation, not a quality ranking.
4. **Checkpoint-budget comparison (not matched wall time).** No baseline was evaluated at exactly unet2's training
   time (578 s); the training logs show 944 DiT-12, 1,670 DiT-6 and 458 old U-Net updates at that time. Because the
   learning curves are not monotonic, neighbouring snapshots do not bound the quality at 578 s. The comparison below
   therefore uses the latest snapshot each model had produced within 578 s:

   | Model | latest snapshot within 578 s | P1-200 median |
   |---|---|---|
   | unet2 | 1,998 updates (9.6 min) | 0.159 |
   | DiT-6 | 1,332 updates (7.7 min) | 0.151 |
   | DiT-12 | 666 updates (6.8 min) | 0.218 |
   | old U-Net | 333 updates (7.0 min) | 0.296 |

   Under this checkpoint budget unet2 is ahead of DiT-12 and the old U-Net, but not of DiT-6.
   - **DiT-6 is a promising candidate, but equivalence with unet2 is unresolved.** Its medians are similar (0.151 at
     1,332 updates, 0.156 at 1,998 updates vs 0.159 for unet2), but the paired ratio at 1,998 updates, 0.99
     [0.83, 1.19], allows substantial differences in either direction. DiT-6 is also slower on every speed metric
     (sampling, P1 total, training per update).
   - The formal design v2 §6.7 condition ("DiT-6 matches or exceeds unet2 quality and speed → report the full-resolution
     control as a serious alternative") is therefore **not met**. DiT-6 stays in every longer run as a fully weighted
     candidate as a recommendation, not because the decision rule fired.
5. **Open questions.** Does DiT-6 or unet2 pull ahead with longer training? Does unet2 at the full budget reach the quality of dit630 (0.105) and unet630 (0.127), or does
   the reduced resolution in the bottleneck (13 tokens) limit it? P1 cannot answer this (design v2 §6.7: "P1 is an
   implementation and early-learning screen"). It needs longer training with at least two seeds, followed by the frozen
   confirmation comparison on `val_flat`.

## Next steps (decision with Philipp)

Every longer run must include DiT-6 as a fully weighted candidate, not only as a control.

- **Option 1: longer local training.** Running since 2026-12-18 10:36 (P2: all four models resumed from their
  1,998-update checkpoints to 13,320 updates = 20 epochs; snapshots at 3,996 / 6,660 / 9,990 / 13,320 updates).
  - unet2 with 180 epochs (119,880 updates) takes about 10.5 h of pure training time locally; DiT-12 about 21.5 h.
  - A shorter matched variant: about 20 epochs (13,320 updates) per model, which is about 1.2 h for unet2, 2.4 h for
    DiT-12, 1.4 h for DiT-6 and 4.8 h for the old U-Net.
- **Option 2: full training on the cluster.** 180 epochs, 2–3 seeds, run only on Philipp's explicit instruction.
- **Then:** confirmation on `val_flat`, freezing the non-inferiority margin beforehand (§6.6).
