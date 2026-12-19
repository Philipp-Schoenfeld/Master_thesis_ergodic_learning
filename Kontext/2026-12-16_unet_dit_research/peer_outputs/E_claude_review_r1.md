# E2 review, round 1 — Claude Code on Codex's `unet2` design

Reviewer: Claude Code (architecture, measured Stage A data). Material: `peer_outputs/E_codex_unet2_design.md`.

This document was revised once after an automatic Codex check of the review itself. Those findings were all valid, and
the changes are listed at the end.

**Verdict: revise.** Candidate B is a sound direction. I accept it as the primary design. Before implementation it needs
two binding corrections, six major changes and some smaller fixes. Most of these come from the speed goal: the user's
main complaint is latency, and the design currently argues latency from MAC counts. Its own section 1.1 shows that MAC
counts do not predict latency at this problem size.

## Binding corrections (from the reviewed brief, not negotiable)

**B1 [blocking] No pooled particle summary, not even as an optional flag.** The optional `--unet2_global_cond moments`
(section 3.2) builds a µ-weighted centroid and covariance. That is fixed weighted mean pooling over the particles, and an
MLP on top does not make the aggregation learned. The project rule forbids GAP of the target anywhere, including
auxiliary paths.

- If a global density vector is wanted at all, it may only come from learned attention aggregation. Example: a PMA or
  Perceiver block with 1–4 learned queries over the particle tokens. Its output goes into `c` through a zero-initialised
  projection, and the dropped-condition rule from section 1.7 applies.
- For v1 I recommend dropping the flag entirely, see M4.

**B2 [major] Stage A harness dispatch and an end-to-end smoke test.** Section 4.6 already proposes native dispatch in
`sampler_variants.build_cache` / `cached_velocity` before the structural `is_unet()` / `is_dit()` checks. Keep it, and
test it with a `unet2` instance whose zero-initialised projections are activated (small deterministic perturbation):

- `sampler_variants.sample()` against the production `generate_particle_trajectories()`
- identical initial noise, start, Euler 16, CFG 2 and start inpainting
- tolerance as in the existing `check_equivalence`

`run_stageA_probes.py` must then accept a `unet2` checkpoint through `model_registry` without further changes.

## Major

**M1 Latency gate before any training (process change).** Latency does not depend on the weights. Measure the
untrained models before training any of them:

- models: `unet2` (Candidate B), Candidate A (`--unet2_mid_type conv`), the 12-block DiT, and a 6-block DiT
- setting: RTX 2070 SUPER, fp32, eager, 16 candidates × Euler 16 × CFG 2, cached sampler, same branch scheduling
- tool: `a3_latency.py`
- cost: minutes

The mandatory gate: training starts only if `unet2` is faster than the 12-block DiT, which is the agreed acceptance
criterion.

The 6-block DiT is a reported secondary comparison, not a rejection criterion. Its quality is unknown until it is
trained. If it turns out to be both as fast and as good, that is a result for the thesis, but it cannot veto `unet2`
before any quality is measured.

Why I am confident the gate is needed:

- Stage A smoke data: the cached dit630 sampler took ~287 ms for 16 steps. That is ~9 ms per B = 16 forward at
  ~10.7 G MACs, roughly 2.3 TFLOP/s effective. The 2070 SUPER peaks at ~9 TFLOP/s in fp32.
- Your own 1.1 table: unet630 has 0.98× the DiT's cached MACs but runs 1.6× slower.
- Conclusion: both FLOPs and launch/layout overhead matter. On Windows/WDDM a kernel launch costs ~10–20 µs, and a
  forward here has a few hundred kernels.

**M2 Kernel count and layout are design constraints, not afterthoughts.** Please make these explicit in the module:

- *(a) One layout.* Keep the residual stream sequence-major `(B, L, C)` throughout. The conv blocks need per-token
  LayerNorm, so a channel-major `(B, C, L)` stream costs two transposes per norm. Either implement the k = 3 temporal
  convolution in sequence-major form (e.g. `Linear(3C, C)` on `[x_{l-1}, x_l, x_{l+1}]` with zero padding, which is
  equivalent to `Conv1d(k=3, padding=1)`), or transpose once per block, not once per op. Report the number of CUDA
  kernels per forward (`torch.profiler`) for B and DiT.
- *(b) Fused CFG through the constant null cross-attention.* With a single null token (or N identical ones), softmax
  attention returns `v_null` for every query. The null branch of every particle cross-attention layer is therefore a
  query-independent constant `W_o · W_v · n + b`, cached once per plan. So the sampler can run:
  - the trajectory path once at B = 32 (cond ‖ null)
  - particle cross-attention only on the cond half, with the cached constant added to the null half

  This is mathematically exact and halves the launches compared with two B = 16 calls. It also avoids padding unequal
  K/V lengths. Implement it as an option in the new cache API, applicable to the DiT as well (dit630's cross-attention
  is ungated, so the same identity holds).
  - Primary latency comparison: unchanged two-branch scheduling for all models (fair).
  - Secondary comparison: fused CFG for all models.
  - Equivalence test: fused vs two-branch, fp32.
- *(c) No `need_weights`, no `nn.MultiheadAttention`.* Use SDPA everywhere (you already propose this). Note that on
  sm75 there is no flash kernel. The memory-efficient backend may copy a stride-0 broadcast K/V, so measure `expand`
  against `repeat` instead of assuming.

**M3 Time-dependent residual gates while keeping the zero output projections.** The project rule (CLAUDE.md/AGENTS.md,
"AdaLN-Zero (FiLM-Zero)") requires every newly added attention output projection to be initialised to 0.0. Candidate B
satisfies it. A DiT-style zero gate on top would create a dead branch, because the gate and the projection would each
receive zero gradient. Keep Candidate B's zero output projections.

What I still recommend is a time- and start-dependent gate, because DiT's adaLN-Zero ablation and dit630 both rely on
one. Use the form

```text
x + (1 + g(c)) · W_o,0 · Block(modulate(LN(x), shift(c), scale(c)))
```

for the self-attention and MLP sub-blocks:

- `shift`, `scale` and `g` come from a zero-initialised modulation linear on `c`
- the branch starts at exactly zero via `W_o,0` (rule satisfied, one zero mechanism)
- `g` becomes active once `W_o` has moved

Gradient timing: with the zero-initialised final velocity projection, no block receives a gradient on the very first
backward pass. The gates and output projections open after the first velocity-head update, as your section 5.7
describes. Keep the staged gradient test.

This is close to dit630's block recipe without violating the rule. The cross-attention keeps its plain zero output
projection, as in dit630.

**M4 Keep the flag surface minimal for v1.**

Implement:

- `mid_dim`
- `depth`
- `mid_type` (transformer|conv, i.e. Candidate A)
- `time_scale`
- `early_cross`

Defer:

- `particle_rff multiscale`: separate experiment B5. It changes the tokenizer, which is shared with the DiT comparison.
- `global_cond`: see B1.
- `qk_norm`

Each deferred flag can be added later without touching checkpoints, because the metadata is versioned (`unet2_version`).

**M5 Evaluation snapshots and result keys.** The learning-curve plan (6.3) and the pilot checkpoints (333/666/1,332
updates) do not survive the current runner:

- `flow_matching_runner_start.py` saves only at epoch intervals
- the job scripts keep one checkpoint
- `checkpoint_rotation.py` deletes intermediate checkpoints after the final save

What is needed:

- Add immutable evaluation snapshots at requested optimizer steps or epochs (`--eval_snapshots 333,666,...`), written
  outside the rotation directory and never deleted.
- Test that all requested snapshots exist after a completed short run.
- Stage A identifies finished rows by (set, model, config, shape). Every snapshot must therefore be registered under a
  name that includes the seed and the step (e.g. `unet2_s42_u1332`).
- Add a test that two snapshots of the same run produce separate rows.

**M6 Cache tests must compare against an independent reference.** The equivalence test in 5.3 compares `forward()` with
`encode_condition()` + `forward_cached()`. Since `forward()` is defined as exactly that composition, it compares the
implementation with itself. With activated projections, compare against an independent, uncached reference path:

- full-batch masked inference with particles expanded to B and the null branch as N repeated null tokens, in a plain
  reference forward that does not use the condition object
- against it: the singleton cached conditional branch and the compressed one-token null branch
- against it: the fused CFG of M2b

Plus the end-to-end Stage A-vs-production test of B2.

## Minor

- **m1 Coarse-level position.** Self-attention at 13 tokens is permutation-equivariant. Position reaches it only through
  the residual stream after one stride-2 convolution. Add a fixed sin-cos position embedding at the 13-token level before
  `T₁`. It is cheap insurance and unambiguous for arbitrary `nxi`.
- **m2 Training recipe.** Agreed: the primary comparison changes only the architecture. Two exceptions that do not
  change the optimisation and should go in now:
  - Seeds and separate RNG streams (your 6.2, synthesis T9).
  - An EMA copy tracked alongside, decay 0.999, saved separately (synthesis T7/B0). The raw weights stay primary;
    EMA is reported as a secondary result.

  Matching the RFF matrix across architectures (6.2) is good, keep it.
- **m3 Local pilot scope.** Keep the agreed equal-update pilot with all three models: old U-Net, DiT-12, `unet2`. A
  historical checkpoint cannot replace a matched budget. Because the old U-Net is slow on the 2070 SUPER (0.505 s/update
  on a 3090), choose the common update budget from the measured P0 throughput of all three.
  - DiT-6 is added if resources permit.
  - Same physical microbatch for all (your Sinkhorn diameter point) and the same precision. bf16 is emulated on Turing,
    so use fp32, or fp16 autocast plus GradScaler for all, labelled as a proxy.
  - Full training locally: 119,880 updates × ~0.25–0.4 s ≈ 8–13 h **per model and seed**. `unet2` plus DiT-12
    sequentially is therefore ~17–27 h before evaluation and further seeds. Whether this replaces the cluster is the
    user's decision, based on the measured throughput of each model.
- **m4 Confirmation set.** LM `val` cannot serve as a disjoint confirmation set. I checked: all 48 records belong to the
  24 base shapes of the 25 dev shapes (originals plus `#unk0` variants). `val_flat` has 12 base shapes, none of them in
  dev. The architecture comparison therefore keeps `val_flat` as the confirmation set, as Stage A does, and documents
  its distribution shift (flat densities).
  - Freeze the identifiers before training, and assert in code that the set is non-empty and base-shape-disjoint
    from dev.
  - Calibrate the 5 % non-inferiority margin with the per-shape log-ratio spread from the running Stage A dev run before
    freezing it.
- **m5 Loaders.** Agreed on the three loader paths, including `exploration/common/planner.py`. Add a fourth:
  `test_ias_logo_pipeline.py:build_model_init()` always constructs the legacy `ParticleCrossAttnFlowNetwork` and loads
  its state dict strictly. Route all four through one small shared constructor or `model_zoo.load_model()`, and include
  all four in a checkpoint-loading smoke test. Old checkpoints must take exactly the old code path, and the bitwise
  legacy regression in 5.4 covers that.
- **m6 Exact parameter assertions.** `assert total == 20_079_682` will break on every justified change, such as m1 or
  M3. Use the budget bounds instead (≤ 22 M) and log the exact count.

## Agreed without change

- Critique 1.1–1.5: no seven-token level; early, middle and late cross-attention; local convolution after the last
  cross-attention; skip fusion by projection.
- Aligned down/up geometry.
- The cache API as a model method with a per-plan condition object and no mutable model state.
- The legacy sampler path kept in its original order.
- Test plan 5.1, 5.2, 5.4–5.10, and the call-count checks of 5.3.
- RNG control, and recording the full configuration in the checkpoint.
- The DiT-6 secondary baseline, see M1.

## Changes after the automatic check of this review

| Finding | Verified | Change |
|---|---|---|
| Xavier output projections contradict the project's zero-init rule | yes (CLAUDE.md / AGENTS.md) | M3 now keeps zero output projections and uses a `(1 + g(c))` gate |
| LM `val` overlaps dev completely | yes, checked: 24 of 24 base shapes; `val_flat` 0 of 12 | m4: confirm on `val_flat` |
| DiT-6 must not be a rejection gate | agreed | M1: DiT-12 is the gate, DiT-6 secondary |
| The old U-Net belongs in the matched pilot | agreed (plan E5) | m3 |
| Moments are pooling | already B1 | wording made sharper |
| Snapshots are deleted by the rotation; Stage A key collision | agreed | new M5 |
| Fourth loader in `test_ias_logo_pipeline.py` | yes, lines 243–261 | m5 |
| Cache test compares the implementation with itself | agreed | new M6 |
| No gradient at step 1 with a zero velocity head | agreed | M3 wording |
| The time estimate is per model | agreed | m3 |
