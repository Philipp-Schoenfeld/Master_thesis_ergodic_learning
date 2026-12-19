# Track E2 — revise the `unet2` design (Codex, round 2)

You are Codex (GPT, reasoning effort high), working **read-only** in the repository
`c:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning`. Do not write repository files, start
training, use the GPU, or run any remote or cluster command. Your final answer is saved as
`Kontext/2026-12-16_unet_dit_research/peer_outputs/E2_codex_unet2_design_v2.md`.

## Input

1. Your design: `Kontext/2026-12-16_unet_dit_research/peer_outputs/E_codex_unet2_design.md` (Candidate B accepted as the
   direction).
2. Review by Claude Code: `Kontext/2026-12-16_unet_dit_research/peer_outputs/E_claude_review_r1.md`. It was revised
   once after an automatic check; the table at its end lists the corrections.
3. Review by Antigravity (literature and SOTA): `Kontext/2026-12-16_unet_dit_research/peer_outputs/E_antigravity_review_r1.md`.
4. Project rules: `AGENTS.md` / `CLAUDE.md`. In particular:
   - no GAP of the target
   - zero-initialised output projections of new attention blocks
   - all code and its artefacts in English

## Binding decisions (already settled; implement, do not reopen)

1. **No pooled particle summary.** Remove `global_cond`/`moments` everywhere: design, CLI, checkpoint schema and tests.
   No global density vector in v1. A later ablation may use only learned attention aggregation (PMA/Perceiver queries),
   but it is not part of this design.
2. **Stage A harness.**
   - `sampler_variants.build_cache` / `cached_velocity` dispatch through the native cache API before the legacy
     structural checks.
   - An end-to-end test with activated projections compares Stage A `sample()` and production
     `generate_particle_trajectories()`: identical noise, start, Euler 16, CFG 2, start inpainting.
3. **Zero-init rule.** Attention output projections stay zero-initialised. Self-attention and MLP sub-blocks get a
   time/start-dependent gate of the form `x + (1 + g(c)) · W_o,0 · Block(modulate(LN(x), shift(c), scale(c)))`, with the
   modulation linear zero-initialised. The cross-attention uses a plain zero output projection. Keep the staged gradient
   test: nothing upstream gets a gradient before the first velocity-head update.
4. **Latency is a first-class design constraint.** Measured evidence on this RTX 2070 SUPER says the regime is
   launch- and small-op-bound, not FLOP-bound:
   - unet630 has ~0.98× the DiT's cached MACs but runs ~1.6× slower
   - dit630 drops only 338 → ~290 ms from uncached to cached

   Therefore:
   - **Batched CFG in v1.** `forward_cached` (or a dedicated CFG method) runs the whole trajectory trunk once at
     B = 2·num_samples (cond ‖ null). Only particle cross-attention is split. With one null token, softmax attention
     returns `v_null` for every query, so the null half of each cross-attention layer is a query-independent constant
     `W_o(W_v n)+b`, cached once per plan. Choose between "constant for the null half" and "split SDPA" by measurement;
     both are exact.
     - Keep a plain two-branch mode for the fair primary comparison with the DiT.
     - The fused mode should also be usable for the DiT, as a secondary comparison.
   - **One layout.** Minimise layout transposes. Options:
     - a sequence-major residual stream `(B, L, C)` with k = 3 convolution as `Linear(3C, C)` on shifted neighbours
     - a ConvNeXt-1D block (depthwise `Conv1d(k=3, groups=C)` plus pointwise `Linear`) in `(B, L, C)`
     - a channels-first stream with channels-first per-token normalisation

     Pick one, justify it, and give the expected number of kernels per forward.
   - Consider one wider conv block per outer stage instead of two, if it reduces sequential depth without losing the
     local-processing argument. State the parameter and MAC effect.
5. **Latency gate before any training (P0).** Untrained models on the RTX 2070 SUPER, fp32, eager, 16 candidates ×
   Euler 16 × CFG 2, same scheduling, via `a3_latency.py`:
   - `unet2`
   - Candidate A (`mid_type conv`)
   - DiT-12 (dit630 architecture)
   - DiT-6 (`--dit_depth 6`, no new architecture code)

   Mandatory gate: `unet2` faster than DiT-12. DiT-6 is reported and trained in the pilot as a control (Antigravity: it
   isolates hierarchy from depth). It is not a pre-quality veto.
6. **Pilot P1 models:** `unet2`, DiT-12, DiT-6 and the old U-Net. The old U-Net is required for the matched-update
   comparison.
   - Choose the common update budget from the P0 throughput of all models.
   - Same physical microbatch for all, keeping `diameter=None` in the Sinkhorn loss so it stays comparable to the 630
     checkpoints. Document a fixed `diameter` as the later clean fix.
   - Same precision. bf16 is emulated on Turing, so add `--precision {bf16,fp16,fp32}` to the runner: default bf16 to
     preserve cluster behaviour, GradScaler for fp16.
7. **Flags in v1:** only `unet2_mid_dim`, `unet2_depth`, `unet2_mid_type`, `unet2_time_scale` and `unet2_early_cross`.
   - Multi-scale RFF and qk-norm are deferred.
   - Metadata is versioned (`unet2_version`).
   - Default `time_scale = 1000` (matched to the DiT).
   - Fixed sin-cos position embedding also at the 13-token level before T₁.
8. **Confirmation set.** LM `val` is not disjoint: all 48 records belong to the 24 base shapes of the 25 dev shapes,
   and some have identical density parameters. Confirmation stays on `val_flat` (12 base shapes, 0 overlap with dev);
   document its distribution shift. Freeze the identifiers and assert in code that the set is non-empty and
   base-shape-disjoint from dev. Do not add a `confirm_val` set.
9. **Evaluation snapshots and result keys.**
   - Immutable snapshots at requested optimizer steps or epochs, outside `checkpoint_rotation.py`'s reach, never
     deleted.
   - Test that all requested snapshots exist after a short complete run.
   - Every snapshot is registered for Stage A under a name containing seed and step (e.g. `unet2_s42_u1332`), and a test
     checks that two snapshots of one run produce separate rows.
10. **Independent cache reference.** The 5.3 equivalence test must compare against a separate uncached reference path:
    expanded per-sample particles, the null branch as N repeated null tokens, and no condition object. Test the
    singleton cached branch, the compressed one-token null branch and fused CFG against it.
11. **Loaders: four, not three.**
    - `model_zoo.py`
    - `exploration/apply_cfm_belief.py`
    - `exploration/common/planner.py`
    - `test_ias_logo_pipeline.py:build_model_init()`

    Route them through one small shared constructor, or `model_zoo.load_model()`, plus a checkpoint-loading smoke test
    for all four. Old checkpoints take exactly the old path.
12. **Repository compatibility (from Antigravity, verify each in the code):**
    - The position embedding is computed for `x.shape[1]` (dynamic or a sliced cache). `_adopt_inpaint_flag` must not
      rely on a fixed `pos_embed` buffer.
    - Extra checkpoint configuration uses JSON-primitive types only, plus a test that loads it with `weights_only=True`.
    - `args.run_str` encodes `UNET2-m{mid_dim}-d{depth}` and every non-default `unet2_*` flag, so `checkpoint_rotation`
      cannot delete a parallel ablation.
    - Shared RFF across matched runs: overwrite `particle_tokenizer.pos_enc.W` after construction from a dedicated
      fixed CPU generator. Keep the class and state-dict key unchanged.
13. **Training recipe for the primary comparison is unchanged**, plus:
    - a `--seed` argument and separate RNG streams
    - an EMA copy (decay 0.999) saved alongside, with raw weights as the primary result
14. **Tests:**
    - budget bounds instead of exact parameter equality (≤ 22 M; log the exact count)
    - the 5.4 legacy regression stays bitwise

## What you deliver

A self-contained **v2 design** in Markdown. Implementation follows from it in a separate worktree; you will implement it
in the next phase. Sections:

1. **Point-by-point response** to every finding in both reviews: accepted / changed / rebutted with reasons. Rebut where
   you have evidence, but the binding decisions above are not up for negotiation. If you think one of them is wrong,
   say so in a separate "Dissent" section; it goes to the user.
2. **The frozen architecture.**
   - an exact block diagram and per-block equations, including the gate form, layout, kernel strategy and batched CFG
   - parameter count with breakdown
   - cached MACs
   - expected kernels per forward, compared with dit630
3. **The cache and CFG API**: signatures, shapes, the null constant, and validation rules.
4. **File-by-file implementation plan**: model module, production sampler, runner (`--precision`, `--seed`, EMA,
   snapshots, `run_str`), the four loaders, Stage A harness, `model_registry` and `a3_latency.py`.
5. **The complete test list** with pass criteria, marked as unit / integration / GPU. Name a test file, pytest-free if
   possible, because pytest is not installed in `.venv`: plain `python test_x.py` with asserts, as in
   `thesis_architecture/evaluation_full_matrix/stageA_model_probes/test_stageA_probes.py`.
6. **P0 / P1 protocol**: commands, the gate, budget selection and outputs.

Be concise. Keep the parts of v1 that did not change short, and refer back to v1 sections for them.
