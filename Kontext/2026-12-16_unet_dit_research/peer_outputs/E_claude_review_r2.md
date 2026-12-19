# E2 review, round 2 (verification) — Claude Code on `E2_codex_unet2_design_v2.md`

**Verdict: approve, with one condition on the order of implementation.**

Every round-1 finding is addressed in v2 §1.1, and I checked them against v2 §§2–6:

- B1 (no pooling): removed completely (§2.1, §1.2 D).
- B2 (Stage A harness): native dispatch before structural detection, plus I01 and I02.
- M1 (latency gate): §6.2. DiT-12 is the gate; DiT-6 and Candidate A are reported only.
- M2 (layout and CFG): sequence-major stream, shifted-neighbour `Linear(3C)` with a measured fallback, three CFG modes
  with `separate` as the primary, and a kernel budget in §2.11.
- M3 (gates): `(1 + g)` gate with zero output projections. T01/T02 match the staged gradient flow.
- M5 (snapshots and keys) → I07, I08. M6 (independent reference) → C01–C03.
- m1 → positions at both levels. m4 → `val_flat` with hashes and a disjointness assertion (I12). m5 → four loaders (I04).

## Condition: implement in two increments, with the latency gate between them

v2 asks for a large runner rewrite before the decisive and cheap P0a measurement can run:

- precision handling
- ten RNG streams
- microbatch accumulation
- `max_updates`
- snapshots
- EMA
- exact resume
- a factory module and four loaders
- the registry manifest
- the training throughput helper

If `unet2` fails the latency gate, that work is wasted or has to be redone. Order it as:

- **E3a (inference, gate-relevant):**
  - `flow_matching_cond_particles_unet2.py` with the cache/CFG API
  - the native branch in `generate_particle_trajectories`
  - `sampler_variants.py` (native dispatch, `cfg_mode`)
  - `a3_latency.py` (`--untrained`, CFG modes, K/V storage, kernel profiling, interleaving)
  - `test_unet2.py`, `test_unet2_cache.py`, the inference part of `test_unet2_integration.py` (I01–I03), and the
    bitwise legacy regression

  Then Claude Code runs P0a/P0b on the GPU.
- **E3b (training, only after the gate passes):**
  - the runner options
  - the factory and four loaders
  - the registry manifest and `run_stageA_probes.py` deployment mode
  - `p0_train_throughput.py`
  - `test_unet2_training.py` and I04–I12

## Two simplifications for E3b (not blocking)

- **I10, exact interrupted/resumed equivalence including all RNG streams.** This is not needed for the local pilot,
  where runs are short and nothing preempts them, and it is the most expensive item in the runner. Keep the existing
  epoch-boundary resume behaviour. Store the step, epoch and seed, and refuse to claim exact continuation. Add exact
  resume later if cluster scavenger runs require it.
- ~~FP16 overflow handling: plain GradScaler skipping is enough.~~ **Withdrawn**, see the addendum: the v2 replay rule
  stays, with a bound.

## Notes for implementation (no design change)

- `D = 384` is required for v1 (§4.1). This is fine, but the error message must say so explicitly.
- `old500` is start-conditioned (`start_cond=True`, `start_emb` weights) **without** start inpainting (no
  `start_inpaint_flag`). The regression must exercise its production sampler in `flow_matching_cond_particles_start.py`
  with a supplied start.
- GPU tests (C09, T06, T07) are run by Claude Code after the running Stage A job releases the GPU. Codex runs CPU tests
  only (`CUDA_VISIBLE_DEVICES=""`).

## Addendum after the automatic check of this verification

All seven findings were checked; all are valid.

1. **Explicit P0 preset.** The runner defaults are `D = 256` (`flow_matching_runner_start.py:853`) and
   `start_inpaint = False` (`:950`). `a3_latency.py --untrained` therefore must not use runner defaults. It uses an
   explicit matched preset for all models:
   - `nxi = 25`, `nd = 2`, `D = 384`, 256 particles, `start_inpaint = True`
   - DiT-12/6: 6 heads, MLP ratio 4
   - unet2: `mid_dim` 512, depth 3; Candidate A: depth 4

   It asserts these settings and writes the resolved settings into the result JSON before timing.
2. **Cache ownership.** `UNet2Condition` carries an owner token: the model's identity plus a model-level cache
   generation counter. The counter is incremented by a `load_state_dict` post-hook, on `.to()`/dtype changes, and can be
   incremented explicitly after optimizer steps. `forward_cached` and `forward_cfg_cached` reject a foreign or stale
   condition. Negative test in C07: two same-shaped models with different weights; and a cache built before
   `load_state_dict`.
3. **I10 exact resume.** The existing SIGTERM handler raises immediately (`flow_matching_runner_start.py:418–423`),
   possibly in the middle of an accumulation or optimizer step. Exact continuation therefore needs a consistent
   boundary.
   - Consistent with round 2, E3b does **not** claim exact resume. The emergency checkpoint stores the last *committed*
     state: parameters, optimizer, scaler, EMA and cursor after the last complete logical update. A `TerminateInterrupt`
     during an update discards the unfinished update before saving, so the saved cursor and weights agree.
   - Bitwise RNG continuation is not promised, and the checkpoint metadata says so.
   - Test: interrupt during accumulation, then check that the saved step count equals the number of completed updates,
     and that the weights equal those after the last completed update.
4. **FP16 overflow.** My simplification is withdrawn. Skipped batches would let models consume different data at the
   same update count, which breaks the matched-update protocol. Keep the v2 §4.3 replay rule: replay the same logical
   batch with the same stochastic inputs at a reduced scale, and advance progress only on success.
5. **Bound the replay.** After at most 8 consecutive retries, or if the loss is already nonfinite in the forward pass,
   abort with diagnostics: step, loss parts, scale, the first nonfinite parameter or gradient. Tests: a recoverable
   injected overflow, and a permanent nonfinite failure that aborts.
6. **old500**: corrected above.
7. **The training part of I03** goes to E3b: pinned CFM input, first-point exclusion from the inpainted loss, correct
   start of the endpoint passed to the auxiliary loss. It belongs to the E3b test scope, together with I04–I12.
