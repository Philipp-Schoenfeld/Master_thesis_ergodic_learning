# Deep Technical & Literature Analysis: Improving the Learned Ergodic Trajectory Models

**Date:** 2026-12-15  
**Repository:** `Master_thesis_ergodic_learning`  
**Scope:** Code-level audit of `dit630`, `unet630`, `selfsup`, `UNROLL-s8-w630`, and 3D SE(3) models (`lm630dit`, `lm630unet`), grounded in today's empirical findings (`phase01_v2_report.md` + `transfer/15_12_26` >18,000 cluster runs) and 2024–2026 flow-matching / amortized-optimization literature.

---

## 1. Exact Anatomy of the Current Learned Models

| Model | Backbone & Code | Params | Conditioning | Training Objective | Inference Sampler | Key Empirical Behavior (Today's Findings) |
|---|---|---:|---|---|---|---|
| **`dit630`** (2D) | `ParticleDiTFlowNetwork` (`d=12, h=6, D=384`) | **40.0 M** | 256 particles `(x,y,mu)` via PixArt Cross-Attn; `1000*t` + `start_emb` via adaLN-Zero; `start_inpaint` | CFM MSE + Sinkhorn ErgLoss (`w=630, blur=0.05, t^2`), `180 ep`, uniform `t`, no EMA | 1st-order Euler + full CFG (`2.0`) every step; no KV-cache | **Fastest CFM** (2.1× faster than U-Net); best few-step Pareto (`H=0.267 @16`); wins blind active sensing at `L=4.0`; lowest round-4 OOD drift (`+0.022` vs ref). |
| **`unet630`** (2D) | `ParticleCrossAttnFlowNetwork` (`D=384, D4=1536`) | **87.5 M** | 256 particles via 3× MultiheadAttn (`bot/dec1/dec2`); **unscaled** `t` + `start_emb` via FiLM; `start_inpaint` | Same CFM + Sinkhorn (`w=630, t^2`), `180 ep`, uniform `t`, no EMA | Same Euler + full CFG (`2.0`); no KV-cache | **#1 known-target & 126-shape stress** (`1.355` showcase25, `2.096` stress_L40, `3.66` with Adam); 2.2× larger & 2.1× slower than DiT; trails DiT on few-step ODE (`H=0.291 @16`). |
| **`UNROLL-s8-w630`** (2D) | Same 87.5M U-Net | **87.5 M** | Same as `unet630` | Adds 8-step unrolled Fourier (`K=10, w=630`) on top of Sinkhorn | Same Euler + CFG | **Failed ablation:** Worse than `unet630` on `stress_test_L40` (`4.71 vs 4.61`, Adam `3.90 vs 3.66`); trails `dit630` on few-step (`H=0.277 vs 0.267 @16`) at 2× cost. |
| **`selfsup`** (2D) | `SelfSupervisedParticleGenerator` (U-Net `D=384`, no `t`) | **86.7 M** | 256 particles only (**no start_cond**, no `FLAT2400`, no geom aug) | Direct `ErgodicEnergy` (Fourier `K=10`, uniform `1/T`) − `10 * div_RBF` (`K=8` cands) | **1-step forward pass** (13–25× faster than CFM) | Huge raw `Start Err = 0.458`, collapsed diversity (`~0.08`), **3.40× `E_arclen/E_param` ratio** — yet STILL hits `E_arc = 0.145` (Adam) / `0.366` (TSVEC) and `4.50` in `1.6 s` on 126 stress shapes! |
| **`lm630dit` / `lm630unet`** (3D SE(3)) | 3D DiT (`D=768, d=12, h=12`) / 3D U-Net (`D=512`) | **159.4 M** / **155.8 M** | 512 particles `(x,y,z,mu)`, `start`, opt-in single-sphere `ObstacleEmbedding` | Ambient `R^9` (`pos3 + rot6`) CFM + footprint Sinkhorn (`w=630`) + orientation energy (`750 ep`) | Euler + CFG (`2.0`); Euclidean `rot6` interpolation | Strong `belief_rmse` on 3D obstacles (`4,200` runs); very heavy (`~156–159 M`), ambient `rot6` instead of geodesic `SO(3)`, no multi-obstacle/wall encoding. |

---

## 2. Seven Concrete Bottlenecks & Code Bugs Uncovered

### Bottleneck 1 — Metric Mismatch Inside the Training Loss (`E_param` vs. Physical `E_arclen`)
- **Code evidence:**
  - `ergodic_metric.py:111` (`sinkhorn_error`): `a = curve.new_full((B, T), 1.0 / T)` — uniform parameter weights!
  - `ergodic_metric.py:72` (`trajectory_coeffs`) & `ergodic_energy_torch.py:72` (`coeffs_from_points`): `.mean(dim=1/-2)` — uniform parameter weights!
- **Empirical consequence (verified today in Phase 1.1 `v2`):**
  - Within-shape Spearman rank correlation between `E_param` and physical `E_arclen` is only **`0.29` (`dit630`)**, **`0.33` (`old500`)**, and **`0.16` (`selfsup`)**!
  - `selfsup` exhibits a **`3.40×` inflation** (`E_arclen = 0.768` vs `E_param = 0.327`) because direct backpropagation through uniform-parameter `ErgodicEnergy` rewards **control-point bunching** (slowing `||dx/ds||` inside peaks and jumping quickly across empty space). A constant-speed robot cannot execute arbitrary parameter-speed bunching.
- **Fix:** Replace `a = 1/T` in `sinkhorn_error` and `.mean(dim=1)` in `trajectory_coeffs`/`coeffs_from_points` with differentiable arc-length weights $w_i = \Delta s_i / \sum_j \Delta s_j$ (identical to the quotient-rule formulation we already verified in `tsvec_svgd.py` and `adam_svgd.py`). In `geomloss.SamplesLoss`, `a` is already a differentiable weight tensor — it is a **~6-line change**!

### Bottleneck 2 — Broken U-Net Time Embedding & 87.5M Bottleneck Bloat
- **Code evidence:**
  - `flow_matching_cond_particles_start.py:53-65` (`SinusoidalTimeEmbedding`): computes `args = t[:, None] * freqs[None, :]` where `freqs` decays from `1.0` to `1e-4` and **`t` is in `[0, 1]` without `×1000`**! Half the embedding channels see `args < 0.01` (`sin ≈ 0, cos ≈ 1`), starving the U-Net of high-frequency flow-time resolution.
  - Contrast with `flow_matching_cond_particles_dit.py:260`: explicitly fixes this with `self.t_embedder(1000.0 * t.view(-1))` (citing SD3, Esser et al. ICML 2024).
  - Meanwhile `UNetBackboneParticles` expands `D=384` to `D4 = 1536` at a downsampled length of only `L=7` tokens (`25 -> 13 -> 7` via `stride=2`), burning **~65M parameters** in the bottleneck alone (`87.5M` total vs `40.0M` for DiT) while `CrossAttentionBlock.cross_attn` is **not** zero-initialized (`flow_matching_cond_particles_start.py:137-155`). Furthermore, strided downsampling + `F.interpolate(..., mode='linear')` blurs the exact boundary index `0` where `start_inpaint` anchors the trajectory.
- **Empirical consequence:** Directly explains why `dit630` (half the parameters, 2.1× faster) beats `unet630` on few-step ODE quality (`H=0.267 vs 0.291 @16`) and round-4 OOD drift (`+0.022` vs `+0.071`).

### Bottleneck 3 — Three Live Inference Bugs & Waste in `generate_particle_trajectories`
1. **`start_inpaint` silent overwrite bug (`flow_matching_cond_particles_start.py:467-469`):**
   ```python
   inpaint = start_b is not None and getattr(model, 'start_inpaint', False)
   inpaint = inpaint_start and start_b is not None  # <-- overwrites line 467!
   ```
   Any caller that relies on `model.start_inpaint` auto-detection without explicitly passing `inpaint_start=True` (including `visualise_set`, `model_zoo`, and older eval scripts) silently disables inpainting during ODE integration!
2. **Obstacle guidance evaluates on noisy `x` instead of predicted endpoint `x1_hat` (`flow_matching_cond_particles_start.py:496-497`):**
   - `guide` (line 503) properly evaluates on `x1_hat = x + (1 - t_now) * v`.
   - `obstacle` (line 497) evaluates `curve_repulsion_grad(x, obstacle, B_basis)` on the **noisy intermediate state `x`**, which at `t in [0.3, 0.7]` is still far off the clean trajectory manifold. Steering `v` with the gradient of the **predicted clean endpoint** `x1_hat = x + (1 - t) * v` (DPS / GuideFlow / Flow-Opt) gives dramatically cleaner early avoidance before the curve locks into an infeasible homotopy class!
3. **Zero Conditioning KV-Caching (`flow_matching_cond_particles_dit.py:264,139` & `start.py:319,151`):**
   - `particles` is **constant** across all `steps` ODE iterations (`16..100`) and all `n_candidates` (`16..32`), yet `particle_tokenizer(particles)` and all `kv` projections (`12` DiT layers or `3` U-Net layers) are recomputed from scratch at every step × every candidate (and duplicated `2×` for CFG!).
   - Caching `(K, V)` once per planning call is **100% mathematically identical (zero retraining)** and cuts inference FLOPs substantially, especially in 3D (`N=512, D=768`).

### Bottleneck 4 — Curved Flow Paths, Suboptimal Training Schedule & Slow Euler/CFG Sampling
- **Code evidence (`flow_matching_cond_particles_start.py:346-350, 473-511`, `flow_matching_runner_start.py:360-456`):**
  - **No EMA weights** in `train()` (DiT / SD3 / EDM all rely on EMA `0.999–0.9999` for smooth low-variance velocity fields).
  - **Uniform `t ~ U[0,1]`** instead of **Logit-Normal `t`** (Esser et al., SD3, ICML 2024), wasting gradient updates near trivial endpoints `t ≈ 0` and `t ≈ 1` instead of focusing on hard mid-flow disambiguation `t ≈ 0.5`.
  - **Independent random coupling `(x0, x1)`** induces crossing conditional probability paths → curved ODE trajectories → why 2–4 step Euler collapses (`dit630`: `H=0.533 @2 → 0.441 @4 → 0.321 @8 → 0.267 @16`).
  - **1st-order Forward Euler only**, with **full CFG (`2×` batch) on every single step** (whereas **Interval CFG**, Kynkäänniemi et al. NeurIPS 2024, shows applying CFG only in `t in [0.15, 0.75]` matches or beats full CFG while saving ~40% NFE!).
  - **Why `UNROLL-s8-w630` failed:** Unrolling 8 Euler steps during training suffers from (a) train/test CFG mismatch (unrolled without CFG, evaluated with `cfg=2.0`), (b) conflict between uniform-parameter `K=10` Fourier unroll and Sinkhorn `w=630`, and (c) overfitting to fixed 8-step discretization rather than mathematically straightening the flow field (as **Reflow**, **Shortcut Models**, or **MeanFlow** do).

### Bottleneck 5 — Weak Particle Conditioning & Active-Sensing OOD Shift
- **Code evidence (`flow_matching_cond_particles_start.py:78-107`):**
  - `ParticleTokenizer` is a **purely pointwise MLP** — particles never attend to each other (no global mode count, density normalization context, or spatial clustering before cross-attention).
  - `mu` enters as **1 raw scalar** concatenated to **192 Gaussian Fourier features** of `(x, y)` (`scale=1.0`), severely diluting density-contrast signal (`1/193` channels).
  - Under `sample_mode='uniform'`, active-sensing `UCB` / `debt_density` fields have full-square support `[0,1]^2`, spreading `N=256` uniform particles thinly (~`16×16` jittered grid) so narrow discovered peaks receive very few particles — driving the residual round-4 OOD gap (`+0.022` for `dit630`, `+0.071` for `old500`).
- **Literature fix:**
  - **Stratified / Importance-Mixed Particle Sampling (`50%` uniform + `50%` density-proportional)** with explicit Fourier-encoded `(log_mu, mu_rel)` features so sharp peaks are never missed even on full-square belief maps.
  - **2-layer Perceiver Resampler / Set Transformer (ISAB)** encoding `N=256..512` particles into `M=32..64` rich, spatially-contextualized scene tokens — simultaneously improving global mode reasoning AND slashing Cross-Attention cost by `4–8×`!
  - Optional **Hybrid Particle + Spectral (`phi_k`) conditioning**: inject low-frequency `phi_k` (`K=6`) into the global adaLN vector `c` alongside particle cross-attention so the model gets exact global moments + fine local peaks.

### Bottleneck 6 — Massive Untapped Potential in `selfsup` (True 1-Step Amortized SVGD)
- **Code evidence (`flow_matching_particles_selfsupervised.py` & `flow_matching_runner_particles_selfsupervised.py`):**
  - Currently uses an **86.7M-param U-Net** (more than 2× `dit630`!) with **zero `start_cond`/`start_inpaint`** (`Start Err = 0.458`), **zero geometric augmentation** (memorizing 775 static shapes!), **zero `FLAT2400` belief shapes**, **uniform-parameter `E_param`** (causing `3.40×` arc-length inflation), and **collapsed diversity (`~0.08`)**.
  - Why did diversity collapse? Passive noise `z` enters at the input layer where the 86.7M U-Net easily suppresses it, and `diversity_reward_batched` uses an RBF kernel in 50D control-point space whose floor `h >= 0.1` yields vanishing repulsion gradients once samples drift apart slightly or collapse.
- **Why this is the highest-leverage *architectural* discovery:**
  - Even with all five handicaps above, `selfsup` ALREADY achieves `E_arc = 0.145` (Adam) / `0.366` (TSVEC) in `v2` and `4.50` in `1.6 s` on 126 stress shapes (`selfsup_v2_fix`) — in a **single forward pass (1-NFE, ~15–25× faster than CFM)**!
  - Upgrading `selfsup` to a **DiT-S (~20–40M) with `start_inpaint` + arc-length-weighted Sinkhorn/Fourier energy + geometric augmentation + `FLAT2400` + AdaLN-injected latent code `z` (or `K` learned mode queries / repulsive SVGD-style pairwise cosine/Sinkhorn diversity loss)** turns it into a **true 1-step amortized ergodic solver** (<5 ms GPU) that needs ZERO ODE steps AND zero offline solver trajectories!

### Bottleneck 7 — Missing Constraint Conditioning (Path Length, Multi-Obstacles, SE(3) Geometry)
1. **Path-length conditioning failed (`constraints/04_path_length/results/conditioning_metrics.csv`):**
   - For shape `A`, conditioning on target lengths `4, 6, 8, 11, 14, 18` produced `laenge_kond = 4.60, 4.51, 4.54, 4.57, 4.55, 4.52` (completely ignored `ziel`!) because length was only a weak FiLM hint correlated with shape identity, with **no explicit length loss** `lambda_len * (L(x1_hat) - L_target)^2`.
   - Yet today's `screen_s0..s15` proved that exact path-length matching (`walk_len=4.0`) is decisive in active sensing! Adding a differentiable arc-length loss on `x1_hat` + length-varied training trajectories (or inference-time length-guidance on `x1_hat`) directly unlocks budget-aware ergodic planning.
2. **Obstacle blindness in 2D (`u_trap` 0% feasible) & single-sphere limit in 3D (`obstacle_cond.py`):**
   - In 2D, models have zero obstacle conditioning; local repulsion fails completely on concave pockets (`u_trap`).
   - In 3D, `ObstacleEmbedding(cx, cy, cz, r)` only handles **one sphere**.
   - **Clean general solution (2D & 3D):** Append a **signed-distance channel `sdf(x)`** directly to each conditioning particle (`[x, y, mu, sdf]` in 2D; `[x, y, z, mu, sdf]` in 3D) plus optional obstacle-boundary tokens — representing **arbitrary walls, narrow gates, concave U-traps, and multi-obstacle clutter** with virtually zero extra parameters! Combine with `x1_hat`-based guidance (GuideFlow / SafeFlowMatcher CBF filter) at inference.
3. **3D SE(3) geometry & Flow-Opt dual warm-starts:**
   - `lm630dit` (`159M`) / `lm630unet` (`156M`) interpolate `rot6d` linearly in Euclidean `R^6` (not geodesic `SO(3)`). Literature (**Riemannian Flow Matching**, Chen & Lipman ICLR 2024; **RFMP**, Braun et al. IROS 2024; **ReSeFlow**, 2025) replaces Euclidean rotation interpolation with closed-form `SO(3)` geodesic interpolation `R_t = R_0 exp(t log(R_0^T R_1))` and tangent-space velocity matching — eliminating Gram-Schmidt singularities and ensuring constant-angular-velocity flows.
   - Finally, **Flow-Opt** (Idoko et al. 2026) demonstrates pairing a DiT flow prior with a lightweight **dual/Lagrange-multiplier ($\lambda_0$) or active-constraint head** — currently absent from all active particle models (only prototyped in the retired `spectral_crossattn` file).

---

## 3. State-of-the-Art Literature Map (2024–2026)

| Problem in Our Models | SOTA Research Method | Core Mechanism | Fit to This Thesis |
|---|---|---|---|
| **16–100 ODE steps too slow** | **Heun / RK2 + Time-Shifted Grid** (Karras EDM; Esser SD3) | 2nd-order predictor-corrector; focuses steps where velocity bends | **Zero retraining**, ~30 LOC; cuts `16` Euler steps to `~8` Heun steps (or fewer NFEs with Midpoint). |
| **CFG doubles inference cost** | **Interval CFG** (Kynkäänniemi et al., NeurIPS 2024) | Apply CFG only for `t in [0.15, 0.75]`; pure conditional outside | **Zero retraining**, ~5 LOC; cuts inference FLOPs by ~35–40% at equal/better quality. |
| **Curved flow trajectories** | **Minibatch OT-CFM** (Tong et al., TMLR 2024; Pooladian et al., ICML 2023) | Pair `(x0, x1)` within each minibatch via Sinkhorn/Hungarian OT before CFM | ~15 LOC in training loop; straighter ODE paths, better 4–8 step quality. |
| **True 1–4 step CFM** | **MeanFlow** (Geng et al., NeurIPS 2025) & **Shortcut Models** (Frans et al., ICLR 2025) & **2-Reflow** (Liu et al., ICLR 2023) | Condition on `(t, d)` (Shortcut) or learn average velocity `u(x_t, r, t)` via JVP identity (MeanFlow) for 1–2 NFE generation | **High research value** for a follow-up paper or bonus experiment; replaces failed `UNROLL-s8` cleanly. |
| **DiT training stability & efficiency** | **SD3 Recipe** (Esser et al., ICML 2024): Logit-Normal `t`, QK-Norm, EMA, RoPE | Concentrates training on `t ≈ 0.5`; stabilizes attention; smooths weights | Drop-in training upgrade for `dit630` (~40 LOC). |
| **Point-cloud / particle conditioning** | **Perceiver Resampler** (Jaegle et al.) / **Set Transformer ISAB** (Lee et al.) + **KV-Cache** | Compress 256–512 particles into 32–64 contextual latent tokens; cache K/V across ODE steps | KV-Cache = **zero retraining**; Perceiver = faster + better peak/OOD reasoning. |
| **Hard obstacles / concave U-traps** | **GuideFlow** (CVPR 2026), **FlowMP** (IROS 2025), **SafeFlowMatcher** (CBF-Flow, 2025), **Flow-Opt** (Idoko et al. 2026) | `x1_hat`-space EBM/CBF guidance + SDF/obstacle-token conditioning | `x1_hat`-guidance = **zero retraining** (~3 LOC); particle SDF channel `[x,y,mu,sdf]` = clean general 2D/3D obstacle conditioning. |
| **Self-supervised diversity collapse** | **Amortized SVGD / CSVTO** (Lambert/Power et al.) + **Repulsive Sinkhorn/Cosine Diversity** + **AdaLN Latent Injection** | Inject `z` into every block via AdaLN + enforce diversity on rendered curves (not raw 50D CPs) | Fixes `selfsup`'s `div=0.08`, `Start Err=0.458`, and `3.40×` arc-length gap in one cohesive `selfsup-v3` run. |
| **3D SE(3) smoothness** | **Riemannian Flow Matching** (Chen & Lipman, ICLR 2024), **RFMP** (Braun et al., IROS 2024), **ReSeFlow** (2025) | Geodesic `SO(3)` interpolation + tangent velocity matching (instead of ambient `rot6`) | High-value 3D upgrade / Future Work discussion point for Ch. 5. |

---

## 4. Prioritized Improvement Matrix & Master-Thesis Strategy

> **Critical Strategic Warning (Avoiding Scope Creep):**  
> As established in `plan_2026-12-15_thesis_completion_roadmap.md`, your thesis **already has strong, publishable results** (`unet630`/`dit630` crush baselines on 25-shape, 126-shape stress, and matched-length `L=4.0` active sensing). Do **not** restart a 3-week model-training loop unless it directly strengthens a core thesis claim! Instead, separate improvements cleanly into **3 Tiers**:

### Tier 0 — Zero-Retraining Inference & Bug Fixes (Doable in ~2–4 Hours, Immediate Free Gains!)
*Zero GPU training required; directly improves existing `dit630` / `unet630` / `lm630dit` checkpoints:*
1. **Fix `inpaint` overwrite bug** (`flow_matching_cond_particles_start.py:467-469`) → ensures every loader/eval script respects `model.start_inpaint`.
2. **Fix obstacle guidance to evaluate on `x1_hat = x + (1-t)*v`** instead of noisy `x` (`flow_matching_cond_particles_start.py:496`) → immediate obstacle-avoidance gain on `narrow_gate`/`diagonal_barrier` (and verify on `u_trap`).
3. **Add Conditioning KV-Caching** in `ParticleDiTFlowNetwork` & `ParticleCrossAttnFlowNetwork` → lossless wall-clock speedup across all `steps` × `n_candidates` (huge win on GPU timing Pareto Fig. 5!).
4. **Add Midpoint / Heun (RK2) ODE Solver + Interval CFG (`t in [0.15, 0.75]`)** → test locally in 5 minutes on the Phase 0.2 grid! Expected: **~2× faster inference** at equal or better Hellinger/`E_arclen` (e.g., `dit630` at `6–8` RK2 steps matching `16` Euler steps).

### Tier 1 — High-ROI Single Retraining Runs (ONLY If You Want 1 "Hero Model Upgrade" Before Writing — ~1–2 GPU Days Each)
Pick **at most ONE (or TWO)** of these if you and your advisor want an even stronger headline model chapter:
1. **`selfsup-v3` (Highest Thesis ROI!):** A 20–40M **DiT** single-pass generator with:
   - `start_inpaint` + `StartEmbedding` (fixes `Start Err = 0.458 -> 0.0`),
   - **Arc-length-weighted Sinkhorn + Fourier `ErgodicEnergy`** (fixes `3.40×` `E_arclen/E_param` cheating!),
   - Geometric augmentation + `FLAT2400` belief shapes,
   - **AdaLN-injected latent code `z`** + curve-space repulsive diversity loss (fixes `div=0.08` collapse).
   - *Why #1 ROI:* Gives you a **1-step (<5 ms GPU), start-conditioned, solver-free, arc-length-consistent** model that directly rivals multi-step CFM — a genuinely novel contribution ("Amortized Ergodic Flow") with zero dataset-generation dependency!
2. **`dit630-v2` (Clean SOTA Flow Matching Upgrade):** Same 40M DiT backbone upgraded with:
   - **Arc-length-weighted Sinkhorn ErgLoss** (`w_i = ds_i / sum(ds)`),
   - **Logit-Normal `t` sampling + EMA (`0.9995`) + Minibatch OT-CFM + QK-Norm**,
   - **Shortcut / MeanFlow** step-size conditioning `(t, d)` (for true **2–4 step** generation without `UNROLL-s8` instability!),
   - **Stratified particle sampling + `log_mu` feature + 4th particle channel `sdf(x,y)`** (fixes both active-sensing OOD drift AND arbitrary 2D obstacles including `u_trap`!),
   - Optional explicit **length-budget conditioning** with differentiable arc-length loss `lambda_len * (L(x1_hat) - L_target)^2`.
3. **(Only if keeping U-Net alongside DiT):** Fix `SinusoidalTimeEmbedding(1000 * t)` + zero-init `CrossAttentionBlock` + shrink `D4` from `4*D` (`1536`) to `2*D` (`768`, cutting U-Net from `87.5M` to `~30M`).

### Tier 2 — Document as Principled "Limitations & Future Work" (Thesis Chapter 5 — Do NOT Build Now)
- **Riemannian `SO(3)` / `SE(3)` Geodesic Flow Matching** (Chen & Lipman 2024; RFMP 2024; ReSeFlow 2025) replacing ambient `rot6d` linear interpolation in 3D.
- **Perceiver Resampler / Set-Transformer** particle encoder + hybrid Particle+Spectral (`phi_k`) conditioning.
- **Joint Primal-Dual Warm-Start ($\xi_0, \lambda_0$)** à la Flow-Opt (Idoko et al. 2026) predicting active SE(3) constraint multipliers for TSVEC.
- **Real-Time CBF Safety Filter (SafeFlowMatcher)** for dynamic/moving obstacles on hardware (MuJoCo / Franka Panda).

---

## 5. Recommended Next Step
1. **Immediate (Today/Tomorrow, 0 GPU):** Test **Tier 0** (KV-Cache + Heun/Midpoint RK2 + Interval CFG + `x1_hat` obstacle guidance + `inpaint` bug fix) locally on the Phase 0.2 & Phase 1.3 benchmarks — takes ~1–2 hours, requires zero retraining, and makes your existing frozen checkpoints (`dit630`, `unet630`) strictly faster and safer right before **GPU Job 1 & 2**!
2. **Decision with Advisor (or after 22:22 Claude Code Review):** Decide whether to freeze the trained weights now and finish in 2 weeks (`plan_2026-12-15_thesis_completion_roadmap.md`), OR run **one** targeted Tier-1 upgrade (**`selfsup-v3`** or **`dit630-v2` with arc-length Sinkhorn + MeanFlow/Shortcut + SDF**) as a dedicated "Architecture & Training Ablation" highlight in Chapter 4.
