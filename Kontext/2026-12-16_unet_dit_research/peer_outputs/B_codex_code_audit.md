# Track B — Code audit of U-Net and DiT flow matching

**Recommendation:** Freeze `unet630` and `dit630` as the existing baselines. Prioritize a controlled inference benchmark with conditioning caching, alternative integration schemes and CFG schedules. If there is capacity for one training ablation, investigate the coverage measure and augmentation consistency before introducing substantially more architectural complexity.

The prior deep-dive identifies several genuine opportunities, but overstates the number of bugs, makes unsupported causal claims, and mischaracterizes the solver-unrolling experiment.

**Scope and verification:** I audited the four complete Python files and prior analysis supplied in the question. I independently executed parameter-count calculations, embedding-variation calculations and a synthetic augmentation Monte Carlo using the available JavaScript execution tool. The session exposes no repository file reader independent of the terminal, which the question asks me to avoid. Consequently, I could not independently inspect the remaining files, checkpoint contents, database, job scripts, logs or evaluation implementation, or instantiate PyTorch models. Line references below refer to the supplied source and are approximate where indicated. Production flags are taken from the question. Empirical results quoted in the prior analysis remain unverified.

## 1. Verification table of the prior deep-dive's code claims

File abbreviations used throughout:

- **U** — `flow_matching_cond_particles_start.py`
- **D** — `flow_matching_cond_particles_dit.py`
- **R** — `flow_matching_runner_start.py`
- **E** — `ergodic_metric.py`
- **A** — `.collab/analysis_2026-12-15_learning_models_deep_dive.md`

| Prior claim | Still true? | Evidence | Impact | Comment |
|---|---|---|---|---|
| U-Net has 87.5M parameters | Yes | U:109–207, 258–293 | High | Calculated **87,494,018 trainable parameters**. |
| DiT has 40.0M parameters | Yes | D:104–210 | High | Calculated **39,954,818 trainable parameters** for depth 12, D=384. |
| U-Net has ~65M parameters in its bottleneck | Conditional | U:156–181 | High | Bottleneck proper has 52.54M. Including the third encoder stage gives 65.53M. |
| U-Net time embedding is broken | No | U:49–68, 346–352 | Medium | Low-frequency encoding with poor channel utilization. Time remains identifiable and learnable. |
| Half the U-Net frequencies have phase below 0.01 | Yes | U:53–65 | Medium | 96 of 192 frequency pairs have maximum phase below 0.01 rad. |
| DiT uses `1000*t` | Yes | D:78–101, 260 | Medium | Significantly different temporal inductive bias. |
| U-Net cross-attention lacks zero initialization | Yes | U:137–155 | Medium | Standard MHA initialization. Its contribution is active immediately. |
| DiT starts as an identity transformer with zero output | Yes | D:150–180, 214–240 | Medium | Self-attention and MLP gates, cross-attention output projections and final linear are zero-initialized. |
| U-Net downsampling blurs the anchored start | Overstated | U:182–207, 467–515 | Low–medium | Coarse features can lose local information. The full-resolution skip and explicit start pin remain. |
| `start_inpaint` is silently overwritten | **No, fixed** | U:465–470 | None | Current expression correctly combines explicit and checkpoint-derived flags using `or`. |
| Obstacle repulsion uses noisy `x` | Yes | U:488–498 | Medium | A design choice worth testing against endpoint guidance. No demonstrated improvement yet. |
| Existing generic guidance uses `x1_hat` | Partially | U:499–508 | Medium | It uses an endpoint estimate, but does not restore the pinned start before evaluating the guide. |
| Particle tokens and K/V are recomputed each step | Yes | U:148–153, 318–325, 473–486; D:133–140, 264–271 | High | Substantial avoidable work, especially for repeated candidates from one conditioning cloud. |
| K/V caching is mathematically equivalent | Conditional | Same | High | Valid for fixed conditioning and evaluation mode. Floating-point kernels can produce small differences. |
| Uniform time sampling | Yes | U:346–352 | Medium | Standard valid CFM formulation. Alternative sampling changes the optimization objective unless corrected. |
| No EMA | Yes | R:355–490 | Medium | No moving-average parameter copy or update in the supplied training loop. |
| Independent Gaussian coupling | Yes | U:346–352 | Medium | Valid CFM coupling. Its contribution to observed few-step degradation is unproven. |
| Euler only, CFG throughout | Yes for CFM | U:440–515 | High | Diffusion checkpoints dispatch to a separate sampler. |
| Interval CFG saves ~40% inference FLOPs | Overstated | U:456–488 | Medium | Guidance active for 60% of steps reduces ideal branch evaluations by ~20%. |
| Eight-step unroll means eight Euler integration steps during training | **False** | E:159–175, 199–207, 268–292 | High | The unroll operates on the predicted endpoint using a downstream differentiable solver. |
| Unroll failure caused by Euler discretization overfitting | Unsupported | E:268–292 | High | The proposed explanation follows from the incorrect interpretation above. |
| Sinkhorn uses uniform spline-parameter weights | Yes | E:94–125 | High, conditional | Appropriate for uniform parameter-time execution. Potential mismatch for constant-speed execution. |
| Fourier coverage uses uniform spline-parameter weights | Yes | E:70–73 | High, conditional | Same distinction applies. |
| Arc-length weighting is a six-line fix | Misleading | E:70–73, 94–125, 268–292 | Medium | Basic weights are simple. Robust endpoint quadrature, degeneracy handling, gradients and solver consistency require testing. |
| Tokenizer is pointwise | Yes | U:78–107 | Medium | Set-level integration happens subsequently in cross-attention. |
| `mu` is one of 193 input channels | Yes | U:87–105 | Medium | Channel count alone does not establish that the trained network ignores density. |
| Uniform support sampling misses narrow peaks | Plausible and quantifiable | R:108–141 | High for broad support | Probability depends on relative peak area and the thresholded support. |
| No native obstacle input in these 2D backbones | Yes | U:309–332; D:254–271 | Medium | Obstacle handling is external to these forward methods. |
| No learned multiplier output | Yes | U:329–332; D:269–271 | Medium | Both return `(velocity, None)`. |
| Self-supervised model architecture, diversity collapse and training omissions | Unverified | A:§1, §2.6 | Potentially high | Source and evaluation files unavailable in this session. |
| 3D architecture and empirical claims | Unverified | A:§1, §2.7 | Out of scope | Do not use this audit to substantiate those claims. |
| DiT's observed advantage is caused by time encoding and bottleneck size | Unsupported | U:49–207; D:78–240 | High for thesis interpretation | Too many simultaneous differences for causal attribution. |

### How much of the U-Net time embedding actually varies?

At `D=384`, the embedding has 192 frequency pairs:

\[
\omega_i=10^{-4i/191},\qquad i=0,\ldots,191.
\]

For \(t\in[0,1]\), every channel is monotonic, with total variation

\[
\Delta_{\sin,i}=\sin(\omega_i),\qquad
\Delta_{\cos,i}=1-\cos(\omega_i).
\]

I evaluated these expressions directly.

| Minimum variation across the complete flow | Sine channels | Cosine channels | Total |
|---|---:|---:|---:|
| Mathematically nonzero | 192 | 192 | 384/384 |
| >0.001 | 144 | 65 | 209/384 |
| >0.01 | 96 | 41 | 137/384 |
| >0.1 | 48 | 17 | 65/384 |

Source: U:49–68.

Approximately **64% of channels vary by less than 0.01** across the entire flow. The largest angular frequency traverses only one radian, approximately 0.159 cycles.

The weakest cosine channels are effectively constant at common floating-point precisions. Around one, approximately 19 cosine channels have variation below half the spacing to the next smaller FP32 number. Reduced precision can exacerbate this, depending on actual autocast operation dtypes.

Nevertheless, the highest-frequency sine channel alone is injective on the entire interval. The subsequent MLP can learn nonlinear functions of time. The encoding provides a smooth, highly redundant representation with limited explicit bandwidth.

**Verdict:** Calling this a bug is unjustified. A controlled comparison of time scales \(1,10,100,1000\) is warranted. Changing the scale on an already-trained checkpoint would invalidate its learned time representation.

## 2. New findings

### 2.1 Architecture and parameter allocation

I independently calculated trainable parameter counts from the supplied constructors, including biases and affine normalization parameters and excluding the frozen Fourier projection.

For example, a U-Net residual block with input width \(I\), output width \(O\), and conditioning width \(D\) contains

\[
(3I+1)O+(3O+1)O+4O+2O(D+1)
\]

parameters, plus \((I+1)O\) when the residual requires projection.

#### U-Net — `D=384`, `nxi=25`, `nd=2`

| Module | Trainable parameters |
|---|---:|
| MPD input embedding | 3,456 |
| Learned positional embedding | 9,600 |
| Time MLP | 590,976 |
| Start embedding | 160,512 |
| Particle tokenizer | 223,104 |
| Null token | 384 |
| Encoder 1 | 1,182,720 |
| Encoder 2 | 3,545,856 |
| Encoder 3 | 12,989,952 |
| Bottleneck residual blocks combined | 30,695,424 |
| Bottleneck self-attention + norm | 9,446,400 |
| Bottleneck cross-attention | 12,401,664 |
| Decoder 1 | 9,444,096 |
| Decoder 1 cross-attention | 3,251,712 |
| Decoder 2 | 2,510,208 |
| Decoder 2 cross-attention | 888,576 |
| Flow head | 149,378 |
| **Total** | **87,494,018** |

Source: U:49–225, 258–293.

The frozen Gaussian projection adds 192 stored parameters.

The two bottleneck residual blocks, self-attention and bottleneck cross-attention account for **60.1%** of trainable parameters. Adding encoder 3 raises this to **74.9%**.

The architecture is particularly expensive in particle processing. The bottleneck first projects every particle from 384 to 1536 dimensions, applies another 1536-wide linear layer, and then performs the MHA key/value projections at width 1536.

For 256 particles, the bottleneck K/V preparation alone requires approximately

\[
256(384\cdot1536+3\cdot1536^2)
\approx1.96\text{ billion MACs}
\]

per sample and forward pass, excluding normalization, nonlinearities and attention products.

That is unusually expensive for seven trajectory queries. It strengthens the case for caching and for testing a narrower bottleneck.

#### DiT — `D=384`, depth 12, six heads

| Module | Trainable parameters |
|---|---:|
| Convolutional input embedding | 2,688 |
| Fixed positional embedding | 0 |
| Time MLP | 246,528 |
| Start embedding | 160,512 |
| Particle tokenizer | 223,104 |
| Null token | 384 |
| Self-attention per block | 591,360 |
| Cross-attention + affine norm per block | 592,128 |
| MLP per block | 1,181,568 |
| adaLN modulation per block | 887,040 |
| **One complete block** | **3,252,096** |
| All 12 blocks | 39,025,152 |
| Final layer | 296,450 |
| **Total** | **39,954,818** |

Source: D:104–240.

DiT's twelve K/V projections require approximately

\[
12\cdot256\cdot2\cdot384^2
\approx906\text{ million MACs}
\]

per sample and forward pass.

The U-Net's bottleneck K/V preparation alone therefore exceeds twice the corresponding projection work across all twelve DiT blocks. Actual latency depends on GPU utilization and memory behavior.

#### U-Net sequence geometry

Source: U:109–135, 156–207.

The encoder lengths follow the standard stride-two, padding-one, kernel-three rule:

\[
25\rightarrow13\rightarrow7.
\]

The downsampled feature centers naturally correspond to original sequence indices \(0,2,\ldots,24\), then \(0,4,\ldots,24\).

The decoder uses `F.interpolate(..., align_corners=False)`. For the 7→13 interpolation, the interior source coordinate is

\[
u(j)=(j+0.5)\frac7{13}-0.5.
\]

The natural stride-aligned source coordinate would be \(j/2\). These mappings differ by up to approximately 0.23 coarse-grid positions before edge handling. The second interpolation introduces a similar discrepancy.

This is a plausible alignment issue near sharp turns and boundaries. It does not erase the first control point, because the encoder retains full-resolution skip features and the sampler explicitly restores the start.

A simple ablation is `align_corners=True`, which aligns these particular odd-length grids exactly. That should be tested during retraining because existing weights have adapted to the current interpolation.

Other architectural details:

- All production U-Net GroupNorm layers use eight groups, corresponding to 48, 96 or 192 channels per group. Normalization mixes trajectory positions within each group. U:114–120.
- The residual block applies SiLU **after** residual addition. Even with a zero residual branch, it produces `SiLU(x)` rather than an identity mapping. U:125–135.
- FiLM projections are zero-initialized. The convolutional residual branches, self-attention, cross-attention and final velocity projection remain active at initialization. U:114–120, 137–155, 209–216.
- The U-Net requests attention weights by default and discards them. Adding `need_weights=False` is a low-risk performance experiment for all four MHA calls. U:151–153, 189–194.

#### DiT initialization and conditioning

Source: D:104–180, 193–240, 254–271.

The DiT cross-attention block is ungated by adaLN. Its output projection is zero-initialized, and subsequent updates permit conditioning to enter without an explicit time-dependent gate.

Additional differences include:

- No explicit query/key normalization.
- No rotary embeddings.
- Fixed sinusoidal trajectory positions.
- Kernel-three convolutional input embedding without U-Net's immediate LayerNorm.
- Zero-initialized final velocity projection.
- Time conditioning through a 256-dimensional frequency embedding, compared with U-Net's 384-dimensional representation.

A subtle optimization difference arises from the zero final layer. On the first backward pass, gradients reaching earlier DiT layers through that final linear are zero. The output head must begin learning before the backbone receives a signal. Additional zero-initialized gates delay parts of the internal learning process further.

This is intentional, but it affects early-training comparisons, especially short proxy runs.

**A useful matched-capacity experiment:** Change U-Net's `D4` from 1536 to 768 while retaining `D=384`, the same tokenizer and the same sequence resolutions. My count gives **38,212,226 trainable parameters**, approximately 4.4% fewer than the current DiT. The prior estimate of ~30M is inaccurate for that specific modification.

### 2.2 Conditioning quality

#### Spatial Fourier bandwidth

Source: U:70–105.

The particle tokenizer uses 96 random frequency vectors \(W_j\in\mathbb R^2\), with each component approximately distributed as \(\mathcal N(0,1)\). Because the projection includes \(2\pi\), the absolute component corresponds directly to cycles across one unit axis.

| Quantity | Expected value |
|---|---:|
| Absolute cycles along one coordinate | 0.798 |
| Radial frequency magnitude | 1.253 |
| Fraction exceeding two cycles along one axis | 4.55% |
| Fraction exceeding three cycles along one axis | 0.27% |
| Expected channels exceeding three cycles among 96 along one axis | 0.26 |

This is a low-frequency spatial encoding. The expected normalized similarity of the random Fourier features at separation \(r\) is

\[
k(r)=\exp(-2\pi^2r^2).
\]

Thus \(k(0.05)\approx0.952\), and \(k(0.02)\approx0.992\).

Nearby points produce similar initial feature vectors. Nonlinear MLPs and attention can still learn localization, so these numbers establish an inductive bias rather than an absolute resolution limit.

The start embedding, by comparison, explicitly contains frequencies from 0.5 to 64 cycles per axis through \(2^i\pi\). U:229–247.

That is a substantial asymmetry between the resolution available for the start and the resolution directly provided for the conditioning density. A multi-scale particle encoding with scales 1, 4 and 16 is worth testing.

#### `mu` is present, but its effective influence needs measurement

Source: U:87–105; R:119–141, 181–195.

At initialization, the 96 sine/cosine pairs have total squared feature norm exactly 96. The scalar \(\mu\in[0,1]\) contributes at most one additional unit.

With similarly distributed initial linear weights, the density feature contributes at most approximately \(1/97\) of expected input projection variance for a peak particle, and less for low-density particles.

The network can amplify this feature during training. A cheap checkpoint diagnostic would be considerably more informative than counting channels:

1. Hold coordinates, initial noise and start fixed.
2. Replace all `mu` values by their mean.
3. Independently permute `mu` among the coordinates.
4. Compare velocity changes over time and final coverage degradation.

These interventions separate information provided by spatial support from information provided by density contrast.

#### Sampling and normalization

Source: R:108–141, 181–195; E:76–91, 108–125.

The loader normalizes each density to maximum one. Consequently:

- Global multiplicative density scale is discarded.
- Relative local density contrast is preserved.
- Neither total mass nor support area is explicitly provided as a global feature.
- Global characteristics can still be inferred statistically from the particle set.
- Ergodic targets normalize particle weights by their sum for uniform sampling.

For a normalized coverage objective, invariance to global density scale is generally desirable. For active sensing, absolute uncertainty or remaining information mass might contain useful decision information. That would require a separately defined conditioning variable.

Uniform sampling is performed **with replacement** from grid cells exceeding `1e-5`, followed by subpixel jitter. It is not stratified sampling.

For a peak occupying fraction \(q\) of the thresholded support,

\[
P(\text{zero samples})=(1-q)^{256}.
\]

| Peak area relative to support | Expected particles | Probability of missing peak |
|---|---:|---:|
| 0.1% | 0.256 | 77.4% |
| 0.5% | 1.28 | 27.7% |
| 1% | 2.56 | 7.6% |
| 2% | 5.12 | 0.57% |

This is a stronger argument for investigating particle sampling than the raw `mu` channel count.

**Important correction to the prior proposal:** A 50/50 uniform-density mixture requires proposal-aware importance weights.

If

\[
q(x)=0.5u(x)+0.5p(x),
\]

then target weights should be proportional to \(p(x)/q(x)\), normalized across samples. Neither existing `weighted_target=True` nor the current density-sampling branch implements that mixture correction. Simply changing particle sampling while keeping the existing ergodic weighting would bias the training target.

A low-effort alternative is the already-supported `--sample_mode density`, followed by an explicit comparison of narrow-peak coverage and broad-support performance.

#### CFG retains the start, intentionally

Source: U:309–326, 350–368, 456–488; D:254–271.

Only particle tokens are replaced by the learned null token. Both CFG branches receive the same start embedding and, when inpainting is enabled, the same pinned control point.

The resulting guidance operator is approximately

\[
v(x,t\mid p_0)+w
\left[v(x,t\mid p_0,\rho)-v(x,t\mid p_0)\right].
\]

This is appropriate when the start represents a mandatory feasibility condition.

A useful optimization follows from the null-token implementation. All null particle tokens are identical, so their projected keys and values are identical. Attention over that sequence returns the same value independently of query. In evaluation mode, the null cross-attention contribution can therefore be represented by one null token or a precomputed projected value, subject to numerical equivalence testing.

### 2.3 Training and augmentation

#### Clipping can introduce substantial distribution distortion

Source: R:64–105, 432–447 and CLI augmentation defaults around R:830–850.

The effective runner defaults are:

- Rotation ±20°.
- Scale 0.75–1.25.
- Translation ±0.08 per axis.
- Flip probability zero.
- Independent Gaussian coordinate noise with standard deviation 0.015.

The function's standalone defaults differ from the CLI defaults. The training loop explicitly passes the CLI values.

The transformation rotates and scales relative to the trajectory control-point centroid, applies translation and optional reflection, adds independent coordinate noise to trajectories and particles, and clips each to the unit square.

I simulated **10,000 synthetic examples per scenario**, with 25 control points, 256 particles, the stated defaults and a fixed pseudorandom seed. Control points and particles were independently uniform within the indicated square. The transform used the control-point centroid. These are geometric sensitivity estimates, not measured database rates.

| Synthetic support | CPs clipped | Particles clipped | Examples with ≥1 clipped CP | Examples with ≥1 clipped particle |
|---|---:|---:|---:|---:|
| Full unit square | 13.19% | 13.49% | 72.22% | 88.40% |
| Centered square `[0.2,0.8]²` | 0.008% | 0.016% | 0.21% | 2.48% |

The dependence on shape extent is enormous. A single global clipping percentage would hide exactly the distinction relevant to broad belief densities.

The production database may contain spatially correlated control points, nonuniform supports and different centroids. Actual rates require direct measurement per shape family.

There is also a subtle distinction regarding `mu`. Retaining relative density values under a common invertible similarity transformation is reasonable because the scale Jacobian is constant and normalized weights cancel it. The problematic operations are independent jitter and clipping, especially when many particles collapse onto a boundary.

Under clipping, the conditioning cloud acquires artificial mass along borders. Control-point clipping also changes the B-spline geometry in a way that generally differs from clipping the rendered curve.

**Recommended diagnostic:** Record clipping rates before `torch.clamp`, separate control points and conditioning particles, and additionally record the fraction of total particle weight clipped.

For production ablation, prefer rejecting or reducing transformations that violate domain bounds. Preserve the existing transformation distribution as closely as possible and report the resulting effective rotation and scale distributions.

#### Target noise also changes the conditioned start

Source: R:91–103; U:353–363.

The training target receives Gaussian noise on every control point, including index zero. The start is subsequently extracted from this perturbed trajectory.

This is internally consistent, but changes the start distribution and injects independent noise into neighboring control-point differences. With coordinate noise standard deviation 0.015, the standard deviation of noise in a first difference becomes approximately 0.0212 per coordinate.

The effect is particularly relevant for smooth spline targets and early motion from the pinned start.

A cheap ablation is `noise_std=0`, followed by a version that jitters particles and control points separately with different magnitudes.

#### The ergodic objective also trains the null CFG branch

Source: U:350–388.

The conditioning dropout mask affects the model input. The subsequent ergodic loss still receives the actual particle batch for every sample, including dropped examples.

This means the null branch is evaluated against target-specific coverage objectives unavailable in its conditioning.

CFM itself intentionally trains a marginal field on dropped examples. The extra nonlinear coverage loss, however, can change the null branch's compromise and thereby affect extrapolation at CFG weights greater than one.

This is a genuine, previously overlooked interaction. Its practical magnitude is unknown.

I would test excluding dropped examples from the auxiliary loss while normalizing by the number of retained examples, keeping standard CFM supervision for every example.

#### `lambda_erg=630` requires gradient-based interpretation

Source: U:367–388; E:275–292; R:450–493.

For the supplied production configuration,

\[
L=L_{\mathrm{CFM}}+630\,\mathbb E[t^2 S(\hat x_1,\rho)].
\]

For uniform time sampling, \(\mathbb E[t^2]=1/3\). If the raw Sinkhorn error were independent of time, its expected effective scalar multiplier would be 210.

Illustrative values:

| Raw, unramped Sinkhorn error | Approximate weighted contribution |
|---:|---:|
| 0.0001 | 0.021 |
| 0.001 | 0.210 |
| 0.005 | 1.050 |
| 0.010 | 2.100 |

These are scale examples, not observations.

The more important point is the velocity-gradient chain rule:

\[
\frac{\partial L_{\mathrm{erg}}}{\partial v_t}
\propto630\,t^2(1-t)\nabla_{\hat x_1}S.
\]

The explicit multiplier peaks at \(t=2/3\), with maximum approximately 93.3. It vanishes at both endpoints. Meanwhile, averaging the CFM MSE over 24 free two-dimensional control points produces a per-coordinate factor \(2/48\), before batch averaging.

The relative gradient influence depends on the discrepancy gradient, reduction conventions, model Jacobian and gradient clipping.

Log the following on fixed diagnostic minibatches:

- Raw and weighted loss components.
- Separate CFM and auxiliary gradient norms.
- Gradient cosine similarity.
- Fraction of updates exceeding the clipping threshold.
- Each quantity binned by time.

Without these measurements, describing 630 as excessive or insufficient would be speculative.

#### The inpainted endpoint is handled correctly during training

Source: U:359–385.

With inpainting enabled:

1. The input state has control point zero set to the conditioned start.
2. CFM supervision excludes that position.
3. The endpoint estimate explicitly restores it before coverage evaluation.

The generic inference guide does not implement the third step consistently. That is a more concrete issue than the obsolete overwrite report.

#### Float32 comments do not guarantee float32 execution

Source: R:444–457; E:234–260.

The entire loss function executes within a bfloat16 autocast region. The ergodic metric calls `cps.float()` and `particles.float()`, but does not create an autocast-disabled region.

Explicit FP32 inputs alone do not guarantee FP32 execution for autocast-eligible matrix operations such as spline rendering through `einsum`.

The exact Sinkhorn dtypes depend on the execution environment and GeomLoss internals. I would instrument intermediate dtypes and compare values and gradients against a fully FP32 reference. A nested autocast-disabled region around rendering, Sinkhorn and unroll would make the intended precision explicit.

This is especially relevant to the RTX 2070 SUPER experiment because Turing lacks native BF16 tensor-core acceleration.

#### Coverage measure and unroll

Source: E:70–125, 199–207, 268–292.

The current coverage measure treats each sampled spline parameter as equally important. For execution at constant speed, a natural alternative uses segment lengths

\[
d_i=\|x_{i+1}-x_i\|,
\]

with trapezoidal node weights

\[
w_0=d_0/2,\quad
w_i=(d_{i-1}+d_i)/2,\quad
w_{T-1}=d_{T-2}/2,
\]

followed by normalization.

A robust implementation needs handling for near-zero total length and gradients near coincident points. Test both direct weight gradients and a detached-weight variant as a diagnostic.

Arc-length weighting changes the physical interpretation of the objective. If dwell time is meaningful, the existing parameter-time measure can be appropriate. If the evaluator resamples to constant speed, the arc-length objective is better aligned.

The unroll deserves separate treatment. The supplied implementation calls `SolverUnroll` on \(\hat x_1\) and computes a spectral discrepancy over downstream refinement states. It hardcodes 128 unroll rendering points independently of the outer `erg_pts` setting.

Its failure could reflect disagreement between metrics, insufficient gradient information, optimization difficulty, solver mismatch or an inappropriate relative weight. It provides no direct evidence against few-step flow distillation.

### 2.4 Sampler

#### Euler, CFG and computational accounting

Source: U:440–515.

The sampler uses

\[
t_k=k/N,\quad k=0,\ldots,N-1,
\]

with \(N\) explicit Euler updates. It never evaluates the velocity exactly at \(t=1\).

CFG is implemented as one forward pass over a concatenated batch of size \(2B\).

For fair benchmarks, distinguish:

- Sequential network evaluations.
- Total candidate-branch evaluations.
- End-to-end latency.
- Peak memory.
- Result quality.

| Integrator | Steps | Sequential evaluations | Candidate-branch evaluations with full CFG |
|---|---:|---:|---:|
| Euler | 16 | 16 | 32 |
| Midpoint | 8 | 16 | 32 |
| Heun | 8 | 16 | 32 |
| Euler | 8 | 8 | 16 |

Eight midpoint steps do not automatically provide a speedup over sixteen Euler steps. They improve the formal integration order at equal evaluation count.

For interval guidance over `[0.15,0.75]`, an implementation that genuinely skips null evaluation outside the interval requires about \(1.6N\) branch evaluations instead of \(2N\). That is approximately **20%** theoretical savings.

Changing `cfg_weight` alone does not save computation in the existing implementation.

#### Conditioning caching

Source: U:148–153, 318–325, 440–486; D:133–140, 264–271.

There are three levels of possible reuse:

1. Cache particle tokenizer output per conditioning cloud.
2. Cache per-layer projected keys and values.
3. Share conditional K/V across candidates and simplify the identical-token null branch.

For a single conditional cloud, storing DiT K/V at FP16 requires approximately

\[
12\cdot2\cdot256\cdot384\cdot2
=4.5\text{ MiB}.
\]

For U-Net, the three cross-attention resolutions require approximately

\[
2\cdot256\cdot(1536+768+384)\cdot2
=2.625\text{ MiB}.
\]

These estimates exclude intermediate tensors and possible materialization of expanded batches.

I would implement DiT first because its key/value projections are explicit. U-Net requires carefully preserving `nn.MultiheadAttention`'s own packed projections, biases, head layout and normalization.

The cache must distinguish a shared conditioning cloud from a batch containing genuinely different targets. Unconditional sharing across arbitrary batch entries would silently generate trajectories for the wrong density.

#### Guidance and obstacle handling

Source: U:488–535.

Three details deserve attention:

1. **Start consistency.** The guide computes `x + (1-t)*v` without restoring control point zero. Its velocity is unsupervised under inpainting, so the guide can receive an incorrect start.
2. **Gradient normalization.** Generic guidance uses the RMS of all velocity and gradient coordinates, including the pinned coordinate. Large values there can affect updates to every free control point.
3. **Final polishing.** Obstacle polishing runs before the final hard start assignment. If polishing moves control point zero, setting it back can reintroduce a clearance violation on the first spline segment.

The third issue requires inspecting `polish_out_of_obstacle` before classifying it as a confirmed defect.

Obstacle guidance directly scales the raw repulsion gradient, while generic guidance normalizes the gradient relative to velocity RMS. Their numerical weight values therefore have different meanings.

Another few-step effect follows from the left-endpoint Euler grid. With `obstacle_t_start=0.3`, the maximum quadratic ramp actually reached is approximately:

| Euler steps | Maximum applied ramp |
|---:|---:|
| 2 | 0.082 |
| 4 | 0.413 |
| 8 | 0.675 |
| 16 | 0.829 |
| 100 | 0.972 |

Consequently, obstacle performance can deteriorate at low step counts partly because guidance is weaker, independently of integration accuracy.

#### Input validation and diffusion dispatch

Source: U:393–448; R:700–720, 900–940 approximately.

The shared sampler defaults to `nxi=20`, while the production checkpoints use 25. It should derive dimensions from the model unless explicitly supplied and validate them.

It also lacks explicit validation for `steps > 0`, compatible particle batch size and compatible start batch size. A prebatched input with leading size greater than one and different from `num_samples` will fail later in the forward pass.

Diffusion dispatch forwards some guidance options, but omits several arguments accepted by the common CFM sampler, including the obstacle weight, obstacle start time, generic guide start time and polishing settings. Whether the diffusion implementation supports these options requires its source.

### 2.5 Training reproducibility and comparison fairness

Source: R:210–250, 278–320, 355–490, 687–790.

The supplied runner has several scientifically relevant limitations:

- No explicit seed control in the shown CLI or run initialization.
- No quantitative validation loop in `train()`.
- Holdout particles are sampled once for visualization.
- No recorded RNG states in the shown checkpoint dictionaries.
- Intermediate and final checkpoint metadata omit several critical configuration values, including the actual ergodic metric and Sinkhorn blur/scaling.
- Resume restores optimizer and scheduler state but does not validate all data, augmentation and coverage settings.
- A mid-epoch emergency save records the current epoch, and resume begins at the following epoch. Remaining batches of the interrupted epoch are skipped.
- There is no explicit training/validation disjointness check by density identity. The loader acknowledges multiple trajectories per density.
- Density grids are duplicated per database row even when multiple rows share a density. At 128² FP32 values, each duplicate costs 64 KiB of GPU memory.

One additional CLI issue is especially concrete: the runner defaults to `D=256` and `dit_heads=6`. DiT requires `D % n_heads == 0`. Therefore `--backbone dit` with otherwise default options fails the attention width assertion. Production `D=384` is unaffected.

A thesis comparison should distinguish the best existing complete systems from matched-capacity backbones. The current checkpoints differ in parameter count, initialization, time encoding, trajectory position encoding, input normalization, attention design and depth. Their results support an end-to-end systems comparison. They cannot isolate the effect of replacing convolutions with transformers.

## 3. Ranked improvement list

LOC estimates refer to implementation work, excluding extensive benchmark code.

### A. Bug fixes and correctness safeguards

| Rank | Change | File:line | Expected effect | Retraining? | LOC | Risk | Cheap test |
|---:|---|---|---|---|---:|---|---|
| 1 | Restore pinned start in endpoint guidance and restrict guidance normalization to free coordinates | U:499–508 | Consistent guide evaluation | No | 10–20 | Low | Spy guide checks start at every call |
| 2 | Validate sampler dimensions, positive step count and batch compatibility | U:393–455 | Eliminate ambiguous failures | No | 15–25 | Low | Shape matrix including singleton and invalid batches |
| 3 | Validate DiT width/head divisibility in CLI and provide compatible defaults | R:810–930; D:107–110 | Make default DiT invocation valid | No | 5–10 | Low | Construct default U-Net and DiT |
| 4 | Explicitly disable autocast around coverage calculations where FP32 is intended | R:444–457; E:234–260 | Remove precision ambiguity | New training to change learned weights | 8–20 | Medium | Compare FP32 reference losses and gradients |
| 5 | Verify constrained start during polishing and recompute clearance after final pin | U:518–535 | Prevent invalid obstacle success reports | No | 15–40 | Medium | Start adjacent to obstacle, dense spline collision check |
| 6 | Save complete configuration, effective model flags and RNG states | R:278–320, 386–405, 740–790 | Reproducible experiments | No for future runs | 30–60 | Low | Save/load round trip and resume test |
| 7 | Add density-level split overlap checks | R:148–204 | Detect possible leakage | Only if overlap exists | 15–30 | Low | Compare canonicalized density parameters |
| 8 | Preserve interrupted-epoch progress or explicitly replay the incomplete epoch | R:400–490 | More consistent resume behavior | No | 20–50 | Medium | Interrupt after known minibatch |

The old inpainting overwrite needs a regression test, with no change to the current expression.

### B. Zero-retrain inference changes

| Rank | Change | File:line | Expected effect | Retraining? | LOC | Risk | Cheap test |
|---:|---|---|---|---|---:|---|---|
| 1 | Set `need_weights=False` for discarded MHA weights | U:151–153, 189–194 | Reduced overhead, possible optimized attention path | No | 2–5 | Low | Compare fixed-input outputs and timing |
| 2 | Add actual conditional-only execution for `cfg_weight=1` | U:456–488 | Avoid null branch when unused | No | 15–25 | Low | Compare to original CFG=1 |
| 3 | Cache particle tokens and DiT K/V | D:133–140, 254–271; U:473–486 | Potentially substantial latency reduction | No | 60–120 | Medium | Per-layer and final-trajectory equivalence |
| 4 | Cache U-Net particle projections and MHA K/V | U:137–155, 182–207 | Remove exceptionally expensive repeated particle work | No | 100–180 | Medium | Verify all three cross-attention resolutions |
| 5 | Benchmark Euler against midpoint and Heun at matched evaluations | U:473–515 | Better quality per evaluation if field curvature warrants it | No | 40–80 | Medium | NFE 4, 8, 16, 32 |
| 6 | Sweep constant and interval CFG | U:473–488 | Potential quality, diversity and latency improvement | No | 20–40 | Low | Paired CFG 1, 1.5, 2 and interval 2 |
| 7 | Compare obstacle guidance on pinned endpoint versus current state | U:488–508 | Potential better avoidance | No | 15–30 | Medium | Matched obstacle scenarios, fixed initial noise |
| 8 | Test nonuniform integration grids with correct per-step `dt` | U:440–515 | Redistribute integration effort | No | 15–30 | Medium | Compare at equal evaluation count |
| 9 | Simplify null attention to a single identical token | U:318–325; D:264–271 | Reduced CFG conditioning overhead | No | 20–60 | Medium | Compare null velocity across random inputs |

For caching, benchmark the complete call including cache creation. Report single-candidate and multi-candidate latency separately.

### C. Retrain-required changes

| Rank | Change | File:line | Expected effect | LOC | Risk | Cheap test |
|---:|---|---|---|---:|---|---|
| 1 | Compare parameter-time and arc-length coverage under the actual execution protocol | E:70–125, 234–292 | Better alignment with constant-speed evaluation | 40–90 | Medium | Fixed-checkpoint metric correlations and finite-difference gradients |
| 2 | Reduce clipping through bounded augmentation and separate particle/CP noise | R:64–105 | Cleaner target geometry | 40–90 | Medium | Measure weighted clipping by shape family |
| 3 | Exclude dropped conditioning examples from auxiliary coverage loss | U:350–388 | Cleaner CFG null field | 15–30 | Medium | Compare null-field sensitivity and CFG sweeps |
| 4 | Shrink U-Net bottleneck to `2*D` | U:156–181 | 38.21M matched-capacity U-Net | 5–15 | Medium | Short matched-budget training |
| 5 | U-Net time-scale ablation | U:49–68 | Improved temporal expressiveness if needed | 5–15 | Low | Compare scales 1, 10, 100 first |
| 6 | EMA with update-count-aware decay | R:355–490, 740–790 | Potential smoother checkpoint performance | 30–60 | Low | Evaluate raw and EMA weights from one run |
| 7 | Density sampling or proposal-corrected mixed sampling | R:108–141; E:76–125 | Better narrow-peak coverage | 30–90 | Medium | Synthetic mixture and effective sample size |
| 8 | Multi-scale particle RFF and separate density feature projection | U:70–105 | Increased spatial and density sensitivity | 25–60 | Medium | Narrow and unequal-weight two-mode targets |
| 9 | Zero-initialized U-Net attention output projections and/or head | U:137–155, 209–216 | More controlled initialization | 5–15 | Medium | Initialization activations and early loss curves |
| 10 | DiT QK normalization, separately from time-distribution changes | D:104–140 | Potential attention stability improvement | 15–35 | Medium | Log attention logits and gradient norms |
| 11 | Alternative time sampling | U:346–352 | Redistribute training emphasis | 10–25 | Medium | Compare time-binned errors and few-step quality |

All changes in this last table require training to establish their effect.

I would defer minibatch OT coupling across unrelated densities. Matching Gaussian noise to targets across different conditioning examples can change the source distribution conditional on each density. Any OT experiment should explicitly preserve the joint target-condition pairing and investigate the resulting conditional source distribution.

I would also defer simultaneous introduction of MeanFlow, SDF conditioning, new density sampling, additional constraint losses and a new architecture. Such a run would have limited diagnostic value even if successful.

## 4. Local experiment plan

### 4.1 Hardware feasibility

The RTX 2070 SUPER has 8 GB of VRAM. A lower bound for FP32 AdamW storage is approximately 16 bytes per trainable parameter, covering weights, gradients and two moment tensors.

| Model | Parameters | Approximate persistent training tensors |
|---|---:|---:|
| Current U-Net | 87.49M | 1.30 GiB |
| Current DiT | 39.95M | 0.60 GiB |
| Narrow U-Net | 38.21M | 0.57 GiB |

These figures exclude activations, optimizer temporaries, CUDA workspace, particle tensors, evaluation data, density grids and coverage-loss allocations.

A single `(256,256,1536)` bottleneck particle tensor occupies 192 MiB in FP16 or 384 MiB in FP32. Multiple intermediate activations and backward tensors must coexist. Production batch size 256 should therefore not be assumed feasible.

The runner also keeps the training density stack on the GPU. Its memory requirement is

\[
M_{\mathrm{grid}}=65,536\cdot N_{\mathrm{train\ rows}}\text{ bytes}.
\]

For 10,000 rows this alone consumes approximately 625 MiB.

I would begin with:

| Configuration | Initial microbatch | Target effective batch | Accumulation |
|---|---:|---:|---:|
| U-Net 384 | 4–8 | 256 | 32–64 |
| DiT 384 | 8–16 | 256 | 16–32 |
| Narrow U-Net | 8–16 | 256 | 16–32 |

These are starting estimates, not verified maximum batch sizes.

Use native FP16 autocast with gradient scaling where suitable, keeping sensitive coverage calculations in FP32. Alternatively start with FP32 for correctness testing. The supplied runner requires changes for FP16 scaling and gradient accumulation. Unscale gradients before clipping, and clip once per effective optimizer update.

The principal risk is that changing precision and microbatching makes local training a slightly different experiment. Clearly label local proxy runs and preserve reference evaluations of the original checkpoints.

### 4.2 Wall-clock estimation

A defensible absolute 180-epoch estimate cannot be extracted from the supplied source alone. The actual row count, production copies per shape, throughput and GPU timing logs are missing.

The runner's dataset construction implies

\[
N_{\text{epoch}}=\sum_i C_i,
\]

where \(C_i\) is the replicated count for database row \(i\), including the plain-shape oversampling factor.

Without accumulation, the number of optimizer updates is

\[
180\left\lceil N_{\text{epoch}}/256\right\rceil.
\]

With accumulation, measure seconds per effective batch including online particle sampling, augmentation, Sinkhorn, backward, clipping and optimizer update.

The approximate full-run duration is

\[
T_{180}\approx180\frac{N_{\text{epoch}}}
{\text{measured examples/second}}+T_{\text{overhead}}.
\]

The following table illustrates how strongly the copied dataset size affects feasibility. These are conditional arithmetic examples, with no measured throughput implied.

| Samples per epoch | 100 examples/s | 250 examples/s | 500 examples/s |
|---:|---:|---:|---:|
| 10,000 | 5 h | 2 h | 1 h |
| 50,000 | 25 h | 10 h | 5 h |
| 100,000 | 50 h | 20 h | 10 h |
| 300,000 | 150 h | 60 h | 30 h |

The proposed 2× slowdown relative to an RTX 3090 is a starting hypothesis. It may underestimate the difference when comparing native BF16 production training with FP16 or FP32 on Turing, particularly when accumulation substantially reduces utilization.

**Timing protocol:** For each backbone, perform a small memory sweep, then time 20 warm-up microbatches and 50–100 measured microbatches with CUDA synchronization. Record peak allocated and reserved memory, examples per second, effective-batch latency and numerical failures. Separately time validation and checkpoint creation.

### 4.3 Stage A — Existing checkpoints, no training

This stage offers the highest return and should precede any training run.

Use the existing Phase 0 few-step evaluation entry point identified in the question, `evaluation_full_matrix/phase01_multisolver/run_phase0_fewstep.py`, after confirming its actual interfaces and metric definitions.

#### A1. Numerical and conditioning diagnostics

- Verify automatic inpainting after checkpoint load for both backbones.
- Confirm that every model input and returned trajectory respects the pinned start.
- Compare unmodified sampling with cached particle encoder and K/V.
- Evaluate density ablation through shuffled and constant `mu`.
- Sweep the same initial conditions across flow times to estimate velocity sensitivity.
- Measure endpoint and post-integration coverage separately.
- Compute parameter-time and arc-length metrics on identical trajectories.
- Quantify augmentation clipping on real train rows without running training.

These diagnostics answer several architectural questions directly.

#### A2. Integration benchmark

Start with both checkpoints, four evaluation budgets \(4,8,16,32\), three sampler variants and fixed CFG=2.

| Evaluation budget | Euler steps | Midpoint steps | Heun steps |
|---:|---:|---:|---:|
| 4 | 4 | 2 | 2 |
| 8 | 8 | 4 | 4 |
| 16 | 16 | 8 | 8 |
| 32 | 32 | 16 | 16 |

Use 20–30 development densities spanning thin shapes, broad targets, multimodal targets, narrow peaks and boundary-adjacent shapes. Reuse starts, particle clouds and Gaussian initial states across methods.

Record:

- Hellinger or the existing primary density discrepancy.
- Arc-length and parameter-time spectral error.
- Sinkhorn against an independent high-resolution target.
- Path length, smoothness and feasibility.
- Start error.
- Diversity.
- Median and p95 latency.
- Peak GPU memory.

Then investigate CFG on the best two integration settings per backbone. Include conditional-only CFG=1, constant 1.5 and 2, and interval CFG=2.

#### A3. Obstacle benchmark

Keep baseline solver, initial noise and obstacle geometry fixed.

Compare:

1. Existing guidance.
2. Existing guidance with correct start projection.
3. Endpoint-based repulsion with correct start projection.
4. Optional step-grid-adjusted ramp.

Report collision-free fraction before and after polishing, minimum clearance, start error, path length and coverage. Evaluate the final returned trajectory after all postprocessing.

### 4.4 Stage B — Small training ablations

I would use a two-level screening approach.

**Level 1:** Short matched-update runs, for example 15–30 epochs and reduced copies per shape. Keep the same density families, retain `nxi=25`, and retain 256 conditioning particles where possible.

Priority experiments:

| ID | Backbone | Single experimental change |
|---|---|---|
| B0 | DiT 384 | Reproduced local baseline |
| B1 | DiT 384 | Arc-length auxiliary coverage |
| B2 | DiT 384 | Bounded augmentation |
| B3 | DiT 384 | Drop-mask-aware auxiliary loss |
| B4 | U-Net 384 | Narrow bottleneck |
| B5 | Narrow U-Net | Time scale 100 |
| B6 | DiT 384 | Density-proportional sampling |

EMA can be collected alongside baseline training because it requires no additional optimization trajectory.

If local compute is scarce, select B0/B1 or B0/B2 based on Stage A diagnostics. Avoid running every row merely to populate an ablation table.

**Level 2:** Promote only the strongest reproducible intervention to a longer run. Match the baseline's total number of optimizer updates, effective batch size and learning-rate schedule. A 30-epoch cosine schedule is a different optimization regime from the first 30 epochs of a 180-epoch schedule, so specify which question the screening run answers.

Reducing `copies_per_char` changes the number of gradient updates per epoch. Epoch count alone is insufficient to establish equal training budgets.

### 4.5 Statistical comparison

A credible thesis comparison should separate density generalization, training variability and inference variability.

1. **Density-disjoint splits.** Group rows by original density identity, including related variants where relevant. Check whether repeated starts or modified versions cross the split.
2. **Development/test separation.** Tune methods and CFG on development densities. Reserve a final test set for reporting.
3. **Training seeds.** Three independent seeds per promoted training configuration are a practical minimum for assessing training stability. Five are preferable for small effects.
4. **Paired inference seeds.** Reuse identical conditioning clouds, starts and Gaussian noise across comparable model/sampler configurations.
5. **Multiple particle draws.** For broad and narrow-peaked targets, vary the conditioning cloud independently of Gaussian initialization. This separates sampling uncertainty from generative diversity.
6. **Independent evaluation target.** Do not evaluate only against the same 256 particles used for conditioning. Prefer the reference density grid or a much larger independent sample.
7. **Correct statistical unit.** Aggregate repeated candidates and starts within each density, then estimate paired differences across densities. Avoid treating thousands of trajectories from a handful of densities as independent observations.
8. **Confidence intervals.** Use paired density-level bootstrap intervals. With several training seeds, report between-seed variability separately or use hierarchical resampling.
9. **Matched downstream budget.** Report raw model quality, quality after a fixed number of refinement iterations, and quality under a fixed end-to-end time budget.
10. **Matched candidate selection.** Keep candidate count and ranking procedure constant. Report single-sample quality separately from best-of-\(K\).

Given the thesis objective, the most meaningful primary endpoint is **coverage achieved under a fixed total planning time, with the same start, feasibility constraints and execution-length budget**. CFM validation loss is valuable as an optimization diagnostic but cannot establish downstream warm-start quality.

## Final recommendation to Claude

The deep-dive should be corrected in four places before synthesis:

1. **Remove the obsolete inpainting overwrite finding.**
2. **Reclassify the U-Net time representation as a low-bandwidth architectural choice.**
3. **Correct the unroll interpretation to downstream solver refinement on the estimated endpoint.**
4. **Remove guaranteed speedup and causal performance claims until supported by controlled measurements.**

The most promising immediate engineering result is conditioning reuse, particularly the U-Net's unusually expensive particle projections. The most informative architectural comparison is the **38.21M narrow U-Net versus the 39.95M DiT**. The highest-priority scientific question is whether the training coverage measure matches the trajectory actually executed during evaluation.

**Main risk:** Improving an execution-specific metric can reduce performance under the original time-parameterized coverage objective. Preserve both metrics, retain existing frozen baselines, and use downstream solver performance to decide whether an intervention genuinely advances the thesis.
