# Track E2 — `unet2` design v2

**Round 2 · 17 December 2026 · Implementation specification**

Freeze Candidate B as a two-resolution convolutional U-Net with a shallow transformer bottleneck, five particle cross-attention layers and native cached CFG inference.

| | Old U-Net | DiT-12 | DiT-6 | **`unet2`** |
|---|---:|---:|---:|---:|
| Parameters | 87.49 M | 39.96 M | 20.44 M | **19.79 M** |
| Trajectory lengths | 25/13/7 | 25 | 25 | **25/13** |
| Self-attention layers | 1 | 12 | 6 | **3** |
| Particle cross-attentions | 3 | 12 | 6 | **5** |
| Cached CFG MACs, 16 + 16 | 20.83 G | 21.31 G | 10.67 G | **7.33 G** |
| Fused CFG MACs, constant null | — | 19.90 G | 9.96 G | **6.85 G** |

The new counts are analytical. **P0 must establish the latency advantage on the RTX 2070 SUPER before training begins.** The previous 170–230 ms forecast is withdrawn.

The design below supersedes conflicting sections of [v1](E_codex_unet2_design.md). Its baseline critique in §§1.1–1.5 and unchanged training decisions in §3.3 remain applicable.

## 1. Response to both reviews

### 1.1 Claude Code

| Finding | Disposition | Decision |
|---|---|---|
| B1 — Particle pooling | Accepted | Delete the auxiliary density-summary pathway completely. Particle information enters exclusively through cross-attention. |
| B2 — Stage A compatibility | Accepted | Native cache dispatch precedes structural detection. Add activated-projection, full-sampler equivalence testing. |
| M1 — Latency gate | Accepted | Mandatory untrained P0 comparison against DiT-12. Candidate A and DiT-6 are additional controls. |
| M2a — Layout and kernel count | Changed | Use a sequence-major residual stream with shifted-neighbour linear convolutions. Reduce four outer residual blocks to two wider ones. Measure actual CUDA kernels. |
| M2b — Batched CFG | Accepted | Implement two-branch, fused split-SDPA and fused constant-null execution. Provide both fused options for DiT through the experimental sampler. |
| M2c — Attention backend | Accepted | Functional SDPA, packed projections, no attention weights. Benchmark expanded against materialized K/V. |
| M3 — Adaptive gates | Accepted | Zero output projections plus unit-offset adaptive gates for self-attention and MLP. Preserve ungated cross-attention and staged gradient tests. |
| M4 — Flag surface | Accepted | Five architecture flags, versioned metadata. |
| M5 — Snapshots and keys | Accepted | Immutable optimizer-step/epoch snapshots in a separate directory. Unique Stage A identifiers include seed and actual optimizer step. |
| M6 — Independent reference | Accepted | Implement a test-only uncached forward with full particles and repeated null tokens. |
| m1 — Coarse positions | Accepted | Add fixed sin-cos embeddings immediately before the first bottleneck block. |
| m2 — Training recipe | Accepted | Independent RNG streams, shared RFF initialization and parallel EMA tracking. Raw weights remain primary. |
| m3 — Pilot scope | Changed | All four models are mandatory in P1, including the old U-Net and DiT-6. Determine feasibility from their combined throughput. |
| m4 — Confirmation | Accepted | Retain `val_flat`, freeze identifiers, check base-shape disjointness and calibrate the proposed margin using development data. |
| m5 — Loaders | Accepted | Cover all four loader paths with a shared constructor and integration tests. |
| m6 — Parameter assertions | Accepted | Enforce the budget and record exact counts. |

All ten corrections in Claude's final automatic-check table are incorporated. In particular, step-one gradients stop at the velocity head, and full-training time estimates apply **per model and seed**.

### 1.2 Antigravity

| Finding | Disposition | Decision |
|---|---|---|
| D — Density aggregation | Accepted | No pooled or auxiliary global density representation. Learned attention aggregation remains a possible later experiment. |
| E — GPU latency | Accepted | Reduce sequential depth and layout conversions, implement batched CFG, and replace the latency prediction with a measured gate. |
| A — Hierarchical action modeling | Accepted | Evidence for downsampling 25-token splines remains weak. DiT-6 provides the approximately parameter-matched full-resolution control in P0 and P1. |
| B — Cross-attention frequency | Accepted | Preserve five distributed particle interactions. Investigate bottleneck depth four first if multimodal conditioning proves inadequate. Keep tokenizer changes separate. |
| C — Time bandwidth | Accepted | Match DiT's `1000t` embedding. Evaluate temporal bandwidth separately if diagnostics justify it, alongside EMA comparisons. |
| Compatibility 1 — Positions | Accepted | Dynamic-length positional tables and a parameter-device-based inpainting hook. |
| Compatibility 2 — Metadata | Accepted | JSON-compatible configuration and `weights_only=True` round trips. |
| Compatibility 3 — Rotation | Accepted | Encode architecture and non-default flags in `run_str`. |
| Compatibility 4 — Precision | Accepted | Explicit precision selection and FP16 gradient scaling. |
| Sinkhorn diameter | Accepted | Identical physical microbatch during P1. Retain the existing adaptive diameter. Document fixed diameter as a subsequent recipe correction. |
| Parameter and RFF tests | Accepted | Budget bounds and an independently generated, shared Fourier matrix under the original state-dict key. |
| CLI and confirmation | Partially accepted | Retain the fifth flag for early cross-attention. Reject an additional LM `val` confirmation split because all 24 of its base shapes overlap dev. |

**Evidence qualification.** The literature synthesis supports testing this architecture. It does not establish that hierarchy improves short-horizon spline generation. Even DiT-6 controls only approximately for capacity and depth, since the local processing, width, gates and attention placement also differ.

### 1.3 Dissent

None on the binding decisions.

One statistical qualification remains. Confirmation on `val_flat` establishes performance under a specific distribution shift. It cannot establish generalization across every target family.

## 2. Frozen architecture

### 2.1 Dimensions and block diagram

| Symbol | Default | Meaning |
|---|---:|---|
| \(L\) | 25 | Control points |
| \(M\) | 13 | Coarse control-point tokens |
| \(d\) | 384 | Outer width and particle-token width |
| \(h\) | 576 | Outer convolution hidden width |
| \(C\) | 512 | Bottleneck width |
| \(N\) | 256 | Conditioning particles |
| \(n_d\) | 2 | Coordinate dimensions |
| \(D_c\) | 384 | Time/start conditioning width |

```text
t ── TimeEmbedding(1000t) ──┐
                            ├── c ── SiLU ── a
start ── StartEmbedding ────┘

particles ── ParticleTokenizer ── P
                                  └── five independent K/V projections

x_t                                              (B,25,2)
 │
 K3(2 → 384) + fixed PE                          (B,25,384)
 │
 R(384,576) → X(384) ──────────────────────────── skip
 │
 K3(384 → 512, stride=2) + fixed PE              (B,13,512)
 │
 T₁ → T₂ → T₃                                   (B,13,512)
 │
 Aligned linear upsample                         (B,25,512)
 │
 Concatenate skip → Linear(896 → 384)            (B,25,384)
 │
 X(384) → R(384,576)                             (B,25,384)
 │
 Adaptive LN → Linear₀(384 → 2)                  (B,25,2)
 │
 velocity
```

The encoder grounds the trajectory in the particle distribution before downsampling. The high-resolution skip carries that representation directly to the decoder. The final convolutional block processes neighbouring control points after the last density interaction.

There is no seven-token level, target pooling, additional state variable, auxiliary prediction head or dropout within the residual stream.

### 2.2 Conditioning

Reuse the existing `ParticleTokenizer`, `TimestepEmbedder` and `StartEmbedding`.

\[
P=\operatorname{ParticleTokenizer}(\mathrm{particles}),
\qquad
c=E_t(s_t t)+E_s(p_0),
\qquad
a=\operatorname{SiLU}(c).
\]

Omit \(E_s\) when the start is absent. The default \(s_t=1000\).

Compute \(a\) once per forward and share it across the independent modulation linears. Particle dropout replaces the corresponding token sequence with the learned null token. Neither time nor start is dropped.

Preserve the existing particle representation consisting of Gaussian Fourier features of \(x,y\), concatenated density \(\mu\), two linear layers and LayerNorm.

### 2.3 Layout and temporal convolution

Use **`(B,L,C)` throughout the residual stream**.

Define the temporal convolution

\[
K_3(X)_i =
W [X_{i-1}\Vert X_i\Vert X_{i+1}]+b,
\]

with zero-valued exterior neighbours. Implement it using sequence-axis padding, three shifted slices, concatenation and a single `Linear(3*in_dim, out_dim)`.

For stride two, take the three corresponding stride-two slices before concatenating. Do not construct a full-resolution downsampling output and discard half of it.

This is algebraically equivalent to dense `Conv1d(kernel_size=3, padding=1)` with the appropriate weight permutation. It preserves the finite-difference inductive bias while keeping LayerNorm, linear layers, residual additions and attention in the same layout.

The implementation incurs temporary neighbour packing. P0 must measure this cost, including `aten::cat`, padding and any contiguous copies. A channels-first cuDNN implementation remains a profiling fallback if packing dominates.

### 2.4 Residual convolution \(R(d,h)\)

For non-affine LayerNorm with `eps=1e-6`, define

\[
\operatorname{mod}(X;\beta,\gamma)
=(1+\gamma)\odot X+\beta.
\]

Then

\[
\begin{aligned}
(\beta,\gamma)&=A_0a,\\
U&=K_3^{d\to h}
 \left(\operatorname{SiLU}(\operatorname{mod}(\operatorname{LN}(X);\beta,\gamma))\right),\\
R(X)&=X+K_{3,0}^{h\to d}
 \left(\operatorname{SiLU}(\operatorname{LN}(U))\right).
\end{aligned}
\]

Both the modulation linear and second convolution have zero-initialized weights and biases.

The outer stages each use one block with \(h=576\), replacing two blocks with \(h=384\).

| Outer-stage design | Parameters, both stages | Cached MACs, B=32 |
|---|---:|---:|
| Four original blocks | 4,724,736 | 2.869 G |
| Two wider blocks | 3,247,488 | 2.142 G |
| **Reduction** | **1,477,248** | **0.727 G** |

This halves sequential outer residual depth. The stem, two encoder convolutions within \(R\), stride-two convolution and two decoder convolutions retain six learned temporal filtering operations.

### 2.5 Particle cross-attention \(X(d)\)

Each layer independently computes

\[
\begin{aligned}
Q&=W_q\operatorname{LN}(X)+b_q,\\
[K,V]&=W_{kv}P,\\
X'&=X+W_{o,0}\operatorname{SDPA}(Q,K,V)+b_{o,0}.
\end{aligned}
\]

| Projection | Specification |
|---|---|
| Query | \(d\to384\), biased |
| Combined K/V | \(384\to768\), bias-free |
| Output | \(384\to d\), biased, zero-initialized |
| Heads | 6 × 64 |
| Attention | Bidirectional functional SDPA, no dropout |

Use non-affine query LayerNorm. The particle tokenizer supplies the particle-side normalization.

### 2.6 Transformer block \(T(C)\)

One zero-initialized modulation linear per block produces six vectors.

\[
(\beta_s,\gamma_s,g_s,\beta_m,\gamma_m,g_m)=A_0a.
\]

With \(Z_j(H)=\operatorname{mod}(\operatorname{LN}(H);\beta_j,\gamma_j)\),

\[
\begin{aligned}
H_1 &=H+(1+g_s)\odot
 W_{s,0}\operatorname{SDPA}(\operatorname{QKV}(Z_s(H))),\\
H_2 &=X(H_1;K_i,V_i),\\
H_3 &=H_2+(1+g_m)\odot
 W_{m,0}\operatorname{GELU}(W_{m,1}Z_m(H_2)+b_{m,1}).
\end{aligned}
\]

Output biases are included and initialized to zero. Gates broadcast over the token dimension.

| Component | Default |
|---|---|
| Modulation | `Linear(384,3072)` |
| Self-attention | 8 × 64, packed QKV |
| Self-attention output | `Linear₀(512,512)` |
| Particle cross-attention | As in §2.5 |
| MLP | `512 → 1536 → 512`, GELU with tanh approximation |
| Normalization | Non-affine per-token LN, `eps=1e-6` |

The unit offset initially contributes one. Consequently, the zero output weights can receive gradients once the velocity head opens. A simultaneous multiplicative zero gate would prevent that.

Use Xavier-uniform initialization for ordinary linear weights, zero biases, the existing DiT initialization for the timestep MLP, and explicit zero initialization of the designated projections after general initialization.

### 2.7 Geometry and head

Keep v1 §2.1 aligned geometry.

\[
L_p=L+\mathbf 1_{\{L\text{ even}\}},
\qquad M=(L_p+1)/2.
\]

Replicate the rightmost feature once for even \(L\), then apply the zero-padded stride-two convolution. Upsample by interleaving coarse features and adjacent midpoints, append the last coarse feature, and crop to \(L\).

This is equivalent to linear interpolation to \(L_p\) with `align_corners=True`, and can remain sequence-major.

Add fixed sin-cos features at both resolutions, indexed by the actual sequence length. Use nonpersistent precomputed tables with slicing and a dynamic fallback for longer sequences.

The final head computes

\[
(\beta_f,\gamma_f)=A_{f,0}a,\qquad
v=W_{f,0}\operatorname{mod}(\operatorname{LN}(H);\beta_f,\gamma_f)+b_{f,0}.
\]

The initial velocity is exactly zero.

### 2.8 Candidate A

`--unet2_mid_type conv` replaces the three transformer blocks with the v1 Candidate A bottleneck.

```text
R(512,512) → X(512) → R(512,512)
→ R(512,512) → X(512) → R(512,512)
```

Keep the revised outer stages, geometry and conditioning. Candidate A has four particle attentions and no self-attention.

Resolve the default depth to three for `transformer` and four for `conv`. For convolutional depths, require a positive even number and repeat `R → X → R` pairs. Save the resolved depth explicitly.

### 2.9 Parameter budget

The following counts include biases, tokenizer LayerNorm, the learned null token and the frozen 192-element RFF parameter.

| Component | Parameters |
|---|---:|
| Particle tokenizer and null token | 223,680 |
| Time and start embeddings | 407,040 |
| Temporal stem | 2,688 |
| Two outer convolutional blocks | 3,247,488 |
| Two outer particle attentions | 1,181,184 |
| Downsampling | 590,336 |
| Three transformer blocks | 13,491,840 |
| Skip fusion | 344,448 |
| Adaptive velocity head | 296,450 |
| **Total** | **19,785,154** |
| **Trainable** | **19,784,962** |

Each transformer block contains 4,497,280 parameters. Compared with v1, the additional gate outputs cost 1,182,720 parameters. The wider, shallower outer stages more than offset that increase.

Candidate A contains **15,543,874** parameters.

These counts describe the frozen specification. Tests enforce the default budget of **≤22 M** and log the realized count.

### 2.10 MAC accounting

Use the conventions of v1 §2.4, including both attention matrix products. Elementwise operations, normalization, interpolation, copying and kernel-launch costs are excluded.

For one candidate, the default cached network has

\[
\begin{aligned}
M_{\mathrm{trunk}}&=190,285,824,\\
M_{\mathrm{cross,Q/O}}&=30,081,024,\\
M_{\mathrm{cross,products}}(N)&=68,352N.
\end{aligned}
\]

The trunk includes all operations shared by conditional and null execution except particle cross-attention.

| Metric | Candidate A | **`unet2`** | DiT-6 | DiT-12 |
|---|---:|---:|---:|---:|
| Uncached B=32 | 18.11 G | **21.51 G** | 27.45 G | 53.06 G |
| Cached full cloud B=32 | 6.63 G | **7.61 G** | 11.14 G | 22.25 G |
| Cached CFG, two branches | 6.39 G | **7.33 G** | 10.67 G | 21.31 G |
| Fused CFG, split SDPA | 6.39 G | **7.33 G** | 10.67 G | 21.31 G |
| Fused CFG, constant null | 5.99 G | **6.85 G** | 9.96 G | 19.90 G |
| One-time K/V preparation | 0.360 G | **0.436 G** | 0.512 G | 0.966 G |
| Complete two-branch plan | 102.67 G | **117.76 G** | 171.23 G | 342.00 G |
| Complete constant-null plan | 96.26 G | **110.04 G** | 159.87 G | 319.29 G |

The default two-branch arithmetic is about **34.4% of DiT-12**. This ratio is not a latency prediction.

### 2.11 Expected CUDA kernel count

Budget the following eager execution costs for one cached trajectory forward. These are engineering estimates assuming one kernel per ordinary GEMM, limited attention packing copies, fused LayerNorm and a single efficient SDPA kernel where available.

| Component | `unet2` | DiT-12 |
|---|---:|---:|
| Embeddings, stem, output and geometry | 35–45 | 25–35 |
| Outer convolutional blocks | 30–38 | — |
| Outer particle cross-attention | 10–14 | — |
| Transformer blocks | 66–84 | 300–372 |
| **Estimated kernels per forward** | **141–181** | **325–407** |
| **Two-branch CFG per Euler step** | **282–362** | **650–814** |

Fused CFG should approach one forward's launch count plus cross-attention splitting, concatenation and CFG arithmetic. Split SDPA adds an extra attention call per particle layer. The constant-null implementation removes those null attention calls.

The estimates may be exceeded when SDPA uses the math backend, operations materialize strided views, or a GEMM requires separate bias handling. Actual counts must come from `torch.profiler` CUDA kernel events after warm-up.

Record kernel count, cumulative kernel duration, copy kernels, SDPA backend and synchronized wall time separately. Profile outside the timed benchmark repetitions.

## 3. Cache and CFG API

### 3.1 Public interface

```python
@dataclass(frozen=True)
class UNet2Condition:
    kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    is_null: bool
    null_out: tuple[torch.Tensor, ...] | None = None

def encode_condition(
    self, particles, cond_drop_mask=None, *,
    precompute_null_output=False,
) -> UNet2Condition: ...

def forward_cached(
    self, x, t, start, condition,
) -> tuple[torch.Tensor, None]: ...

def forward_cfg_cached(
    self, x, t, start, cond, null, *,
    mode="constant",
) -> tuple[torch.Tensor, torch.Tensor]: ...

def forward(
    self, x, t, particles,
    cond_drop_mask=None, start=None,
) -> tuple[torch.Tensor, None]: ...
```

`forward_cfg_cached` returns `(v_cond, v_null)` before guidance. The sampler owns the guidance equation, integration and inpainting.

| Field | Shape |
|---|---|
| `x` | `(B,L,nd)` |
| `t` | `(B,)` |
| `start` | `(B,nd)` or `None` |
| `particles` | `(Bc,N,3)` |
| Per-layer `k,v` | `(Bc,6,N,64)` |
| Null K/V | `(1,6,1,64)` |
| Per-layer `null_out` | `(1,1,d_layer)` |

Training uses differentiable `encode_condition`. The ordinary forward may compose it with `forward_cached`. Apply mixed dropout before K/V projection using `torch.where` and the correctly cast null token.

Inference builds a fresh condition object per planning call. No particle-dependent tensors are stored on the model.

### 3.2 Execution modes

**`separate` — primary comparison.** Evaluate conditional and compressed-null branches independently at \(B=16\). Both use the same ordinary cached-forward path.

**`split` — fused control.** Concatenate trajectory state, time and start in conditional/null order. Execute all trajectory operations at \(2B\). At each cross-attention, project queries together, split the attention calculation by K/V length, concatenate attention results and apply the shared output projection.

**`constant` — fused optimized path.** For a learned null token \(n\), any query attending to one token returns its value. Repeating that identical token \(N\) times yields the same mathematical result.

\[
u_i=W_{o,i}(W_{v,i}n+b_{v,i})+b_{o,i}.
\]

For `unet2`, \(b_{v,i}=0\). Include the existing K/V bias for DiT.

Compute \(u_i\) once per plan, using the existing projected null value with heads reassembled. During execution,

\[
X'=\operatorname{concat}_B
\left[
X_c+\operatorname{CA}_i(X_c,K_i,V_i),
\quad X_n+u_i
\right].
\]

The two halves continue independently through the shared \(2B\) trajectory trunk. The null trajectory remains time-, start- and state-dependent.

All modes finish with

\[
v=v_n+w(v_c-v_n).
\]

Select the faster validated fused implementation from P0. Keep the primary two-branch schedule available regardless of that result.

### 3.3 Validation and lifetime

- Require `Bc` equal to one or the trajectory batch size. Never reduce distinct clouds to `particles[:1]`.
- Validate sequence length, particle channels, nonempty particle sets, matching batch dimensions, K/V layer count, head shape, device and compatible dtype.
- Require boolean dropout masks with matching batch size.
- Require an actual null cache for fused CFG. Reject mixed dropout caches in the constant-null path.
- Accept singleton starts through explicit sampler expansion.
- Use broadcast expansion by default. Benchmark materialized K/V once per plan as an alternative.
- Rebuild caches after weight, device or precision changes. Never reuse training graphs across updates.
- With CFG weight one, skip null preparation and execution in the new sampler path.
- Preserve the existing Stage A restriction that one planning call represents one shared particle cloud.

## 4. File-by-file implementation

All paths below are relative to `thesis_architecture/`.

### 4.1 `flow_matching_cond_particles_unet2.py` — new

Implement the shifted convolution, residual blocks, particle SDPA, transformer blocks, aligned sampling, condition object and `ParticleUNet2FlowNetwork`.

Expose `nxi`, `nd`, `D`, `particle_tokenizer`, `null_particle_token`, `start_inpaint` and the native cache methods.

Use the existing optional `start_inpaint_flag` buffer convention. The adoption pre-hook obtains its device from `next(self.parameters()).device`. Positional tables are nonpersistent and independent of that hook.

Derive trajectory input, start and output dimensions from `nd`. The particle tokenizer remains explicitly 2D.

Reject invalid widths, depths, time scales and non-CFM objectives. Require `D=384` for this first implementation and bottleneck widths divisible by 64.

Re-export the shared production sampler for `model_zoo` compatibility.

### 4.2 `flow_matching_cond_particles_start.py`

Keep diffusion dispatch first. Insert a native-cache branch immediately afterward, before legacy particle expansion.

Preserve the complete original sampler body for existing models, including numerical operation order.

The native path must support:

- One-time cache preparation.
- Separate and fused CFG.
- Existing generator semantics and optional starts.
- Start pinning before and after each integration step.
- Existing guide, obstacle, polishing and final-start behavior.
- The existing `(cps, lambda0)` return convention.

Extend `compute_particle_cfm_loss()` with optional independent generators for source noise, time and dropout. Its default behavior remains unchanged.

### 4.3 `flow_matching_runner_start.py`

#### Architecture selection

Extend `--backbone` with `unet2`.

| Architecture flag | Default |
|---|---|
| `--unet2_mid_dim` | `512` |
| `--unet2_depth` | `3` for transformer, `4` for conv |
| `--unet2_mid_type` | `transformer` |
| `--unet2_time_scale` | `1000.0` |
| `--unet2_early_cross` | Enabled, with a corresponding negative switch |

Extend `_backbone_meta()` with `backbone="unet2"`, `unet2_version=1` and the five resolved settings. Reject unsupported metadata versions.

Default run marker:

```text
UNET2-m512-d3
```

Example ablation marker:

```text
UNET2-m512-d4-conv-ts100-noearly
```

Use unambiguous round-trippable formatting for non-default numeric values. Append seed and precision for matched experimental runs. Preserve existing legacy run-name behavior when the new options are unused.

#### Precision and accumulation

Add runner-level options:

```text
--precision {bf16,fp16,fp32}
--seed INT
--micro_batch INT
--max_updates INT
--eval_snapshots LIST
--eval_snapshot_epochs LIST
--snapshot_dir PATH
--no_final_viz
```

Default precision remains BF16. FP32 disables autocast. FP16 uses CUDA GradScaler, unscales before clipping and updates the scaler after the optimizer attempt.

Keep `--mini_batch 256` as the effective batch. Split each logical batch into physical microbatches and weight each microbatch mean loss by its actual fraction of the logical batch. Clip once and perform one optimizer update.

The final partial logical batch contains 160 samples. Preserve it.

The existing `ErgodicLoss` intends to compute coverage in FP32, but explicit `.float()` inputs alone do not disable autocast for eligible operations. Verify the actual Sinkhorn and rendering dtypes and use a common FP32 auxiliary-loss context for the matched FP16 proxy when required. Preserve the existing BF16 recipe.

Count successful optimizer updates only. Detect scaler-skipped steps, retry the same logical batch with identical stochastic inputs and a reduced scale, and log retries. Do not advance EMA or snapshot counters on failed attempts.

#### RNG and shared RFF

Create independent reproducible streams for model initialization, dataset permutation, epoch permutation, particle sampling, augmentation geometry, augmentation noise, CFM source noise, time, CFG dropout and visualization/evaluation.

Pass generators explicitly to `sample_particles()`, `augment_batch_torch()` and the loss. Replace generator-incompatible random calls where necessary.

For fresh matched training runs, overwrite the existing Fourier parameter immediately after construction.

```python
g = torch.Generator(device="cpu").manual_seed(rff_seed)
W = model.particle_tokenizer.pos_enc.W
with torch.no_grad():
    W.copy_(torch.randn(W.shape, generator=g).to(W))
```

Use a dedicated fixed `rff_seed` shared across architectures. Preserve `GaussianFourierProjection2D`, its scale, `requires_grad=False` and the state-dict key. Never overwrite loaded checkpoint weights.

#### EMA, snapshots and resume

Track an FP32 EMA initialized from the actual starting weights.

\[
\theta_{\mathrm{EMA}}\leftarrow
0.999\theta_{\mathrm{EMA}}+0.001\theta.
\]

Update after every successful optimizer step. Save raw `model_state_dict` and separate `ema_state_dict`. Copy buffers consistently. Raw weights remain the default loader selection.

Extend the periodic, emergency, final and evaluation checkpoint paths with the same resolved architecture and experiment metadata.

Store:

- Actual optimizer step, epoch and batch cursor.
- Optimizer, scheduler, scaler and EMA state for resumable checkpoints.
- RNG states and epoch permutation for exact continuation.
- Effective training configuration, sampling settings, augmentation, loss settings, seed and precision.

Restrict configuration metadata recursively to JSON primitives, lists and dictionaries. Keep tensor state in separate state-dict fields. Convert NumPy RNG arrays and scalar metadata into safe representations.

Use immutable evaluation files outside the rotating checkpoint directory, for example:

```text
evaluation_snapshots/<run_id>/u000333.pt
evaluation_snapshots/<run_id>/u000666.pt
evaluation_snapshots/<run_id>/u001332.pt
```

Resolve epoch requests to the successful update at the actual epoch boundary. Deduplicate coincident requests. Publish atomically without overwriting an existing snapshot. On resume, validate existing snapshot identities and retain them.

The final save after `--max_updates` must record the actual progress. It must not claim completion of 180 epochs.

`checkpoint_rotation.py` requires no behavior change.

### 4.4 Shared constructor and four loaders

Add a small shared helper, `particle_model_factory.py`, containing the version-aware `unet2` constructor and checkpoint validation.

| Existing file | Integration |
|---|---|
| `model_zoo.py` | Add the new backbone branch before generic start-conditioned U-Net selection. Set the correct sampler module. |
| `exploration/apply_cfm_belief.py` | Route `CfmPlanner` through the helper for `unet2`. Avoid duplicate inpainting-buffer registration. |
| `exploration/common/planner.py` | Route `ModelPlanner` through the helper. Ensure checkpoint `nxi` also determines its spline basis. |
| `test_ias_logo_pipeline.py` | Replace the unconditional legacy construction in `build_model_init()` for the new backbone. |

For valid old checkpoints, retain existing constructors, dispatch precedence, strict loading and sampler behavior. Missing `backbone` retains the historical U-Net interpretation.

Allow explicit EMA selection for experimental evaluation without changing the raw default.

### 4.5 Stage A and model registry

**`evaluation_full_matrix/stageA_model_probes/sampler_variants.py`**

- In `build_cache()` and `cached_velocity()`, detect native cache methods before `is_unet()` and `is_dit()`.
- Add `cfg_mode={separate,split,constant}` to `sample()`, defaulting to `separate`.
- Implement the two fused DiT modes through the existing cached DiT adapter. Reuse its trained projections, affine cross-normalization and original gates.
- Preserve CFG intervals, Euler, midpoint, Heun and start pinning.
- Count logical branch evaluations separately from actual trunk calls.

**`evaluation_full_matrix/phase01_multisolver/model_registry.py`**

Add a manifest-based registration helper. Keep `FROZEN_2D`, the existing checkpoint mappings and their meanings unchanged.

Example identifiers:

```text
unet2_s42_u333
unet2_s42_u666
unet2_s42_u1332
unet2_s42_u1332_ema
dit12_s42_u1332
dit6_s42_u1332
unet_s42_u1332
```

Include an ablation or run identifier where necessary to prevent collisions. Reject duplicate identifiers referring to different artifacts.

**`evaluation_full_matrix/stageA_model_probes/run_stageA_probes.py`**

Support `--model_manifest`, `--configs deployment` and an opt-in `--deployment_only` mode. The deployment configuration contains `euler16_cfg2` only. The reduced mode retains raw metrics and P1 refinement while omitting the expensive Heun-256 reference and P2 refinements.

Keep the existing primary and screening configurations unchanged. Use separate output files for reduced evaluation and a distinct configuration key if scheduling or evaluation semantics differ.

Freeze the development and confirmation identifiers before training and validate the loaded sets against that manifest.

**`evaluation_full_matrix/stageA_model_probes/a3_latency.py`**

Add untrained model construction, CFG-mode selection, K/V storage selection, warm-up controls, interleaved timing, raw repetition export and optional CUDA kernel profiling.

Untrained construction uses the same constructors and defaults as the runner. No checkpoint is required for P0 latency testing.

### 4.6 P0 throughput helper

Add `evaluation_full_matrix/stageA_model_probes/p0_train_throughput.py`.

Reuse the runner's actual data, augmentation, loss, optimizer, accumulation, scaler and EMA step. Avoid an independently maintained approximation of the training step.

Run this helper only after the inference gate passes. It performs disposable calibration updates and creates no training checkpoints.

## 5. Test suite and acceptance criteria

Use plain Python, deterministic fixtures, temporary directories and assertions. No pytest dependency.

### 5.1 `test_unet2.py`

| ID | Type | Test and pass criterion |
|---|---|---|
| U01 | Unit | Lengths 6, 7, 12, 19, 20, 24, 25, 26, 31, 32, 33 preserve output length. |
| U02 | Unit | Representative combinations of B=1/2/16/32, N=1/32/127/256/512, `nd=2/3`, supplied/absent starts and \(t=0,0.5,1\) yield finite correctly shaped outputs. |
| U03 | Unit | Shifted-neighbour operator matches an independently weighted `Conv1d` for strides one and two, including boundaries and input gradients. |
| U04 | Unit | Odd/even upsampling reconstructs the linear coarse grid exactly within FP32 tolerance. Both positional levels use actual sequence lengths. |
| U05 | Unit | Invalid channel counts, empty clouds, incompatible batches, widths, depths, masks, cache shapes and unsupported versions raise clear errors. |
| U06 | Unit | Initial residual blocks are exact identities. All designated output weights, biases and modulation outputs are zero. Initial velocity is exactly zero. |
| U07 | Unit | Perturbing control point zero changes the stem representation at control point one. |
| U08 | Unit | Activated projections exercise particle permutation invariance, density-value sensitivity, null-cloud independence and start sensitivity in both branches. |
| U09 | Unit | Mixed dropout matches individually evaluated branches. Singleton and per-candidate particle batches both work. |
| U10 | Unit | Default realized parameter count ≤22 M. Log trainable and total counts. Functional SDPA products enter the MAC counter. |
| U11 | Unit | Default uncached B=32 <23 G, cached full B=32 <8.5 G, separate CFG <8.3 G and plan preparation <0.5 G. |
| U12 | Unit | Early-cross disabled, Candidate A, alternate depth, width and time scale construct and round-trip correctly. |

### 5.2 `test_unet2_cache.py`

**Independent reference.** Build a test-only traversal that calls the model's primitive modules directly. It must not invoke `forward()`, `encode_condition()`, `forward_cached()`, `forward_cfg_cached()` or construct a condition object.

Expand the particle cloud to every sample, tokenize it, apply the full mixed mask with \(N\) repeated null tokens, and compute each layer's K/V inline. Execute the complete uncached trunk.

Activate all normally zero projections and modulation linears with small deterministic perturbations before numerical equivalence testing.

| ID | Type | Test and pass criterion |
|---|---|---|
| C01 | Unit | Independent reference agrees with singleton cached conditional inference. |
| C02 | Unit | Repeated-null reference agrees with compressed one-token attention and per-layer null constants. |
| C03 | Unit | Separate, fused split and fused constant velocities agree with the independent reference, including CFG weights 0, 1 and 2. |
| C04 | Unit | Reusing a particle cache across different times, starts and trajectory states remains correct. Distinct clouds are never silently discarded. |
| C05 | Unit | A shared-cloud Euler-16 CFG plan calls the tokenizer once, conditional K/V five times and null K/V five times. No projection is recomputed in the loop. |
| C06 | Unit | Constant outputs are computed once per layer per plan. Fused CFG performs 16 trunk calls instead of 32. |
| C07 | Unit | Invalid cache ownership, device, dtype and batch combinations are rejected. |
| C08 | Integration | DiT fused modes agree with its native masked forward and the existing separate cached implementation. |
| C09 | GPU | FP32 equivalence for all modes and both K/V storage strategies. BF16 tested where natively supported, FP16 on the pilot GPU. |

Target FP32 tolerances:

| Comparison | `atol` | `rtol` |
|---|---:|---:|
| Equivalent velocities | \(10^{-6}\) | \(10^{-5}\) |
| Full Euler trajectories | \(10^{-5}\) | \(10^{-4}\) |

Record maximum absolute and relative differences. Investigate deviations before loosening thresholds. Mixed-precision tolerances must be calibrated against the corresponding uncached mixed-precision reference.

### 5.3 `test_unet2_integration.py`

| ID | Type | Test and pass criterion |
|---|---|---|
| I01 | Integration | Activated `unet2`, identical initial noise and start, B=16, Euler 16, CFG 2, start inpainting. Stage A `sample()` and production `generate_particle_trajectories()` agree. Also satisfy existing `check_sampler_equivalence.py` criteria of relative velocity error <\(10^{-3}\) and trajectory max error <\(10^{-3}\). |
| I02 | Integration | Native dispatch runs before structural detection. A native-cache fixture also exposing legacy-looking attributes exercises only native methods. |
| I03 | Integration | CFM input is pinned, first-point velocity is excluded from inpainted loss, the endpoint passed to the auxiliary loss has the correct start, and every sampling stage and final result preserve it exactly. |
| I04 | Integration | All four loaders strictly load a saved `unet2` checkpoint, preserve its inpainting state and successfully generate a finite trajectory with the expected start. |
| I05 | Integration | `weights_only=True` loads periodic, emergency, snapshot and final checkpoints. Configuration passes `json.dumps(..., allow_nan=False)`. |
| I06 | Integration | Different ablations produce distinct run names. Simulated checkpoint rotation cannot remove another run's files or immutable snapshots. |
| I07 | Integration | A short completed runner invocation with requested step and epoch snapshots leaves every requested artifact intact after final rotation. Snapshot identities and actual progress are correct. |
| I08 | Integration | Two snapshots from one run register under different names and produce two distinct Stage A rows for the same configuration and shape. A second invocation recognizes both rows as done. |
| I09 | Integration | Shared RFF tensors are bitwise identical across all four fresh models. Initial data, augmentation, time, noise and dropout streams agree across model construction orders. |
| I10 | Integration | Interrupted and resumed deterministic runs match uninterrupted progress, LR, RNG streams, EMA and optimizer states at the same update. |
| I11 | Integration | Accumulation handles partial batches, weights losses correctly, clips once and advances EMA/snapshots only after successful updates. |
| I12 | Integration | Confirmation and dev manifests match frozen identifiers, remain nonempty and share zero canonical base shapes. |

**Legacy regression from v1 §5.4 stays bitwise.** Compare a frozen copy of the pre-change production sampler with the modified sampler on the same deterministic backend using `torch.equal`.

Cover `unet630`, `dit630`, `old500`, a synthetic non-inpainting U-Net and diffusion dispatch. Exercise B=1/16, CFG 0/1/2, shared and batched particles, optional starts, explicit inpainting overrides and deterministic guide/obstacle fixtures. Preserve legacy loader behavior as well.

### 5.4 `test_unet2_training.py`

Run optimization tests only after P0's inference gate passes.

| ID | Type | Test and pass criterion |
|---|---|---|
| T01 | Unit | First backward produces nonzero final velocity-projection gradients and zero upstream gradients. |
| T02 | Unit | After the first head update, residual output projections and final modulation receive gradients. After their updates, internal layers and adaptive gates receive gradients. |
| T03 | Unit | Over 8–16 deterministic mixed-dropout updates, every trainable parameter tensor accumulates a finite nonzero gradient. Exercise both null and retained examples. Exclude frozen Fourier weights. |
| T04 | Integration | EMA matches a hand-computed recurrence and round-trips separately from raw weights. |
| T05 | Integration | Deterministic overfit on 4–8 real samples for 100–300 updates reduces CFM-only loss by at least 80%, reduces the full objective and preserves exact starts. |
| T06 | GPU | Repeated real AdamW steps with CFM and CFM+Sinkhorn, mixed dropout, clipping and EMA remain finite. Record peak allocated/reserved memory after optimizer-state allocation. |
| T07 | GPU | Validate FP32 and scaled FP16, including an injected overflow that skips EMA and step advancement. Validate BF16 separately where native support exists. |

Run the existing `test_stageA_probes.py` unchanged alongside the new suites.

## 6. P0 and P1 protocol

The following commands specify the **future implementation interface**. They have not been executed during this design review.

Run from `thesis_architecture/` with the repository virtual environment.

```powershell
$python = '..\.venv\Scripts\python.exe'
$stage = 'evaluation_full_matrix\stageA_model_probes'
$db = (Resolve-Path '..\transfer\ergodic_dataset_lm_nxi25.db').Path
```

### 6.1 Freeze evaluation sets

I verified the local SQLite identifiers through immutable read-only connections.

| Set | Rows | Density identifiers | Base shapes | Overlap with dev |
|---|---:|---:|---:|---:|
| Stage A dev, `ergodic_dataset_775.db` | 25 | 25 | 25 | — |
| LM `val` | 48 | 48 | 24 | 24 |
| LM `val_flat` | 72 | 24 | 12 | **0** |

For frozen density identifiers, remove a terminal `@s<number>` and retain the first occurrence in ascending database `id` order. For base-shape comparisons, additionally remove terminal `#unk<number>`.

Ordered identifier hashes, computed as SHA-256 of UTF-8 names joined by newline without a trailing newline:

```text
dev
86e42bf37995f0872f7014aa3cd014eb63197a3931634479b4862388b1a51a3d

confirm
f7ddc31e3252670d6defe5a9ae907b45c7cfd81a1eedf6f973d2e7c000887b10
```

Store the ordered names and hashes in a manifest before training. Verify the actual loaded density identifiers against it, including uniqueness, expected cardinality and base-shape disjointness.

Use `val_flat` exclusively for confirmation. Its pedestal, blurred, broad and ring distributions assess a shift toward flatter targets.

### 6.2 P0a — Mandatory inference gate

First run the structural and inference-only tests.

```powershell
& $python test_unet2.py
& $python test_unet2_cache.py
& $python test_unet2_integration.py --inference_only
& $python "$stage\test_stageA_probes.py"
```

Then benchmark untrained models on an otherwise idle RTX 2070 SUPER.

```powershell
& $python "$stage\a3_latency.py" `
  --untrained `
  --models unet2 unet2_conv dit12 dit6 `
  --device cuda --precision fp32 `
  --n_shapes 10 --n_samples 16 `
  --nfe 16 --cfg_weight 2 `
  --cfg_modes separate `
  --kv_storage expand `
  --warmup 10 --repeats 30 `
  --interleave --profile_kernels `
  --out "$stage\results\e2_p0_primary.json"
```

Use identical 25-point inputs, 256 conditioning particles, initial noise, starts and start inpainting. Eager execution throughout. Include cache preparation in full-plan timing.

For each model and shape, retain raw synchronized wall-clock repetitions. Report per-shape median, aggregate median of shape medians, p90 and p95. Rotate model order between repetitions.

**Mandatory gate**

\[
\boxed{
\operatorname{median}_{\mathrm{shape}}(T_{\mathrm{unet2}})
<
\operatorname{median}_{\mathrm{shape}}(T_{\mathrm{DiT12}})
}
\]

Both measurements use separate cached branches, identical storage policy and the same benchmark run.

- Pass — proceed to training calibration.
- Fail — profile and revise before any training.
- A marginal difference warrants a repeat with fresh interleaving to check timing stability.
- DiT-6 and Candidate A are reported regardless of ranking. Neither vetoes the primary model.

The stronger engineering target remains ≤230 ms and ≤80% of matched DiT-12 latency.

### 6.3 P0b — Secondary systems comparison

```powershell
& $python "$stage\a3_latency.py" `
  --untrained `
  --models unet2 unet2_conv dit12 dit6 `
  --device cuda --precision fp32 `
  --n_shapes 10 --n_samples 16 `
  --nfe 16 --cfg_weight 2 `
  --cfg_modes separate split constant `
  --kv_storage expand repeat `
  --warmup 10 --repeats 30 `
  --interleave --profile_kernels `
  --out "$stage\results\e2_p0_systems.json"
```

Report the fastest numerically validated fused configuration for each architecture alongside matched-mode comparisons. Include K/V preparation time and memory.

CUDA Graphs and compilation remain independent subsequent systems experiments.

### 6.4 P0c — Training throughput and memory

After passing P0a, complete the optimization tests and profile all four P1 models.

```powershell
& $python test_unet2_training.py --device cuda
& $python test_unet2_integration.py

& $python "$stage\p0_train_throughput.py" `
  --models unet2 dit12 dit6 unet `
  --db $db --seed 42 `
  --precisions fp32 fp16 `
  --micro_batches 8 16 32 64 `
  --mini_batch 256 `
  --recipe lm630 `
  --warmup_updates 5 --timed_updates 20 `
  --out "$stage\results\e2_p0_training.json"
```

Profile complete effective updates with actual Sinkhorn, augmentation, particle sampling, gradient accumulation, optimizer, scaling and EMA.

Select one precision and one physical microbatch supported reliably by all four models, retaining memory headroom. Prefer FP32 when feasible within the time budget. Otherwise use validated scaled FP16 for all four and label the pilot as a precision proxy.

Keep the existing `diameter=None` in `ergodic_metric.py`. The installed GeomLoss implementation estimates it across flattened batch inputs. Equal physical microbatches reduce this source of confounding, although accumulation still need not reproduce the original physical B=256 schedule exactly.

A later recipe experiment can explicitly fix the diameter, validate its treatment of predicted endpoints outside the unit square and compare losses and gradients.

### 6.5 P1 — Matched-update screening

**Mandatory models:** `unet2`, DiT-12, DiT-6 and the old start-conditioned U-Net. Train all four from fresh initialization.

Retain the original 630 recipe from v1 §6.1.

| Setting | Value |
|---|---|
| Database | `ergodic_dataset_lm_nxi25.db` |
| Training trajectory rows × copies | 6,816 × 25 |
| Effective batch | 256 |
| Model dimensions | `nxi=25`, `nd=2`, `D=384` |
| Particle sampling | 256, uniform |
| Targets | Exact control points |
| Source and time | Independent Gaussian source, uniform time |
| Start inpainting | Enabled |
| CFG dropout | 0.1 |
| Auxiliary objective | Debiased Sinkhorn, weight 630, \(t^2\) |
| Blur / scaling / render points | 0.05 / 0.5 / 128 |
| Optimizer | AdamW, LR \(10^{-4}\), weight decay \(10^{-4}\) |
| Schedule | 180-epoch cosine, minimum \(10^{-5}\), no warm-up |
| Gradient clipping | 1.0 |
| Augmentation | Existing rotation, scale, translation, noise and clipping |
| Pilot seed | 42 |
| EMA | 0.999, raw primary |

Preserve the existing treatment of dropped examples in the auxiliary objective.

There are 170,400 examples and 666 successful logical updates per complete epoch. The full reference budget remains 119,880 updates per model and seed.

#### Budget selection

Let \(\tau_j\) denote measured seconds per effective optimizer update for each of the four models. Using the v1 three-hour planning envelope with 30 minutes initially reserved for setup and evaluation,

\[
U_{\max}=
\left\lfloor
\frac{9000}
{\tau_{\mathrm{unet2}}+\tau_{\mathrm{dit12}}+
 \tau_{\mathrm{dit6}}+\tau_{\mathrm{unet}}}
\right\rfloor.
\]

Choose the largest feasible common budget from

\[
\{333,\ 666,\ 1332,\ 1998\}.
\]

Adjust the reserved time upward if measured evaluation overhead requires it. If 333 updates do not fit, report the measured minimum required budget and defer the matched pilot. Do not silently drop a baseline.

Use snapshots at all listed milestones up to the selected budget. Keep the full 180-epoch scheduler horizon and stop via `--max_updates`.

#### Commands

The example below assumes P0 selected microbatch 16, FP16 and 1,332 updates. Replace these three values with the actual P0 selections.

```powershell
$micro = 16
$precision = 'fp16'
$updates = 1332
$snapshots = '333,666,1332'

$common = @(
  '--db', $db,
  '--nxi', '25', '--nd', '2', '--D', '384',
  '--n_particles', '256',
  '--sample_mode', 'uniform',
  '--copies_per_char', '25',
  '--p_flip', '0.0',
  '--target_cps', '--start_inpaint',
  '--epochs', '180',
  '--mini_batch', '256',
  '--micro_batch', "$micro",
  '--precision', $precision,
  '--seed', '42',
  '--lr', '0.0001',
  '--p_drop', '0.1',
  '--cfg_weight', '2',
  '--lambda_erg', '630',
  '--erg_metric', 'sinkhorn',
  '--sinkhorn_blur', '0.05',
  '--sinkhorn_scaling', '0.5',
  '--erg_t_power', '2',
  '--erg_pts', '128',
  '--max_updates', "$updates",
  '--eval_snapshots', $snapshots,
  '--snapshot_dir', 'evaluation_snapshots\e2',
  '--save_every', '1',
  '--keep_checkpoints', '1',
  '--viz_every', '0',
  '--no_final_viz',
  '--tag', 'E2P1'
)

$runner = 'flow_matching_runner_start.py'

& $python $runner @common --backbone unet2 `
  --unet2_mid_dim 512 --unet2_depth 3 `
  --unet2_mid_type transformer --unet2_time_scale 1000

& $python $runner @common --backbone dit `
  --dit_depth 12 --dit_heads 6 --dit_mlp_ratio 4

& $python $runner @common --backbone dit `
  --dit_depth 6 --dit_heads 6 --dit_mlp_ratio 4

& $python $runner @common --backbone unet
```

Execute sequentially, checking each exit status and completed-update count before continuing. Record per-update CFM, unweighted and weighted Sinkhorn loss, gradient norms, LR, EMA status, examples processed, wall time and peak memory.

### 6.6 Evaluation and confirmation

Register every snapshot in the generated model manifest. Evaluate raw weights at each milestone on the frozen development set. Evaluate EMA weights separately at the final pilot milestone.

Example for the final 1,332-update raw comparison:

```powershell
& $python "$stage\run_stageA_probes.py" `
  --model_manifest evaluation_snapshots\e2\manifest.json `
  --models unet2_s42_u1332 dit12_s42_u1332 `
           dit6_s42_u1332 unet_s42_u1332 `
  --set dev --n_shapes 25 `
  --configs deployment --deployment_only `
  --device cuda `
  --out "$stage\results\e2_p1_dev.csv"
```

Preserve Stage A's existing pairing of starts, particles and initial noise. Use Euler 16, CFG 2, 16 candidates, degree-five splines, 128 evaluation points and \(K=10\).

Select the candidate minimizing \(E_{\mathrm{param}}\), then run the existing Adam refinement with \(\beta=100\), arc-length weighting and 200 iterations.

| Priority | Metrics |
|---|---|
| Primary quality | `p1_e_arc_it200` |
| Warm-start quality | `raw_e_arc_sel`, `p1_e_arc_it20`, `p1_e_arc_it50` |
| Diagnostics | Raw mean/best error, Hellinger distance, length, diversity |
| Correctness | Exact start satisfaction |
| Efficiency | Sampling, rendering, selection, refinement and total P1 time |

Use the same separate-branch scheduling for the primary quality comparison. Report fused deployment latency separately after equivalence validation.

Before inspecting confirmation results, freeze the selected architecture, update milestone, raw-weight selection and practical non-inferiority margin. Use the paired Stage A development log-ratio spread to assess whether the proposed 5% margin can be meaningfully resolved.

Run the frozen confirmation comparison with `--set confirm --n_shapes 24` and a dedicated output CSV.

For paired errors, report

\[
r_i=\log\frac{E_{U,i}+\epsilon}{E_{D,i}+\epsilon}.
\]

Report the geometric interpretation of the median log ratio and a paired 95% bootstrap interval. Resample confirmation **base shapes**, retaining their density variants together. Keep seeds paired when multiple training seeds become available.

A non-inferiority conclusion requires the upper confidence limit to lie below the preregistered margin. An inconclusive interval remains inconclusive.

### 6.7 Decision rules and outputs

| Outcome | Action |
|---|---|
| `unet2` fails the primary P0 latency gate | Profile and revise before training. |
| `unet2` passes P0 and trains reliably | Continue matched-update evaluation. |
| DiT-6 matches or exceeds `unet2` quality and speed | Report the full-resolution control as a serious alternative. |
| `unet2` shows multimodal underfitting | Investigate bottleneck depth four as the first architecture ablation. Recheck its budget and latency. |
| Early learning curves differ slightly | Retain the models for longer comparison. |
| Confirmation is statistically inconclusive | Report uncertainty and avoid claiming equal quality. |

Expected artifacts:

```text
results/e2_p0_primary.json
results/e2_p0_systems.json
results/e2_p0_training.json
results/e2_split_manifest.json
evaluation_snapshots/e2/manifest.json
evaluation_snapshots/e2/<run_id>/u*.pt
results/e2_p1_dev.csv
results/e2_p1_dev_ema.csv
results/e2_p1_confirm.csv
```

The full-budget follow-up retains v1 §6.3's matched-seed strategy, immutable learning-curve snapshots and final-epoch primary comparison. P1 is an implementation and early-learning screen. It cannot establish full-budget quality equivalence.

---

**Review status.** Claude Code's round-one revision and Antigravity's round-one blocker have been addressed in this specification. Round-two peer approval remains outstanding.

**Verification scope.** Repository paths, loader behavior, checkpoint rotation, Stage A interfaces, Sinkhorn diameter handling and dataset identifiers were checked locally. Parameter and MAC totals were independently recalculated. No repository files were written, training started, GPU accessed or remote commands executed. Kernel counts, latency and model quality remain to be measured.