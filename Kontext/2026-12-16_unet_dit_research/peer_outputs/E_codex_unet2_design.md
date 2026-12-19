# Track E — U-Net v2 for particle-conditioned flow matching

**Design proposal for review · 17 December 2026**

I recommend a **two-resolution convolutional U-Net with a shallow transformer bottleneck**, retaining 25 → 13 → 25 control-point tokens, using widths 384 → 512 → 384, and injecting particle information through five cross-attention layers with independently cacheable keys and values.

The proposed architecture has **20.08 M parameters** and requires **8.02 G MACs per cached CFG evaluation** under the current Stage A sampling schedule, compared with 21.31 G for `dit630`.

My engineering target is **170–230 ms for 16 candidates × 16 Euler steps, CFG = 2**, against the reported approximately 290 ms for `dit630`. This is a forecast that needs GPU verification. The quality advantage remains an empirical hypothesis.

| | `unet630` | `dit630` | **`unet2` proposed** |
|---|---:|---:|---:|
| Parameters | 87.49 M | 39.96 M | **20.08 M** |
| Trajectory resolutions | 25 / 13 / 7 | 25 | **25 / 13** |
| Maximum hidden width | 1536 | 384 | **512** |
| Particle cross-attention layers | 3 | 12 | **5** |
| Self-attention layers | 1 | 12 | **3** |
| Uncached forward, B = 32 | 107.46 G | 53.06 G | **22.20 G** |
| Cached CFG evaluation, 16 + 16 | 20.83 G | 21.31 G | **8.02 G** |
| One-time conditioning cache | 2.71 G | 0.97 G | **0.44 G** |
| Sampling latency | 450–500 ms | ~290 ms | **170–230 ms target** |

The parameter counts were checked using the repository venv on CPU. The MAC counts are analytical and include the actual baseline layer dimensions. I also loaded both production checkpoints strictly, inspected their metadata, timed short CPU forwards, and checked the proposed odd/even sampling geometry.

No repository files were written, no training was started, and no GPU or cluster commands were used.

---

# 1. Critique of the current U-Net

All file and line references below are relative to `thesis_architecture/`.

I agree with A1–A4 in the synthesis. The most important additional finding is that **the computational explanation changes substantially once conditioning is cached**.

## 1.1 The cached U-Net already has slightly fewer MACs than the DiT

The current U-Net spends most of its uncached arithmetic on particle projections. Removing those projections changes the comparison.

| Computation, B = 32 | `unet630` | `dit630` |
|---|---:|---:|
| Particle tokenizer | 1.82 G | 1.82 G |
| Particle K/V preparation | 84.56 G | 28.99 G |
| Remaining trajectory computation, excluding particle attention products | 20.59 G | 20.37 G |
| Particle attention products, full cloud for both branches | 0.50 G | 1.89 G |
| **Total uncached** | **107.46 G** | **53.06 G** |
| **Total cached, full-cloud B = 32** | **21.08 G** | **22.25 G** |
| **Total cached, Stage A null compression** | **20.83 G** | **21.31 G** |

That last row is important. The reported cached U-Net still takes approximately 1.6 times as long as the DiT.

Consequently, a redesign that merely reduces the particle projection cost will probably improve training and uncached inference substantially, while leaving much of the deployment latency problem unresolved.

The architecture needs to reduce the following as well.

- Weight traffic per velocity evaluation.
- Convolution and normalization kernel overhead.
- Repeated changes between sequence-major and channel-major layouts.
- Very wide matrix operations on short trajectories.
- The number of sequential operations on the critical path.

### Short CPU measurements

I timed five forwards after warm-up using four CPU threads, FP32, `torch.no_grad()`, random inputs with production dimensions, and the repository's existing cached implementation.

| Forward | Current U-Net | DiT-S |
|---|---:|---:|
| Native B = 32 | 1,270 ms | 711 ms |
| Cached, two B = 16 branches | 323 ms | 311 ms |

Selected native U-Net module timings from forward hooks:

| Module | Median CPU time |
|---|---:|
| `particle_tokenizer` | 24.5 ms |
| `enc1` | 9.4 ms |
| `enc2` | 18.2 ms |
| `enc3` | 40.8 ms |
| `bot1` | 46.7 ms |
| `self_attn` | 25.9 ms |
| `bot_cross_attn` | **680.5 ms** |
| `bot2` | 54.3 ms |
| `dec1` | 43.8 ms |
| `dec1_cross_attn` | **210.5 ms** |
| `dec2` | 20.1 ms |
| `dec2_cross_attn` | **78.5 ms** |

These measurements corroborate the uncached arithmetic breakdown. They cannot establish GPU kernel bottlenecks or predict RTX 2070 SUPER latency directly. A3's GPU profile remains necessary.

## 1.2 The bottleneck uses enormous capacity for very little spatial interaction

Relevant code in `flow_matching_cond_particles_start.py`:

- `UNetBackboneParticles`, lines 157–201.
- `ConvResBlock`, lines 106–132.
- Bottleneck self-attention, lines 183–189.

At \(L=7\), \(D=1536\), the self-attention layer spends approximately

\[
4LD^2 = 66.06\text{ M MACs}
\]

per sample on its four dense projections. Its actual pairwise attention operations require

\[
2L^2D = 0.151\text{ M MACs}.
\]

The ratio is approximately **439:1**.

The model is paying primarily to transform 1536-dimensional feature vectors. Seven-token attention itself is almost free.

The same applies to the two convolutional bottleneck blocks. Each contains approximately 15.35 M parameters and consumes 100.27 M MACs per sample, including FiLM.

### Receptive-field calculation

For the current network, ignoring the additional position coupling introduced by GroupNorm:

| Stage | Length | Theoretical receptive field in input control points |
|---|---:|---:|
| MPD stem | 25 | 3 |
| `enc1` | 25 | 7 |
| `enc2` | 13 | 13 |
| `enc3` | 7 | 25 |
| `bot1` | 7 | 41 |
| `bot2` | 7 | 57 |

`enc3` already has a nominal receptive field spanning the entire input length. The two bottleneck convolutions therefore provide diminishing returns **as a means of expanding the receptive field**.

They may still be valuable for nonlinear feature processing, especially `bot2` after particle attention. That function does not require 1536 channels.

I would eliminate the seven-token level entirely.

## 1.3 The first particle interaction happens too late

`flow_matching_cond_particles_start.py:178–201`

The existing order is approximately:

```text
Trajectory stem
    → enc1 → enc2 → enc3
    → bot1 → self-attention
    → first particle cross-attention
    → bot2
    → decoder cross-attention at 13
    → decoder cross-attention at 25
```

Both long skips are formed before the network has observed the target density.

This gives the decoder high-resolution information about \(x_t\), the start and time, while target-dependent features first appear after two reductions in resolution.

I see two disadvantages.

1. The downsampling path cannot learn to preserve trajectory features according to the particular target density.
2. The final cross-attention is followed directly by the pointwise flow head. There is no subsequent local convolution to reconcile neighboring control-point updates.

The second issue is particularly relevant to coverage. If adjacent control points independently attend to different density peaks, the current architecture relies heavily on their earlier shared representation to keep the resulting velocity field coherent.

My proposed ordering is:

```text
Local convolution → particle attention → local convolution
```

at both ends of the U-Net.

## 1.4 The decoder is unnecessarily expensive

`flow_matching_cond_particles_start.py:175–176, 194–200`

The first decoder concatenates 1536 upsampled channels and 768 skip channels. Its first convolution therefore operates on 2304 input channels.

The decoder also uses a separate learned residual projection for the same concatenated input.

For `dec1`, the total is approximately:

- 9.44 M parameters.
- 115.61 M MACs per sample.
- 3.70 G MACs at B = 32.

This single decoder block consumes nearly 18% of the current U-Net's cached trajectory arithmetic.

I recommend projecting the concatenated skip features once with a pointwise linear layer. Subsequent residual blocks then operate at the reduced decoder width.

## 1.5 The attention implementation has avoidable overhead

`flow_matching_cond_particles_start.py:134–155, 187`

Two details are worth addressing.

**Attention weights are requested and discarded.** The current calls to `nn.MultiheadAttention` use the default `need_weights=True`, although neither returned attention matrix is consumed.

The cached implementation already avoids some of this overhead through `F.scaled_dot_product_attention` and `need_weights=False` in `stageA_model_probes/sampler_variants.py:72–85, 159`.

**Attention width is tied to convolution width.** The bottleneck cross-attention projects particles from 384 to 1536 dimensions using an MLP, then applies the internal MHA K/V projections.

There is no requirement that attention use every convolutional channel as its internal dimension.

A 512-dimensional trajectory representation can query 384-dimensional particle features through

```text
Q        Linear(512, 384)
K, V     Linear(384, 768)
output   Linear(384, 512)
```

with six heads of dimension 64.

This is simpler to cache and substantially cheaper.

## 1.6 Time conditioning deserves two separate decisions

`flow_matching_cond_particles_start.py:48–66, 315–317`

`flow_matching_cond_particles_dit.py:81–103, 259–262`

I agree with the synthesis that the current U-Net has weak temporal bandwidth. The direct correction is to reuse the DiT timestep embedding, including the factor of 1000.

However, Stage A's RK2 observations introduce a legitimate concern. A high-bandwidth representation can also fit rapidly varying functions of time.

The existing results do not establish that the 1000 multiplier causes the observed solver behavior. The two models differ in many other respects.

My recommendation is to:

- Use the DiT timestep embedding in the primary `unet2`.
- Expose the multiplier as checkpointed metadata.
- Consider a separate 100 versus 1000 ablation if time-variation diagnostics warrant it.

This keeps temporal encoding comparable to the strongest baseline.

## 1.7 Global conditioning should remain separate from density conditioning

The current models have a useful CFG property:

\[
v_{\mathrm{guided}}
=
v(x_t,t,p_0,\varnothing)
+
w\big[
v(x_t,t,p_0,P)-v(x_t,t,p_0,\varnothing)
\big].
\]

The start remains present in both branches.

The new design should preserve this exactly. In particular, if a pooled density summary is added later, it must share the particle dropout decision. Otherwise the null branch will leak density information.

## 1.8 B4 from the synthesis is a useful control, but insufficient as the final redesign

The proposed B4 change from \(D_4=4D\) to \(D_4=2D\) reduces the old U-Net to approximately 38.2 M parameters.

That is a well-motivated comparison if the scientific question is how much the oversized bottleneck contributes.

It retains several existing limitations:

- Three resolution levels.
- Late density injection.
- Redundant K/V preprocessing.
- Wide decoder fusion.
- Post-addition SiLU.
- Position-mixing GroupNorm.
- No local processing after the final particle attention.

I would retain B4 as an optional diagnostic control. I would spend the main retraining budget on the stronger design below.

---

# 2. Candidate designs (2–3)

I considered two designs seriously. They share the same conditioning interface, stem, resolution geometry and output head so their architectural differences are easy to interpret.

## 2.1 Shared design decisions

### Representation

```text
x_t        (B, L, nd)
t          (B,)
start      (B, nd) or None
particles  (B, N, 3)

L = 25
N = 256
nd = 2
D = 384
C = 512
```

The state continues to contain coordinates only.

The stem is a temporal `Conv1d(nd, 384, kernel_size=3, padding=1)` followed by fixed sinusoidal position embeddings in trajectory order.

This preserves the direct coupling of \(c_0\) and \(c_1\) needed for the initial tangent.

The distinction between the geometric spline and the learned velocity field is important. B-spline continuity comes from the representation and knot structure. A kernel of size three provides a local inductive bias and can learn finite-difference filters. It does not independently guarantee dynamically feasible motion.

### Time and start conditioning

Both candidates use:

\[
c = E_t(1000t) + E_s(p_0)
\]

with \(c\in\mathbb R^{384}\).

- `TimestepEmbedder` from `flow_matching_cond_particles_dit.py`.
- `StartEmbedding` from `flow_matching_cond_particles_start.py`.
- The same eight start-frequency bands as the baselines.
- The start contribution is omitted when `start=None`.
- Every convolutional residual block receives its own zero-initialized FiLM projection.

### Particle conditioning

Reuse the existing `ParticleTokenizer(384)` unchanged for the primary comparison.

```text
(x, y)
  → Gaussian Fourier features, σ = 1, 192 features
  → concatenate μ
  → Linear(193, 384)
  → SiLU
  → Linear(384, 384)
  → LayerNorm
  → 256 particle tokens
```

The strong observed sensitivity to \(\mu\) argues against redesigning the tokenizer before establishing whether the trajectory backbone helps.

Each cross-attention layer has its own K/V projection. All use internal attention dimension 384 and six heads.

### Convolutional residual block

For a width \(d\), use the following block, denoted `R(d)`:

```text
X ────────────────────────────────────────────────┐
│                                                 │
└→ LN → FiLM(c) → SiLU → Conv1d(k=3)             │
                     → LN → SiLU → Conv1d₀(k=3)   │
                                                 ↓
                                                Add
```

More precisely,

\[
\begin{aligned}
(\gamma,\beta)&=W_c\,\mathrm{SiLU}(c),\\
h&=\mathrm{Conv}_1\left(
\mathrm{SiLU}((1+\gamma)\mathrm{LN}(X)+\beta)
\right),\\
Y&=X+\mathrm{Conv}_{2,0}
\left(\mathrm{SiLU}(\mathrm{LN}(h))\right).
\end{aligned}
\]

- LayerNorm is applied across channels independently at each control point.
- Internal LayerNorm uses `elementwise_affine=False`, `eps=1e-6`.
- The FiLM projection and the second convolution have zero-initialized weights and biases.
- No activation follows the residual addition.
- No dropout is added to the main variant.

At initialization, the block is exactly the identity.

### Particle cross-attention block

Denote a particle attention block by `X(d)`.

\[
\begin{aligned}
Q &= W_q\,\mathrm{LN}(X),\\
[K,V]&=W_{kv}P,\\
Y &= X+W_{o,0}\,\mathrm{SDPA}(Q,K,V).
\end{aligned}
\]

Dimensions:

| Projection | Shape |
|---|---|
| Query | \(d\rightarrow384\) |
| K/V | \(384\rightarrow768\) |
| Output | \(384\rightarrow d\) |
| Heads | 6 |
| Head dimension | 64 |

Use a bias-free fused K/V projection, biased query/output projections, and a zero-initialized output projection.

The tokenizer already applies LayerNorm to particle features. No additional particle-side MLP is necessary.

### Resolution geometry

Use exactly one learned stride-two convolution.

For arbitrary input length \(L\):

\[
L_p =
\begin{cases}
L & L\text{ odd},\\
L+1 & L\text{ even},
\end{cases}
\qquad
L_c=\frac{L_p+1}{2}.
\]

1. If \(L\) is even, replicate-pad one feature vector on the right before downsampling.
2. Apply `Conv1d(384, 512, kernel_size=3, stride=2, padding=1)`.
3. Upsample to \(L_p\) with linear interpolation and `align_corners=True`.
4. Crop to the original length \(L\).
5. Concatenate with the original high-resolution skip.
6. Apply `Linear(896, 384)`.

| Original length | Padded length | Coarse length | Output |
|---:|---:|---:|---:|
| 19 | 19 | 10 | 19 |
| 20 | 21 | 11 | 20 |
| 24 | 25 | 13 | 24 |
| **25** | **25** | **13** | **25** |
| 26 | 27 | 14 | 26 |
| 32 | 33 | 17 | 32 |
| 33 | 33 | 17 | 33 |

This produces coarse centers at \(0,2,4,\dots\). For the production case, interpolation restores every coarse center exactly.

I verified the linear-grid reconstruction on CPU for lengths 2, 3, 7, 12, 24, 25, 26, 32 and 33.

An important limitation is that this addresses grid alignment. It does not prove that the learned stride-two convolution prevents aliasing.

### Output head

Use the DiT-style final layer:

```text
LN → adaptive shift and scale from c → Linear₀(384, nd)
```

The adaptive modulation and final projection are zero-initialized.

The initial network predicts zero velocity. Residual blocks begin as identities, while the convolutional stem, downsampling and skip projection provide the nonzero internal feature path.

### Initialization principle

There must be **one effective zero mechanism per residual output**.

In particular, avoid combining an exactly zero residual gate with an exactly zero output projection in the same multiplicative branch:

\[
Y=X+\underbrace{g_0}_{0}
\underbrace{W_{o,0}}_{0} h.
\]

Both factors would receive zero gradients at initialization.

The proposed blocks use zero output projections, with additive shift and \(1+\text{scale}\) modulation. Those modulation layers do not multiply a branch by a zero gate.

---

## 2.2 Candidate A — Conditional convolutional U-Net

**17.02 M parameters · 7.12 G cached MACs**

This is the most conservative trajectory architecture.

It follows the temporal convolution and FiLM approach of [Chi et al., Diffusion Policy](https://arxiv.org/pdf/2303.04137) and the conditional B-spline U-Net in [Carvalho et al., Motion Planning Diffusion](https://arxiv.org/html/2412.19948v1).

### Architecture

```text
                         t ──→ Time embedding ──┐
                     start ──→ Start embedding ─┴→ c
                                                    │
particles ──→ Particle tokenizer ──→ cached K/V      │
                                      │             │
x_t                                   │             │
 │                                    │             │
Conv1d(k=3) + position encoding       │             │
 │                                    │             │
25 × 384   R → X → R  ──────────────────────────── skip
              ↑                       │
              └───────────────────────┤
 │                                    │
Downsample k=3, stride=2              │
 │                                    │
13 × 512   R → X → R → R → X → R      │
               ↑           ↑          │
               └───────────┴──────────┤
 │                                    │
Aligned linear upsampling             │
 │                                    │
25 × 512                              │
 │                                    │
Concatenate skip → Linear(896,384)    │
 │                                    │
25 × 384   R → X → R                  │
               ↑                      │
               └──────────────────────┘
 │
Adaptive output head
 │
25 × 2 velocity
```

Each `R` is conditioned on \(c\).

| Component | Configuration |
|---|---|
| Encoder | 2 residual convolution blocks, 1 cross-attention |
| Bottleneck | 4 residual convolution blocks, 2 cross-attentions |
| Decoder | 2 residual convolution blocks, 1 cross-attention |
| Self-attention | None |
| Particle attention | 4 layers |
| Convolution kernels | 3 |
| Total learned temporal convolutions including stem/downsample | 18 |

### Quantitative budget

| Quantity | Candidate A |
|---|---:|
| Parameters | 17,021,122 |
| Trainable parameters | 17,020,930 |
| Uncached B = 32 | 18.84 G MACs |
| Cached B = 32, full cloud | 7.36 G MACs |
| Cached CFG, 16 + 16 | 7.12 G MACs |
| Per-plan conditioning preparation | 0.36 G MACs |
| Complete 16-NFE cached plan | 114.30 G MACs |
| Relative cached arithmetic vs DiT | 33.4% |
| Expected RTX 2070 SUPER latency | 180–250 ms |
| Expected relative latency | 0.62–0.86× DiT |

The latency interval is deliberately conservative because this candidate contains more temporal convolution operations than Candidate B.

### Why it could work

The convolutional path has a sufficiently large theoretical receptive field for the entire 25-point trajectory. A full-resolution skip preserves local corrections and densely sampled trajectory features.

The architecture provides a fairly strong inductive bias for trajectory continuity. With 2,272 training densities, that is attractive.

### Principal risk

Coverage involves allocating a limited trajectory budget across spatially separated peaks.

Cross-attention allows each control point to retrieve information about the density independently. It does not directly tell a control point which other peaks have already been assigned to distant trajectory positions.

The convolutional path can learn that coordination, but it may require a more difficult routing computation than explicit self-attention.

The relevant failure mode would be locally smooth trajectories that repeatedly visit one mode while neglecting another.

---

## 2.3 Candidate B — Convolutional U-Net with a shallow transformer bottleneck

**20.08 M parameters · 8.02 G cached MACs**

**This is my recommendation.**

The design combines local temporal convolutions with an explicit mechanism for trajectory-wide coordination.

The precedent is closest to the convolutional/transformer hierarchy in [Hoogeboom et al., simple diffusion](https://arxiv.org/pdf/2301.11093). The long skip is also motivated by [Bao et al., U-ViT](https://arxiv.org/abs/2209.12152). These are related architectural ideas from image generation, and their quantitative conclusions require validation in this setting.

### Architecture

```text
Time embedding(1000 t) ──┐
                          ├── c ∈ R^384
Start embedding(p0) ─────┘        │
                                  │
256 × 3 particles                 │
       │                          │
ParticleTokenizer(384)            │
       │                          │
256 × 384 tokens                  │
       │                          │
Five independent cached K/V pairs │
       │                          │
       │                          │
       │         x_t  (25 × 2)    │
       │              │           │
       │        Conv1d(k=3)       │
       │        + position        │
       │              │           │
       ├────→  R → X → R  25 × 384 ──────────────────┐
       │              │                              │
       │        stride-2 Conv                         │
       │              │                              │
       ├────→       T₁  13 × 512                     │
       ├────→       T₂  13 × 512                     │
       ├────→       T₃  13 × 512                     │
       │              │                              │
       │        aligned upsample                     │
       │              │                              │
       │        concatenate ←────────────────────────┘
       │              │
       │        Linear(896,384)
       │              │
       └────→  R → X → R  25 × 384
                      │
               adaptive output
                      │
                  25 × 2
```

### Transformer bottleneck block

Each block \(T_i\) performs three residual updates.

```text
13 × 512
    │
    ├→ LN → FiLM(c) → bidirectional self-attention → Linear₀ → Add
    │
    ├→ LN → particle cross-attention, cached K/V → Linear₀ → Add
    │
    └→ LN → FiLM(c) → MLP(512→1536→512₀) → Add
    │
13 × 512
```

Formally:

\[
\begin{aligned}
H_1 &= H + \operatorname{SA}_0(
      \operatorname{mod}(\operatorname{LN}(H),c)),\\
H_2 &= H_1 + \operatorname{CA}_0(
      \operatorname{LN}(H_1),K_i,V_i),\\
H_3 &= H_2 + \operatorname{MLP}_0(
      \operatorname{mod}(\operatorname{LN}(H_2),c)).
\end{aligned}
\]

| Component | Configuration |
|---|---|
| Self-attention | 8 heads × 64 |
| Cross-attention | 6 heads × 64 |
| Self-attention QKV | `Linear(512, 1536)` |
| Particle query | `Linear(512, 384)` |
| Particle K/V | `Linear(384, 768, bias=False)` |
| Cross-attention output | `Linear(384, 512)` |
| MLP | `512 → 1536 → 512`, GELU |
| Adaptive modulation | `SiLU → Linear(384, 2048)` |
| Positional treatment | Stem positional features propagated through the encoder |
| Attention mask | None, fully bidirectional |

Each transformer block uses approximately 4.10 M parameters.

The expansion ratio is three, compared with four in the current DiT. The reason is to invest capacity in the surrounding convolutional path and keep the bottleneck below 13 M parameters.

### Parameter breakdown

| Component | Parameters |
|---|---:|
| Conditioning, stem, encoder and downsampling | 4.177 M |
| Three transformer bottleneck blocks | 12.309 M |
| Skip fusion, decoder and output head | 3.594 M |
| **Total** | **20.080 M** |

Approximately 61% of parameters operate in the three bottleneck blocks. That is a deliberate concentration of capacity at 13 tokens, with a much smaller absolute budget and a modest 1.33× width increase over the full-resolution representation.

### Computational breakdown

| Component | B = 32 MACs |
|---|---:|
| Time, start, stem, encoder, downsampling | 1.93 G |
| Three bottleneck transformer blocks, excluding particle attention products and K/V | 3.85 G |
| Decoder, skip fusion, output | 1.96 G |
| Particle attention products, full cloud | 0.56 G |
| **Cached total, full cloud** | **8.30 G** |
| Particle tokenizer, uncached | 1.82 G |
| Five K/V projections, uncached | 12.08 G |
| **Uncached total** | **22.20 G** |

Under Stage A's compressed-null CFG convention:

| Quantity | Candidate B |
|---|---:|
| Parameters | 20,079,682 |
| Trainable parameters | 20,079,490 |
| Cached velocity evaluation, 16 + 16 | **8.02 G MACs** |
| One-time conditioning preparation | **0.436 G MACs** |
| Complete 16-NFE cached plan | **128.78 G MACs** |
| Relative cached arithmetic vs DiT | **37.6%** |
| Expected RTX 2070 SUPER latency | **170–230 ms** |
| Expected relative latency | **0.59–0.79× DiT** |

### Why I prefer it

Candidate B supplies three opportunities to reconcile the whole trajectory with the target distribution.

A plausible functional interpretation is:

1. Form a coarse allocation of trajectory sections to target regions.
2. Exchange information between these sections to coordinate coverage.
3. Refine the allocation before reconstruction at full resolution.

These are hypotheses about what the network can learn. The implementation imposes no semantic assignment to individual layers.

A stronger architectural argument is that any coarse trajectory position can communicate with every other position after one self-attention operation. The surrounding convolutional blocks handle the local relationship between adjacent control points.

Candidate B also has fewer convolutional layers than Candidate A. It could therefore be faster in practice despite requiring approximately 13% more cached arithmetic.

### Principal risk

Three transformer layers might be insufficient to reproduce the iterative density reasoning learned by the 12-block DiT.

The first capacity increase I would try is a fourth transformer bottleneck block. This adds approximately 4.10 M parameters without modifying the resolution hierarchy or conditioning mechanism.

---

## 2.4 MAC accounting and latency assumptions

I used one multiply-accumulate as one MAC. A matrix multiplication requiring \(M\) MACs corresponds approximately to \(2M\) FLOPs under the usual multiply-plus-add convention.

The formulas are:

\[
\begin{aligned}
\operatorname{MAC}_{\mathrm{linear}}
  &= BLd_{\mathrm{in}}d_{\mathrm{out}},\\
\operatorname{MAC}_{\mathrm{conv}}
  &= BL_{\mathrm{out}}k d_{\mathrm{in}}d_{\mathrm{out}},\\
\operatorname{MAC}_{\mathrm{SA}}
  &= B(4Ld^2+2L^2d),\\
\operatorname{MAC}_{\mathrm{CA,cached}}
  &= B(2Ld_qd_a+2LNd_a),\\
\operatorname{MAC}_{\mathrm{KV}}
  &= 2BNd_pd_a.
\end{aligned}
\]

The counts exclude elementwise activations, normalization, interpolation, softmax, tensor copies and kernel-launch costs.

For cached CFG sampling, Stage A executes a conditional B = 16 forward with \(N=256\) and a null B = 16 forward with \(N=1\).

The sampled plan cost is therefore

\[
M_{\mathrm{plan}}
=
M_{\mathrm{cache,cond}}
+M_{\mathrm{cache,null}}
+16\left(M_{\mathrm{cond}}+M_{\mathrm{null}}\right).
\]

| Model | Cached complete plan | Relative to DiT |
|---|---:|---:|
| Current U-Net | 336.07 G | 0.983 |
| DiT-S | 342.00 G | 1.000 |
| Candidate A | 114.30 G | 0.334 |
| **Candidate B** | **128.78 G** | **0.377** |

The existing U-Net's measured latency illustrates why FLOP ratios alone are unreliable. The proposed estimates assume substantial fixed costs and imperfect scaling of the remaining operations.

I would use **230 ms** as a practical design target and the simultaneously measured DiT latency as the actual acceptance criterion.

### Weight and cache footprint

| Model | FP32 parameter storage | Conditional K/V cache, one cloud |
|---|---:|---:|
| Current U-Net | 333.8 MiB | 5.25 MiB |
| DiT-S | 152.4 MiB | 9.00 MiB |
| Candidate A | 64.9 MiB | 3.00 MiB |
| **Candidate B** | **76.6 MiB** | **3.75 MiB** |

These numbers exclude framework workspaces and model activations.

Candidate B halves the stored weights relative to DiT and reduces its K/V cache by approximately 58%. Both effects should help repeated inference.

---

## 2.5 Literature grounding and strength of evidence

| Source | Relevant finding | Design consequence | Evidence for this task |
|---|---|---|---|
| [Chi et al., Diffusion Policy, 2023](https://arxiv.org/pdf/2303.04137) | Temporal CNNs with FiLM are effective action sequence generators | Conditional convolution blocks | Strong architectural precedent |
| [Carvalho et al., MPD, 2024](https://arxiv.org/html/2412.19948v1) | Conditional temporal U-Nets can operate directly on B-spline control points | Local trajectory processing and compact spline representation | Very relevant |
| [Peebles & Xie, DiT, 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Peebles_Scalable_Diffusion_Models_with_Transformers_ICCV_2023_paper.pdf) | Adaptive normalization and identity-preserving initialization improve diffusion transformer design | Zero residual outputs and adaptive normalization | Strong precedent, different data domain |
| [Hoogeboom et al., simple diffusion, 2023](https://arxiv.org/pdf/2301.11093) | Hybrid convolutional/transformer U-Nets support hierarchical processing | Transformer bottleneck with convolutional outer stages | Indirect |
| [Bao et al., U-ViT, 2023](https://arxiv.org/abs/2209.12152) | Long skip connections are useful in transformer-based generative models | Preserve high-resolution trajectory information | Indirect |
| [Dasari et al., 2024](https://arxiv.org/html/2410.10088v1) | Conditioning design and zero initialization are important in robotic diffusion transformers | Stable modulation for time and start | Strong robotics precedent |
| [Ze et al., DP3, 2024](https://arxiv.org/html/2403.03954v1) | Lightweight MLP point-cloud encoders can be effective in robotic policies | Retain a compact particle tokenizer | Relevant, with different pooling requirements |
| [Yang et al., ABPolicy, 2026](https://arxiv.org/pdf/2602.23901) | Bidirectional flow-based generation in B-spline control-point space is viable | Preserve the control-point representation and bidirectional context | Highly relevant representation precedent |

There are two qualifications to the literature synthesis.

First, Dasari et al. replace standard transformer decoder cross-attention with adaptive conditioning in their policy. Their results support the treatment of global conditioning, but they do not establish that our weighted density tokens should also be pooled into one vector.

Second, I found no direct evidence establishing that a 13-token transformer bottleneck is optimal for 25-point ergodic-coverage trajectories. That choice follows from the geometry, arithmetic and data regime of this project.

The thesis should describe it as a task-specific architecture hypothesis.

---

# 3. Recommendation

## 3.1 Freeze Candidate B as `unet2`

The primary configuration should be:

| Hyperparameter | Value |
|---|---|
| Backbone name | `unet2` |
| Base width | 384 |
| Bottleneck width | 512 |
| Encoder convolution blocks | 2 |
| Bottleneck transformer blocks | 3 |
| Decoder convolution blocks | 2 |
| Particle attention layers | 5 |
| Particle attention dimension | 384 |
| Particle attention heads | 6 |
| Self-attention heads | 8 |
| MLP expansion | 3 |
| Temporal convolution kernel | 3 |
| Resolution levels | 2 |
| Time multiplier | 1000 |
| Normalization | Per-token LayerNorm |
| Particle RFF | Existing σ = 1 |
| Global density summary | Disabled |
| QK normalization | Disabled |
| Attention dropout | 0 |
| Residual dropout | 0 |
| Start inpainting | Enabled for the 630 comparison |
| Conditioning cache | Enabled at inference |

### Budget

| Metric | Design value | Acceptance budget |
|---|---:|---:|
| Parameters | 20.08 M | ≤ 22 M for the default configuration |
| Uncached B = 32 | 22.20 G | ≤ 23 G MACs |
| Cached B = 32 | 8.30 G | ≤ 8.5 G MACs |
| Cached Stage A CFG | 8.02 G | ≤ 8.3 G MACs |
| Sampling latency | 170–230 ms forecast | Faster than matched `dit630` |
| Local training memory | To be measured | Fits 8 GB with documented microbatching |

I would resist increasing the model to 40 M parameters merely to match DiT's size.

The research question is whether a more appropriate inductive bias can achieve better quality per unit of inference cost. A 20 M architecture is a stronger result if it succeeds.

## 3.2 Ablation flags

Expose a small set of explicit, checkpointed options.

| Flag | Default | Purpose |
|---|---|---|
| `--unet2_mid_dim` | `512` | Bottleneck width |
| `--unet2_depth` | `3` | Number of transformer blocks |
| `--unet2_mid_type` | `transformer` | `transformer` or `conv`, allowing Candidate A |
| `--unet2_time_scale` | `1000` | Temporal bandwidth |
| `--unet2_particle_rff` | `legacy` | `legacy` or `multiscale` |
| `--unet2_global_cond` | `none` | `none` or `moments` |
| `--unet2_qk_norm` | `False` | Attention stabilization experiment |
| `--unet2_early_cross` | `True` | Disable first encoder attention for an ablation |

I would keep the head dimensions, kernel size and default normalization fixed initially. Excessive configurability makes the pilot harder to interpret and maintain.

### Optional multi-scale RFF

Keep the existing 192 positional features and partition the 96 sampled Fourier frequencies into three groups of 32:

\[
\sigma\in\{1,4,16\}.
\]

This preserves the token MLP dimensions and essentially the same computational budget.

Store the sampled Fourier projection in the checkpoint.

### Optional global density summary

Start with low-order weighted moments:

\[
m=\frac{\sum_i\mu_i p_i}{\sum_i\mu_i+\epsilon},
\]

\[
\Sigma=
\frac{\sum_i\mu_i(p_i-m)(p_i-m)^\top}
{\sum_i\mu_i+\epsilon}.
\]

A compact vector containing the centroid and three independent covariance entries can be embedded through a small MLP and added to \(c\):

\[
c=E_t(t)+E_s(p_0)+E_g(m,\Sigma).
\]

The final global-condition projection should be initialized to zero. Dropped density conditions must receive a learned null summary or an explicitly zeroed summary embedding.

Token-level particle cross-attention remains active.

### Ablation priority

1. Candidate B against DiT and the existing U-Net.
2. Candidate A against Candidate B, testing explicit global trajectory coordination.
3. Candidate B with multi-scale RFF.
4. Candidate B with a global density summary.
5. Bottleneck depth 4 if the three-block model demonstrably underfits.
6. Temporal bandwidth or QK normalization only if diagnostics motivate them.

I would avoid combining optional features in the first experiment.

## 3.3 What stays unchanged

For the primary comparison:

- Same LM training database and split.
- Same exact ground-truth control points.
- Same augmentation, including current clipping behavior.
- Same uniform particle sampling.
- Same density values.
- Same independent Gaussian CFM coupling.
- Same uniform flow time distribution.
- Same start inpainting.
- Same CFG dropout probability.
- Same Sinkhorn auxiliary loss and weighting.
- Same treatment of dropped examples in the auxiliary loss.
- Same autocast policy where hardware permits.
- Same Euler integration and CFG settings.
- Same candidate selection and refinement.

Several of those choices deserve improvement according to the synthesis. They belong in separate experiments.

---

# 4. Implementation plan, file by file

The implementation should happen after review convergence in the requested separate worktree.

## 4.1 New module — `flow_matching_cond_particles_unet2.py`

Suggested public surface:

```python
class ParticleUNet2FlowNetwork(nn.Module):
    def __init__(
        self,
        nxi: int = 25,
        nd: int = 2,
        D: int = 384,
        mid_dim: int = 512,
        depth: int = 3,
        mid_type: str = "transformer",
        time_scale: float = 1000.0,
        particle_rff: str = "legacy",
        global_cond: str = "none",
        qk_norm: bool = False,
        early_cross: bool = True,
        start_inpaint: bool = False,
    ):
        ...

    def encode_condition(
        self,
        particles,
        cond_drop_mask=None,
    ):
        ...

    def forward_cached(self, x, t, start, cond):
        ...

    def forward(
        self,
        x,
        t,
        particles,
        cond_drop_mask=None,
        start=None,
    ):
        cond = self.encode_condition(
            particles, cond_drop_mask
        )
        return self.forward_cached(x, t, start, cond)
```

Internal components:

```text
UNet2Condition
ConditionalConvBlock
CachedParticleCrossAttention
ConditionalTransformerBlock
AlignedDownsample
AlignedUpsample
UNet2Backbone
ParticleUNet2FlowNetwork
unet2_kwargs
```

Reuse the current start embedding, legacy tokenizer and timestep embedder.

Provide a re-export of `generate_particle_trajectories`, mirroring the DiT module. This matters because `model_zoo.generate()` dynamically imports the checkpoint's model module.

### Public attributes

```python
self.nxi
self.nd
self.D
self.null_particle_token
self.start_inpaint
```

Also expose `diffusion_pred` returning `None`, or rely on the same safe `getattr` behavior as the DiT.

Preserve the existing optional `start_inpaint_flag` buffer convention and adoption pre-hook. This allows strict state-dict loading when the constructor is created without the inpainting flag.

### 3D extensibility

The trajectory stem, output head and start embedding must derive their dimensions from `nd`.

The current particle tokenizer is explicitly two-dimensional. Keep its three-channel particle input for this 2D experiment, while separating its construction from the trajectory dimensions.

A future 3D port should introduce a tokenizer for `(x, y, z, μ)` without changing the backbone's internal token interface. The separate SE(3) orientation heads are outside this phase.

## 4.2 Conditioning cache API

This should be a first-class part of the model.

Suggested condition representation:

```python
@dataclass(frozen=True)
class UNet2Condition:
    kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    global_context: torch.Tensor | None = None
```

Each K/V tensor has shape:

```text
(B_cond, 6, N, 64)
```

`B_cond` may be 1 or the trajectory batch size.

### Training

`encode_condition()` must remain differentiable.

```python
tokens = self.particle_tokenizer(particles)

if cond_drop_mask is not None:
    tokens = torch.where(
        cond_drop_mask[:, None, None],
        self.null_particle_token.to(tokens.dtype),
        tokens,
    )

kv = tuple(
    layer.project_kv(tokens)
    for layer in self.particle_attention_layers()
)
```

No `.detach()` and no `@torch.no_grad()` on this method.

Every training example can have its own newly sampled particle cloud. There is no cross-example cache sharing during ordinary training.

### Inference

For a single shared planning cloud:

```python
cond = model.encode_condition(particles[:1])
null = model.encode_condition(None)
```

The `None` convention creates a single learned null token of shape `(1, 1, 384)`.

Repeated identical keys and values have the useful property

\[
\operatorname{softmax}(qK^\top)V=v_{\text{null}}
\]

when every row of \(K\) and \(V\) is identical.

One null token therefore produces the same mathematical cross-attention result as 256 identical null tokens, subject to floating-point ordering.

For the conditional branch, use singleton K/V batch dimensions and broadcast or expand them over candidates. Avoid materializing 16 copies unless a measured backend limitation justifies it.

### Cache lifetime

A condition object belongs to one plan and the current set of model weights.

Do not store cached particle tensors as persistent mutable attributes on the model. This avoids stale conditions after optimizer steps, accidental retention of autograd graphs, and interference between simultaneous plans.

Validate:

- K/V count and ordering.
- Device and compatible dtype.
- Batch compatibility.
- Head dimension.
- Particle count where relevant.
- Presence or absence of the optional summary.

## 4.3 Production sampler — `flow_matching_cond_particles_start.py`

Relevant section: lines 384–529.

Preserve the diffusion dispatch at lines 430–436 and all existing guide, obstacle, integration and start-handling behavior.

Introduce capability-based dispatch:

```python
has_cache_api = (
    callable(getattr(model, "encode_condition", None))
    and callable(getattr(model, "forward_cached", None))
)
```

### Old models

For models without the API, retain the existing forward call and batched CFG expression in their original order.

In particular, preserve:

- Number and order of RNG draws.
- `torch.randn` dimensions and generator.
- The mask layout `[conditional, null]`.
- The `torch.cat` order.
- The existing CFG arithmetic.
- Start resetting before and after the Euler update.
- Obstacle and guidance processing.
- Lambda handling.
- Diffusion dispatch.

This is the lowest-risk route to checkpoint compatibility.

### New models

Determine whether particles were supplied as a shared cloud **before** expanding them at lines 438–442.

Recommended behavior:

| Particle input | Cache behavior |
|---|---|
| `(N,3)` | Encode once and broadcast |
| `(1,N,3)` | Encode once and broadcast |
| `(B,N,3)` | Encode the batch once, preserving distinct clouds |
| Other batch sizes | Raise a descriptive error in the new path |

For pre-expanded identical clouds, optionally detect shared storage through a zero batch stride. Avoid a per-step `torch.equal()` check that forces GPU synchronization.

The initial cached implementation should follow Stage A's branch schedule:

```python
cond = model.encode_condition(particles)
null = model.encode_condition(None)

for step in range(steps):
    v_cond, lam_cond = model.forward_cached(
        x, t, start_b, cond
    )
    v_null, _ = model.forward_cached(
        x, t, start_b, null
    )
    v = v_null + cfg_weight * (v_cond - v_null)
```

This is directly comparable to the experimental cached sampler.

A later inference-only optimization can fuse the conditional/null trajectory computation into a single B = 32 evaluation. That requires handling the unequal K/V sequence lengths without changing CFG semantics. I would benchmark it separately.

## 4.4 Runner — `flow_matching_runner_start.py`

Relevant locations:

| Lines | Change |
|---|---|
| 260–265 | Extend `_backbone_meta(args)` |
| 276–303 | Verify periodic checkpoint metadata |
| 363–471 | Optional seed, matched-update and accumulation support |
| 650–675 | Add a distinct `UNET2` run name |
| 725–738 | Instantiate the new network |
| 790–813 | Verify final checkpoint metadata |
| 954–960 | CLI selection and configuration |
| 977–978 | Preserve diffusion restriction |

Proposed primary CLI selection:

```text
--backbone unet2
--D 384
--unet2_mid_dim 512
--unet2_depth 3
--start_inpaint
```

Checkpoint metadata:

```python
{
    "backbone": "unet2",
    "unet2_version": 1,
    "unet2_mid_dim": 512,
    "unet2_depth": 3,
    "unet2_mid_type": "transformer",
    "unet2_time_scale": 1000.0,
    "unet2_particle_rff": "legacy",
    "unet2_global_cond": "none",
    "unet2_qk_norm": False,
    "unet2_early_cross": True,
    "start_cond": True,
    "start_inpaint": True,
}
```

The existing common metadata supplies `nxi`, `nd`, `D`, `n_particles`, etc.

Preserve the old `_backbone_meta()` behavior for default U-Net runs. Old checkpoints without any `backbone` entry must continue to instantiate the existing architecture.

Add constructor validation for inconsistent widths and attention-head counts.

The existing checkpoint metadata is incomplete for reproducibility. Record the full effective training configuration for new experimental runs in a weights-only-compatible dictionary, including seed, copies, batch size, augmentation, optimizer schedule and auxiliary loss settings.

## 4.5 Loaders

I found three relevant 2D model construction paths.

### `model_zoo.py:54–95`

Add an explicit `unet2` branch before the generic start-conditioned U-Net branch.

Set:

```python
kind = "flow"
module = "flow_matching_cond_particles_unet2"
```

`model_zoo.py:139–153` then uses the re-exported production sampler.

### `exploration/apply_cfm_belief.py:195–244`

Add the same explicit branch before the generic start-conditioned path.

Preserve length-conditioned model precedence and the adopted inpainting flag.

Verify that `self.start_inpaint` agrees with the loaded model, including cases where the state-dict flag supplies the information.

### `exploration/common/planner.py:197–220`

This is an additional loader beyond the two highlighted in the task.

It independently dispatches between DiT and the existing U-Net. Without updating it, some exploration experiments would try to load a `unet2` checkpoint into the old model.

### Recommended shared constructor

I would centralize the three start-conditioned 2D dispatches in a small helper, for example:

```python
def build_start_flow_model(ckpt, *, nxi, nd, D):
    ...
```

This helper should return the model and the corresponding sampler module or function.

The dispatch order remains:

```text
length-conditioned model, handled by current loader
start-conditioned DiT
start-conditioned unet2
start-conditioned legacy U-Net
unconditioned legacy particle model
```

An unrecognized explicit backbone should fail clearly.

The separate `3D_ergodic_learning` models and SE(3) loaders use different signatures. They should remain untouched during the 2D implementation.

## 4.6 Stage A compatibility

### `evaluation_full_matrix/stageA_model_probes/sampler_variants.py`

Current model detection at lines 37–42 relies on structural attributes.

A new U-Net could accidentally satisfy `is_unet()` and enter the hand-written legacy cache path, which expects `bot_cross_attn`, `dec1_cross_attn` and `dec2_cross_attn`.

Add native cache dispatch before those structural checks.

```python
def build_cache(model, particles):
    if has_native_cache(model):
        return model.encode_condition(particles)

    # Existing DiT and U-Net implementation.
```

```python
def cached_velocity(model, x, t, start, cache):
    if has_native_cache(model):
        return model.forward_cached(
            x, t, start, cache
        )[0]

    # Existing DiT and U-Net implementation.
```

This preserves Stage A's Euler, midpoint, Heun and interval-CFG infrastructure.

### `evaluation_full_matrix/phase01_multisolver/model_registry.py`

Extend:

- `CHECKPOINTS_2D`, lines 51 onward.
- Display labels and colors.
- The experiment-specific model selection.

The existing `load_2d_planner()` at lines 122–150 already delegates to `apply_cfm_belief.CfmPlanner`.

Register individual training seeds with distinct names so the Stage A resume keys cannot confuse different checkpoints.

### `evaluation_full_matrix/stageA_model_probes/a3_latency.py`

Reuse the matched-branch benchmark, with an explicit distinction between:

- Native forward without conditioning cache.
- Production sampler.
- Stage A cached sampler.
- Cache construction.
- Cached trajectory-only evaluation.

After the production sampler gains native caching, `prod_ms` will no longer represent an uncached baseline for `unet2`. Its reporting should make that explicit.

### `evaluation_full_matrix/stageA_model_probes/run_stageA_probes.py`

The primary quality calculations are already appropriate.

For the architecture comparison, I would allow a restricted configuration selecting `euler16_cfg2` and P1 without requiring every optional Stage A integrator and P2 sweep. This saves pilot time without altering the evaluated sampling procedure.

---

# 5. Test plan

These tests should be implemented before launching an experiment. The only training-like exception is the deliberately tiny optimization smoke test after the structural tests pass.

## 5.1 Shape and geometry tests

| Test | Cases | Required result |
|---|---|---|
| Trajectory lengths | 6, 7, 12, 19, 20, 24, 25, 26, 31, 32, 33 | Output shape equals input |
| Batch sizes | 1, 2, 16, 32 | Correct broadcasting |
| Particle counts | 1, 32, 127, 256, 512 | No hardcoded N |
| State dimension | 2 and 3 | Correct stem and head dimensions |
| Start | Supplied, omitted | Both work |
| Time | 0, 0.5, 1 | Finite outputs |
| Down/up alignment | Odd and even lengths | Exact reconstruction of linear coarse grid |
| Invalid dimensions | Wrong particle features, batch mismatch | Explicit error |

For full CFM training, require at least two control points when inpainting is enabled. Otherwise the loss over `v[:, 1:]` would be empty.

## 5.2 Initialization tests

Independently exercise each block with random nonzero inputs.

```python
assert torch.equal(conv_block(x, c), x)
assert torch.equal(cross_block(x, kv), x)
assert torch.equal(transformer_block(x, c, kv), x)
```

Also assert:

- Every cross-attention output weight and bias is exactly zero.
- Every self-attention output weight and bias is exactly zero.
- Every residual second-convolution weight and bias is exactly zero.
- Every residual MLP output projection is exactly zero.
- FiLM outputs are exactly zero.
- The final predicted velocity is exactly zero.
- The initial output is finite for both conditional and null inputs.

Test the stem separately by perturbing the first control point and verifying that the representation of the second control point changes.

## 5.3 Cache equivalence

**Avoid a vacuous test.** A zero-initialized output model produces identical velocities for any cache implementation.

For equivalence tests, explicitly activate the zero-initialized projections using a deterministic, small random perturbation or a trained fixture.

Compare:

```python
v_ref, _ = model(
    x, t, particles,
    cond_drop_mask=mask,
    start=start,
)

cond = model.encode_condition(particles, mask)
v_cached, _ = model.forward_cached(x, t, start, cond)
```

Cases:

- All conditional.
- All null.
- Mixed condition dropout.
- Singleton particle cloud broadcast to a batch.
- Distinct clouds per candidate.
- Different times and starts with a reused particle cache.
- BF16 autocast where supported.
- Optional global condition enabled.

Initial numerical targets:

| Comparison | Target |
|---|---|
| Identical FP32 computation path | Exact equality where attainable |
| FP32 equivalent projection/broadcast paths | `atol=1e-6`, `rtol=1e-5` |
| Full FP32 Euler trajectory | `atol=1e-5`, `rtol=1e-4` initially |
| BF16 alternative execution paths | Calibrated against native BF16 numerical variability |

Record maximum absolute and relative errors. Investigate deviations before loosening thresholds.

### Call-count assertions

Use module hooks to verify that one shared-cloud plan with 16 Euler steps and CFG enabled performs:

- Exactly one particle tokenizer call.
- Five conditional K/V projection calls.
- Five null K/V projection calls.
- No additional particle projections inside the integration loop.

This tests the actual efficiency property, in addition to functional correctness.

## 5.4 Legacy production sampler regression

Run old and modified samplers on identical initial noise.

Use:

1. `unet630`.
2. `dit630`.
3. The older `old500` checkpoint.
4. A small synthetic legacy model with `start_inpaint=False`.
5. An existing diffusion checkpoint or dispatch fixture.

Test:

- `num_samples=1` and `16`.
- `cfg_weight=0`, `1`, `2`.
- One shared or already batched particle input.
- With and without start.
- With and without explicit `inpaint_start`.
- One deterministic guide and obstacle fixture.

The legacy branch should yield bitwise equality on the same deterministic backend because its numerical execution order is preserved.

The existing `check_equivalence()` in `sampler_variants.py:276–318` is useful, but it monkey-patches global `torch.randn`. I would prefer paired generators with equal initial state in the new unit tests.

## 5.5 CFG and conditioning semantics

After activating the model's zero-initialized branches:

- Permuting complete particle rows must preserve the prediction within floating-point tolerance.
- Permuting only \(\mu\) should influence the conditional prediction for a nondegenerate fixture.
- For a null condition, changing the entire particle cloud must leave the prediction unchanged.
- Changing the start must still influence the null prediction.
- A mixed CFG dropout batch must agree with the individual branch evaluations.
- The compressed null token must agree with the repeated-token representation.
- No global summary may leak conditional information into the null branch.

The effect-size claim that \(\mu\) matters for coverage belongs in trained-model evaluation. The unit test only establishes a functional conditioning path.

## 5.6 Start inpainting

Test the shared `compute_particle_cfm_loss()` in `flow_matching_cond_particles_start.py:332–382`.

Verify:

1. The input to the network satisfies `xt[:, 0] == start`.
2. A perturbation to only the predicted first-control-point velocity does not change the inpainted CFM loss.
3. The estimated endpoint passed to `ergodic` has the correct start.
4. Both CFG branches see the same start.
5. Each Euler step observes the fixed start.
6. The final output satisfies `cps[:, 0] == start` exactly.
7. Save/load preserves the inpainting flag independently of constructor defaults.

## 5.7 Gradient flow

The zero-initialized architecture requires a staged gradient test.

On the first backward pass, the zero output head intentionally prevents gradients from reaching earlier layers.

Expected behavior:

| Stage | Expected gradient behavior |
|---|---|
| Initial backward | Final velocity projection receives gradients |
| After first head update | Output modulation and residual output projections begin receiving gradients |
| Subsequent updates | Internal convolution, attention, conditioning and tokenizer parameters receive gradients |

Use a deterministic mixed conditional/null batch and multiple distinct starts.

Track cumulative gradient norms for every trainable parameter tensor over approximately 8–16 optimization steps.

Require:

- No unexpected `grad is None` after the relevant paths have opened.
- All gradients finite.
- Every trainable parameter tensor exercises a nonzero gradient path over the test.
- The null token receives gradients from dropped examples.
- The particle tokenizer receives gradients from retained examples.
- Frozen Fourier projections are excluded explicitly.

A permanently zero gradient in an attention branch is a release blocker.

## 5.8 BF16 and memory tests

Run a short forward/backward smoke test with:

- CFM loss only.
- CFM plus the actual Sinkhorn auxiliary loss.
- Mixed CFG dropout.
- A real optimizer step.
- Gradient clipping.
- A repeated step to catch AdamW state allocations.

Measure peak allocated and reserved GPU memory.

The RTX 2070 SUPER requires particular attention here. Turing lacks native Ampere-style BF16 acceleration. PyTorch can report BF16 support including emulation, so check both the actual operations and native support before interpreting performance. See [PyTorch BF16 capability documentation](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html) and [NVIDIA's precision support documentation](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html).

A successful autocast context alone does not establish a fast or fully supported BF16 training path.

## 5.9 Parameter and MAC assertions

For the default 2D configuration:

```text
nxi = 25
nd = 2
D = 384
mid_dim = 512
depth = 3
```

Assert:

```python
assert total_parameters == 20_079_682
assert trainable_parameters == 20_079_490
```

These exact counts assume the layer biases, non-affine internal LayerNorms and frozen RFF parameter treatment specified above.

Also verify:

```text
uncached_B32_MACs      < 23.0 G
cached_B32_MACs        <  8.5 G
cached_CFG16_MACs      <  8.3 G
single_plan_cache_MACs <  0.5 G
```

The MAC counter must explicitly account for SDPA products. Generic module-hook FLOP utilities can miss functional attention.

## 5.10 Tiny overfit test

After all preceding structural tests pass:

- Batch of 4–8 actual trajectory examples.
- Fixed sampled particles.
- Fixed \(x_0\), \(t\), and dropout mask.
- Fixed starts.
- No augmentation changes between iterations.
- Approximately 100–300 optimizer updates.

Run first with CFM only, then with the full 630 loss.

Suggested acceptance criteria:

- At least an 80% reduction in the deterministic CFM-only loss.
- Clear reduction in the full objective.
- No nonfinite losses or gradients.
- Exact start satisfaction.
- Conditional prediction differs meaningfully between target densities.

This is a numerical and implementation smoke test. Its loss values do not predict generalization.

---

# 6. Training and evaluation protocol

## 6.1 Reconstructing the existing recipe

I strictly loaded both production checkpoints on CPU.

| Checkpoint field | `unet630` | `dit630` |
|---|---:|---:|
| `nxi` | 25 | 25 |
| `nd` | 2 | 2 |
| `D` | 384 | 384 |
| `n_particles` | 256 | 256 |
| `epochs` | 180 | 180 |
| `lr` | \(10^{-4}\) | \(10^{-4}\) |
| `sample_mode` | uniform | uniform |
| `p_drop` | 0.1 | 0.1 |
| `cfg_weight` | 2 | 2 |
| `lambda_erg` | 630 | 630 |
| `erg_pts` | 128 | 128 |
| `erg_t_power` | 2 | 2 |
| `target_cps` | True | True |
| `start_inpaint` | True | True |

The corresponding training scripts supply additional details:

- `run_job_start_lm_lambda.bash:34–47`.
- `run_job_start_lm_dit.bash:32–46`.

The matched experiment should reproduce:

```text
Database               ergodic_dataset_lm_nxi25.db
Training rows          6,816
Training densities     2,272
Copies per row         25
Effective batch        256
Optimizer              AdamW
Learning rate          1e-4
Weight decay           1e-4
Gradient clipping      1.0
Schedule               CosineAnnealingLR
Minimum LR             1e-5
Warm-up                0 epochs
Epochs                 180
Particles              256
Particle sampling      uniform
Target                 exact control points
Start inpainting       enabled
CFG dropout            0.1
Auxiliary loss         debiased Sinkhorn
Auxiliary weight       630
Sinkhorn blur          0.05
Sinkhorn scaling       0.5
Time weighting         t²
Spline samples         128
Augmentation noise     0.015
Rotation range         ±20°
Scale range            [0.75, 1.25]
Translation            ±0.08
Flip probability       0
```

I also checked the LM database through a read-only SQLite connection.

| Split | Trajectories | Distinct density parameter records |
|---|---:|---:|
| `train` | 6,816 | 2,272 |
| `val` | 48 | 48 |
| `val_flat` | 72 | 24 |
| `val_start` | 96 | 48 |

None of the validation splits shared an exact canonicalized density parameter record with training. Further checks for related base shapes and near-duplicate densities remain appropriate.

### Exact update budget

The runner tiles every **trajectory row**, including separate starts, at `flow_matching_runner_start.py:205–232`.

\[
N_{\text{epoch}}=6816\cdot25=170400.
\]

The loop at line 436 retains the final partial batch.

\[
U_{\text{epoch}}
=
\left\lceil\frac{170400}{256}\right\rceil
=
666.
\]

Thus:

\[
\boxed{U_{\text{full}}=180\cdot666=119880}
\]

optimizer updates per full run.

This is the appropriate full-budget reference.

## 6.2 Local pilot on the RTX 2070 SUPER

The goal is to establish trainability, early quality and inference speed within a few hours of available GPU time.

### Phase P0 — Timing and memory calibration

Once the existing GPU experiment is finished and the implementation is approved:

1. Test microbatch sizes 8, 16, 32, 64.
2. Increase further for architectures that fit.
3. Include the real Sinkhorn objective.
4. Warm up before timing.
5. Measure effective optimizer-update time, including accumulation.
6. Record peak memory after AdamW state initialization.
7. Select a configuration with sufficient memory headroom.

Initial estimates:

| Model | Initial microbatch | Accumulation for effective B = 256 |
|---|---:|---:|
| Existing U-Net | 16 | 16 |
| DiT-S | 32 | 8 |
| `unet2` | 64 | 4 |

These are starting points for measurement.

For the cleanest pilot, use the same physical microbatch across architectures if the performance cost is acceptable.

### Training memory rationale

Candidate B has approximately 306 MiB of FP32 parameter, gradient and two Adam moment tensors combined.

Its saved K/V activations alone, if stored in BF16, correspond to:

\[
256\cdot256\cdot384\cdot2\cdot5\cdot2
=
480\text{ MiB}.
\]

For DiT's 12 cross-attention layers, the equivalent is approximately 1,152 MiB.

These are partial activation estimates. They exclude normalized features, attention intermediates, convolution workspaces, Sinkhorn tensors and allocator overhead.

The proposed architecture should make 8 GB pilots substantially easier. I cannot guarantee a physical B = 256 on this GPU before a real memory test.

### A subtle gradient accumulation issue

The runner currently has no accumulation support.

Ordinary mean-loss accumulation should weight each microbatch according to its fraction of the effective batch and clip gradients once before `optimizer.step()`.

However, the installed GeomLoss implementation estimates its Sinkhorn annealing diameter across the flattened input batch in:

```text
.venv/Lib/site-packages/geomloss/_legacy/sinkhorn_divergence.py:158
```

Changing the physical microbatch may therefore change the numerical Sinkhorn schedule. The same issue can arise even when the effective batch and all optimizer settings are matched.

I recommend one of two approaches:

1. Use the same physical microbatch across all pilot models and document this as a local proxy.
2. If exact large-batch equivalence is required, validate an implementation retaining the effective-batch Sinkhorn schedule, with explicit loss and gradient comparisons.

Do not assume gradient accumulation is exactly equivalent without testing this dependency.

### Phase P1 — Matched-update screening

Recommended plan:

| Item | Setting |
|---|---|
| Models | Existing U-Net, DiT-S, `unet2` |
| Seed | 42 |
| Effective batch | 256 if feasible |
| Training updates | **1,332 per model**, subject to timing |
| Evaluation checkpoints | 333, 666, 1,332 |
| Scheduler | Prefix of the full 180-epoch schedule |
| Training data | Same LM rows with all starts |
| Evaluation | Fixed Stage A development conditions |

The 1,332-update default corresponds to two production epochs.

A short alternative is 666 updates per model if measured throughput is insufficient.

### Feasibility rule

Let \(\tau_U,\tau_D,\tau_2\) be measured seconds per effective optimizer update.

For a three-hour training budget with 30 minutes reserved for initialization and evaluation:

\[
U_{\max}
=
\left\lfloor
\frac{9000}
{\tau_U+\tau_D+\tau_2}
\right\rfloor.
\]

Choose the largest common budget among 333, 666, 1,332 and 1,998 that fits.

| Sum of effective update times | Approximate time for 1,332 updates/model |
|---:|---:|
| 2 s | 44 min |
| 4 s | 89 min |
| 6 s | 133 min |
| 8 s | 178 min |

The existing `run_job_start_lm_dit.bash:28–30` records historical RTX 3090 timings of 0.126 s/update for DiT and 0.505 s/update for the old U-Net. They support the expectation that the old U-Net will dominate local training time. They do not establish RTX 2070 SUPER throughput.

If native BF16 execution is unavailable or impractically slow, run all three local pilots in the same validated alternative precision and label the result as a proxy. Preserve BF16 for the matched full-budget comparison where supported.

### Seed and RNG control

This is essential for a meaningful architecture comparison.

Calling `torch.manual_seed(42)` once before model construction is insufficient. Different architectures consume different numbers of initialization draws.

Use separate RNG streams or reset the data-stream generators after model construction.

Control:

- NumPy dataset permutation.
- PyTorch epoch permutation.
- Particle sampling.
- Augmentation rotations, scales and translations.
- Augmentation noise.
- CFM source noise.
- Flow time.
- CFG masks.
- Evaluation particles.
- Evaluation initial noise.

The Fourier projection should also be matched across architectures for the primary comparison. The production U-Net and DiT currently contain different sampled RFF matrices, which I confirmed from their checkpoint tensors.

For matched retraining, construct the shared legacy RFF projection from an independent seed.

### Pilot interpretation

A 1,332-update result is approximately 1.1% of the full optimization budget.

Use it to identify:

- Excessive instability.
- Broken conditioning.
- Obvious underfitting.
- Memory limitations.
- Unacceptable latency.

Do not eliminate a technically sound model solely because its early loss is slightly worse. Different architectures can have substantially different learning curves.

## 6.3 Full-budget comparison

Run the following later on appropriately provisioned cluster hardware.

| Model | Epochs | Updates per seed | Seeds |
|---|---:|---:|---|
| Existing U-Net | 180 | 119,880 | 42, 43, 44 |
| DiT-S | 180 | 119,880 | 42, 43, 44 |
| `unet2` | 180 | 119,880 | 42, 43, 44 |

Preferred total: **nine runs**.

Minimum meaningful design: six runs with two matched seeds per architecture.

Use:

- Identical data and controlled random streams.
- Same physical batch where feasible on 24–48 GB hardware.
- Same auxiliary objective.
- Same precision.
- Same augmentation.
- Same evaluation checkpoints.
- Same raw-weight comparison.

The existing production checkpoints remain informative historical references. Their seeds and complete configurations are insufficient for substituting them for the newly controlled baselines.

### Evaluation checkpoints

I suggest evaluation at epochs:

```text
5, 10, 20, 40, 60, 90, 120, 150, 180
```

Plot learning curves against:

- Optimizer updates.
- Training examples processed.
- Actual training wall time.

Use the final epoch for the preregistered primary comparison. Any validation-selected checkpoint result should be reported separately.

### Checkpoint resilience

The current emergency resume mechanism can skip the unfinished portion of an epoch.

For update-matched experiments, store global optimizer step, epoch position, RNG state and sampler permutation. Alternatively, resume from completed epoch boundaries.

An interrupted run must reach the same number of optimizer updates as the other runs.

## 6.4 Inference latency protocol

Use the same RTX 2070 SUPER for all frozen networks after the long-running experiment releases it.

Primary setting:

```text
Device              RTX 2070 SUPER
Precision           FP32
Candidates          16
Control points      25
Particles           256
Integrator          Euler
NFE                 16
CFG                 2.0
Start inpainting    enabled
Condition caching   enabled
```

### Measurements

Report:

1. Native uncached forward B = 32.
2. Conditioning cache construction.
3. Cached conditional forward B = 16.
4. Cached null forward B = 16.
5. Full cached 16-NFE sampler.
6. Production sampler.
7. Selection and rendering.
8. Total P1 wall time including refinement.

Use at least:

- Ten representative target densities.
- Ten warm-up plans.
- Thirty timed repetitions per target where practical.
- Synchronized wall-clock timing.
- Median, p90 and p95.
- Interleaved model order to minimize thermal and clock drift.

Include cache construction in complete-plan latency.

Compare the architectures with the same branch scheduling and eager execution first. A CUDA Graph, `torch.compile`, fused CFG or alternative attention backend can form a separate systems optimization experiment.

### Latency acceptance

I would use three levels:

| Result | Interpretation |
|---|---|
| ≤ 230 ms and ≤ 80% of matched DiT latency | Strong success |
| Faster than DiT, above 230 ms | Meets minimum objective |
| Equal to or slower than DiT | Requires profiling or redesign |

The relative threshold is more reliable than an absolute value when machine conditions vary.

## 6.5 Quality protocol

Reuse `evaluation_full_matrix/stageA_model_probes/run_stageA_probes.py`.

The relevant implementation is at lines 153–163 and 201–251.

The common experimental setup is:

- Fixed start per target.
- Fixed particle cloud per target.
- Identical \(16\times25\times2\) Gaussian source noise across architectures.
- 16 Euler steps.
- CFG = 2.
- Spline degree 5.
- 128 evaluation points.
- \(K=10\) evaluation spectral basis.

### Primary deployment metric

**P1 — select one raw trajectory, then refine it.**

For each target:

1. Generate 16 candidates.
2. Compute \(E_{\mathrm{param}}\) against the known target.
3. Select the candidate with the smallest \(E_{\mathrm{param}}\).
4. Refine this candidate using the existing Adam solver, \(\beta=100\), arc-length weighting, 200 iterations.
5. Report \(E_{\mathrm{arclen}}\) of the deployed trajectory and total wall time.

Preserve the existing selection criterion for comparability.

### Additional metrics

| Metric | Purpose |
|---|---|
| `raw_e_arc_sel` | Quality of the candidate entering P1 |
| `raw_e_arc_mean` | Typical generated quality |
| `raw_e_arc_best` | Oracle candidate potential |
| `raw_e_par_mean` | Consistency with previous measures |
| `p1_e_arc_it20` | Early warm-start advantage |
| `p1_e_arc_it50` | Intermediate solver advantage |
| `p1_e_arc_it200` | Final deployed quality |
| `raw_hel_sel` | Spatial density agreement |
| `raw_len_mean` | Detect trajectory-length changes |
| `diversity` | Detect candidate collapse |
| `start_err_max` | Hard start correctness |
| `sample_ms` | Generator latency |
| `p1_total_ms` | End-to-end latency |
| Parameter count | Architecture efficiency |

The intermediate 20- and 50-iteration measurements deserve particular attention. Stage A suggests that 200 solver iterations erase many differences among initializations.

A superior learned warm start may be most valuable in a shorter refinement regime.

### Development and confirmation sets

There is a discrepancy between the synthesis and the actual Stage A loader.

- The development set contains the familiar 25 holdout densities.
- `run_stageA_probes.py:87–97` uses `val_flat` for the confirmation set.
- The LM `val_flat` split contains **24 distinct densities** across 72 trajectory rows.
- The separate LM `val` split contains **48 distinct densities**.

I recommend retaining the 25 development cases, pre-registering a disjoint confirmation set using the LM `val` densities, and reporting `val_flat` separately as a distribution-specific robustness check.

First check overlap against the development set, including base-shape identities and related unknown-region variants.

### Statistics

The independent observation is the target density.

For a new model \(U\) and reference \(D\), report paired log ratios:

\[
r_i=
\log\frac{E_{\mathrm{arclen},U,i}+\epsilon}
{E_{\mathrm{arclen},D,i}+\epsilon}.
\]

Report the median ratio and a paired 95% bootstrap confidence interval.

For several training seeds, retain the pairing across seeds and densities. Use a hierarchical bootstrap or show per-seed effects alongside the aggregate. Avoid treating the 16 candidates, solver iterations or training checkpoints as independent target observations.

### Defining equal or better quality

I propose preregistering the following practical margins for peer review.

| Metric | Proposed maximum degradation relative to DiT |
|---|---:|
| P1 \(E_{\mathrm{arclen}}\), 200 iterations | 5% |
| Selected raw \(E_{\mathrm{arclen}}\) | 5% |
| P1 \(E_{\mathrm{arclen}}\), 50 iterations | 5% |
| Candidate diversity | Investigate material collapse |
| Start error | Zero |

A formal non-inferiority claim requires the upper confidence limit to fall below the corresponding margin.

A nonsignificant difference is insufficient evidence of equivalence.

The 5% value is a proposed engineering tolerance. It needs agreement before confirmation results are inspected.

---

# 7. Risks and open questions for Claude Code / Antigravity

## 7.1 Main risks

| Risk | Likelihood | Consequence | Mitigation |
|---|---|---|---|
| Three bottleneck transformer blocks underfit | Medium | Worse raw density coverage | Test depth 4 |
| Stride-two compression discards fine trajectory structure | Medium | Missed narrow peaks or sharp turns | Conditioned full-resolution skip and decoder |
| Temporal CNN operations remain slow on Turing | Medium–high | Latency target missed | Profile kernel times and layout conversions |
| Zero initialization delays optimization | Medium | Weak early pilot quality | Staged gradient tests and longer learning curves |
| Small-data overfitting despite reduced capacity | Medium | Poor validation generalization | Multiple seeds and density-disjoint validation |
| Legacy low-frequency RFF limits all architectures | Medium–high | Architecture improvements saturate | Separate multi-scale RFF experiment |
| Time embedding creates high temporal variation | Uncertain | Poor low-NFE integration | Velocity-field diagnostics and time-scale ablation |
| Batch-dependent Sinkhorn schedule changes the pilot | Medium | Loss comparison becomes confounded | Matched microbatch and gradient checks |
| Cached paths silently mishandle different clouds | Medium | Incorrect candidate generation | Explicit cache batch tests |
| 200-step refinement conceals generator differences | High | Weak final architecture contrast | Report raw, 20-, 50- and 200-step results |

## 7.2 Questions for Claude Code

### A. Is the primary scientific objective efficiency or a parameter-matched architecture comparison?

My recommendation is to evaluate Candidate B directly against DiT as the primary efficiency comparison.

If budget allows, add B4 or a larger `unet2` as a secondary control. The former isolates coarse bottleneck oversizing more directly.

### B. What should count as practically equal warm-start quality?

I proposed a 5% non-inferiority margin on deployed and raw metrics.

The existing cross-shape variation and solver sensitivity should inform whether that threshold is meaningful and statistically achievable with the available validation densities.

### C. Can the local pilot retain the full effective batch?

The answer depends on the actual RTX 2070 SUPER throughput and precision support.

I would prioritize matched optimizer updates and comparable physical microbatches in the local pilot, then require a strict full-budget comparison on larger hardware.

### D. Which confirmation split should be primary?

The actual Stage A confirmation loader selects `val_flat`. The synthesis mentions 48 LM validation densities.

I would resolve this before launching the architecture comparison and freeze the target identifiers.

### E. How much capacity does the current DiT really require?

A particularly informative secondary baseline would be a six-block DiT at width 384.

It should have approximately half the existing DiT's parameter count and would distinguish gains from the hybrid hierarchy from gains obtainable simply by reducing transformer depth.

I would add this comparison before pursuing several optional `unet2` conditioning flags if compute permits.

## 7.3 Questions for Antigravity

### A. Is there stronger direct evidence for hierarchical action transformers at very short horizons?

The image-generation precedent is well established. The most useful additional evidence would concern trajectories or action chunks of approximately 16–32 tokens, with explicit comparisons between one-level temporal downsampling and full-resolution attention.

### B. How important is repeated particle cross-attention?

Candidate B uses five cross-attention layers versus DiT's twelve.

I would welcome evidence on whether distributed spatial conditioning benefits from injection at every transformer layer, particularly when a compact point-cloud tokenizer is frozen in design.

### C. Does the literature support low-bandwidth flow-time embeddings for short-horizon CFM?

The distinction matters because Stage A indicates unusually consequential temporal variation. The central question is whether high-frequency time features improve endpoint modeling enough to offset numerical integration difficulty at 16 evaluations.

### D. Is there evidence for replacing global moments with spectral context?

A global summary of low-frequency Fourier coefficients could be more expressive than centroid and covariance while remaining inexpensive.

This would also connect directly to the spectral downstream solver. I would keep it outside the primary architecture until the benefit of additional global context is established.

---

## Final design decision

I would implement **Candidate B, `unet2`, at 20.08 M parameters** first.

The design makes three specific bets:

1. **One reduction from 25 to 13 tokens is sufficient.** It provides a meaningful hierarchy while retaining enough resolution for global trajectory planning.
2. **Three bidirectional transformer blocks can coordinate coverage globally.** Temporal convolutions at full resolution preserve the local structure of the spline control points.
3. **Early, intermediate and late particle cross-attention are sufficient to condition the velocity field.** The density remains available as individual weighted tokens, and its projections are reusable throughout sampling.

The strongest quantitative argument is the reduction from **21.31 G to 8.02 G cached MACs per CFG evaluation**, together with approximately half the DiT's parameter storage and fewer sequential attention blocks.

The strongest scientific argument is that this architecture allocates different operations to two distinct properties of the task: local trajectory geometry and global density coverage.

Whether that produces a better warm start remains the central experiment.

**Review status:** CPU design checks completed. Claude Code and Antigravity architecture review remain pending under the requested read-only Track E workflow. No formal repository peer-review invocation, implementation, GPU benchmark or training run was performed.