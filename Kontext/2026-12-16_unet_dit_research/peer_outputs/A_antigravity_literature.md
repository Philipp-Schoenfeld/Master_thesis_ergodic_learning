### Executive Recommendation (Peer Summary for Claude Code)

- **Recommendation:** Standardize on the **DiT-S backbone (`ParticleDiTFlowNetwork`)** as the primary generative model, ship a **zero-retraining inference upgrade** immediately (fix the `start_inpaint` overwrite bug, move obstacle guidance to $\hat{x}_1$, add particle KV-caching, and switch from 16–100-step Euler + full CFG to **8–12-step Heun/Midpoint + Interval CFG**), and reserve **at most one retraining budget** for fixing the **objective and data-representation mismatches** (arc-length-weighted Sinkhorn/ergodic loss, EMA, logit-normal $t$, QK-Norm, and density-aware particle encoding/sampling)—*not* for chasing 2025–2026 image-generation complexity (MeanFlow, Reflow, MoE denoisers, or full Riemannian $\mathrm{SO}(3)$ rewrites).
- **Framing critique:** The question implicitly treats this system as a *standalone generative trajectory benchmark*, where SOTA literature prioritizes single-sample fidelity, 1-NFE generation, and scaling to millions of demonstrations. In reality, your system is an **amortized multi-start warm-starter** for a fast local optimizer (`Adam`/`TSVEC`/`Sun`) operating on **50-DoF B-spline control points** (`nxi=25`, 2D) trained on **~775 base densities**. That reframing flips the priority order of the literature: **metric alignment (`E_arclen` vs. `E_param`), multi-modal basin coverage, start-point feasibility, and wall-clock time-to-target** dominate; marginal gains in raw flow-matching MSE or 1-step distillation are secondary once the solver runs 40–100 iterations.
- **Core reasoning:** (1) In the 2023–2026 robotics literature, adaLN-Zero DiTs with cross-attention consistently win on stability, inference speed, and few-step behavior once time scaling and zero-init are right—which directly explains why your 40M DiT beats the 87.5M U-Net on few-step ODE and active-sensing OOD drift (compounded by the U-Net's unscaled $t \in [0,1]$ bug). (2) Your largest measured failure modes are **not** backbone limitations: they are the uniform-parameter vs. arc-length metric mismatch (Spearman $\rho \approx 0.16\text{–}0.33$, 3.40× inflation in `selfsup`), the uninformative `1/193`-channel raw $\mu$ injection on uniform particles, and obstacle blindness in concave traps (`u_trap`).
- **Main risk:** Over-investing in a fresh retraining cycle before freezing the thesis could trigger scope creep with modest downstream gains after `Adam`/`TSVEC` refinement; conversely, leaving the U-Net's unscaled-$t$ bug and missing EMA unaddressed leaves an obvious fairness critique open for a 2026 thesis examiner comparing U-Net vs. DiT.

---

# State-of-the-Art Literature Survey for Ergodic B-Spline Flow-Matching Models (2023–2026)

*Notation throughout: each section separates **(a) Reported in literature** (strictly backed by verifiable primary sources) from **(b) Extrapolation to this project**.*

---

## 1. Backbones for Trajectory and Action Generation (2023–2026)

### 1.1 Evolution from 1D U-Nets to Diffusion/Flow Transformers

**(a) Reported in literature.**
Trajectory-level generative modeling in robotics began with temporal 1D U-Nets:
- **Diffuser** (*Planning with Diffusion for Flexible Behavior Synthesis*, Janner et al., ICML 2022, `arXiv:2205.09991`) introduced a temporal 1D U-Net over joint state-action sequences with repeated convolutions and skip connections, enabling horizon-level planning and test-time cost guidance.
- **Diffusion Policy** (*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, Chi et al., RSS 2023, `arXiv:2303.04137`) explicitly benchmarked a **1D CNN U-Net (`DP-C`)** with FiLM observation conditioning against a **Transformer decoder (`DP-T`)** with time tokens and cross-attention. On most single-task visuomotor benchmarks, `DP-C` converged more reliably and required less hyperparameter tuning due to its local temporal smoothness bias, whereas `DP-T` was more sensitive to optimization and weight decay, though better at capturing rapid, high-frequency action changes.
- **Motion Planning Diffusion (MPD)** (*Motion Planning Diffusion: Learning and Planning of Robot Motions with Diffusion Models*, Carvalho et al., IROS 2023, `arXiv:2308.01557`) used a 1D temporal U-Net (`kernel_size=3` convolutions approximating finite-difference kinematics) over B-spline/trajectory parameterizations as a generative prior for cost-guided motion planning.

Between late 2023 and 2026, Transformers overtook U-Nets as the default trajectory/action backbone—*only after* the community imported the **DiT** (*Scalable Diffusion Models with Transformers*, Peebles & Xie, ICCV 2023, `arXiv:2212.09748`) and **PixArt-$\alpha$** (*PixArt-$\alpha$: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis*, Chen et al., ICLR 2024, `arXiv:2310.00426`) stabilization recipes:
- **DiT-Policy** (*The Ingredients for Robotic Diffusion Transformers*, Dasari et al., 2024, `arXiv:2410.10088`) showed why `DP-T` struggled: naive cross-attention or in-context conditioning on noisy action tokens is brittle and often collapses unless paired with large DDIM step counts. Switching to **DiT blocks with adaLN-Zero** made Transformer policies train stably across long-horizon bimanual ALOHA tasks and remain accurate at low DDIM step counts. Ablating zero-initialization alone dropped task performance by ~16% and broke tuning robustness.
- **ScaleDP** (*Scaling Diffusion Policy in Transformer to 1 Billion Parameters for Robotic Manipulation*, 2024, `arXiv:2409.14411`) confirmed that vanilla `DP-T` degrades when scaled deeper due to gradient instability. Introducing factorized **AdaLN** observation modulation and **non-causal (bidirectional) action attention** across the entire action chunk enabled monotonic scaling from 10M to 1B parameters on MetaWorld and bimanual tasks.
- **RDT-1B** (*RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation*, Liu et al., ICLR 2025, `arXiv:2410.07864`) used a 1.2B DiT with self-attention $\to$ pre-norm cross-attention $\to$ FFN blocks. Their ablations showed that omitting **QK-Norm** and **RMSNorm** caused loss spikes, numerical overflows, and outright divergence on heterogeneous multi-robot trajectories.
- **$\pi_0$ and $\pi_{0.5}$** (*$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control*, Physical Intelligence, 2024, `arXiv:2410.24164`; *$\pi_{0.5}$*, 2025, `arXiv:2504.16054`) decoupled semantic perception (frozen/pretrained VLM) from a **flow-matching Transformer action expert** predicting 50-step continuous action chunks via Euler integration, using **cross-attention** (to VLM KV tensors) and, in $\pi_{0.5}$/`openpi`, **adaRMS** (Adaptive RMSNorm) for flow-time modulation.
- **Octo** (*Octo: An Open-Source Generalist Robot Policy*, 2024, `arXiv:2405.12213`) took a lighter route: a Transformer trunk produces readout tokens once, and a **3-layer MLP diffusion head** denoises short action chunks—fast, but limited for long-horizon internal temporal structure.
- **MDT** (*Multimodal Diffusion Transformer*, Reuss et al., RSS 2024, `arXiv:2407.05996`) and **MoDE** (*Efficient Diffusion Transformer Policies with Mixture of Expert Denoisers for Multitask Learning*, Reuss et al., ICLR 2025, `arXiv:2412.12953`) demonstrated Transformer advantages in multi-goal/multi-task settings; MoDE routed tokens across sparse experts conditioned on noise level, cutting inference FLOPs by ~90% at large scale.
- **Dita** (*Dita: Scaling Diffusion Transformer for Generalist Vision-Language-Action Policy*, 2025, `arXiv:2503.19757`) argued for **in-context conditioning** (concatenating visual history tokens and noisy action tokens into unified self-attention) to capture fine cross-frame action deltas when scaling VLA models.
- **Flow-matching & B-spline trajectory policies (2024–2026):**
  - **FlowPolicy** (*FlowPolicy: Enabling Fast and Robust 3D Flow-based Policy via Consistency Flow Matching for Robot Manipulation*, 2024, `arXiv:2412.04987`) combined a 3D point-cloud encoder with Consistency Flow Matching for 1-step inference.
  - **Streaming Flow Policy** (*Streaming Flow Policy: Simplifying diffusion/flow-matching policies by treating action trajectories as flow trajectories*, Jiang et al., 2025, `arXiv:2505.21851`) reinterpreted the ODE flow time directly as physical execution time for low-latency reactive streaming.
  - **ABPolicy** (*ABPolicy: Asynchronous B-Spline Flow Policy for Real-Time and Smooth Robotic Manipulation*, Yang et al., Feb 2026, `arXiv:2602.23901`) performed conditional flow matching directly in **B-spline control-point space** with bidirectional prediction and continuity refitting, eliminating intra-chunk jitter and inter-chunk discontinuities.

### 1.2 Head-to-Head Findings & Architectural Ablations

| Architectural Dimension | What Literature Ablations Report | Relevance to Your 25-Token B-Spline Setting |
|---|---|---|
| **U-Net vs. DiT (data size & stability)** | U-Nets (`DP-C`, `MPD`) have stronger local inductive bias and win easily on small, single-task datasets *unless* DiT uses adaLN-Zero (`Dasari et al., 2024`; `ScaleDP, 2024`). Once stabilized, DiTs scale better, run faster per parameter (no wide downsampled bottleneck), and degrade less under few-step sampling. | Your empirical split matches literature: U-Net edges out DiT slightly on static known-target benchmarks (strong local smoothing), while DiT (40M vs. 87.5M, 2.1× faster) wins on few-step ODE and active-sensing OOD drift. |
| **adaLN-Zero vs. Cross-Attn vs. In-Context** | `Peebles & Xie (2023)` and `Dasari et al. (2024)` prove **adaLN-Zero** is essential for global conditioning (`t`, goal/start); removing zero-init costs ~16% in DiT-Policy. For variable-size spatial/token conditioning, **PixArt-$\alpha$ (`Chen et al., 2024`)** and **RDT-1B (`Liu et al., 2025`)** pair adaLN-Zero with **zero-initialized pre-norm Cross-Attention**. Pure in-context (`Dita, 2025`) works best when visual and action tokens share a pretrained VLM trunk, not for tiny scratch-trained sets. | Your `ParticleDiTFlowNetwork` (`adaLN-Zero` for `t + start` + PixArt zero-init `CrossAttention` for 256 particles) is **literally the canonical 2024–2025 robotics DiT recipe**. Do *not* replace cross-attention with in-context concatenation of 256+25=281 tokens: quadratic self-attention over 256 particles at every layer would explode compute (~10× attention FLOPs) for zero benefit. |
| **QK-Norm & RMSNorm** | `Esser et al. (ICML 2024, arXiv:2403.03206)` and `Liu et al. (ICLR 2025, arXiv:2410.07864)` show QK-Norm stops attention-logit growth and loss spikes in mixed precision; $\pi_{0.5}$ uses adaRMS. | Low-cost defensive win (~4 LOC in `Attention` and `CrossAttention`). At 40M params in FP32/BF16 it is less life-or-death than at 1B+, *except* when combined with a large auxiliary loss (`w=630`) that can spike gradients. |
| **Positional Embeddings (RoPE vs. Sin-Cos vs. Learned)** | `FiT` (*Flexible Vision Transformer for Diffusion*, `arXiv:2402.12376` — *note: exact arXiv ID unverified in search output; confirmed FiT uses 2D RoPE*) and trajectory models (e.g., DRoPE) show RoPE wins primarily for **variable sequence length / horizon extrapolation** and relative-offset generalization. | For **fixed `nxi=25`** B-spline control points (where index `0` is pinned to `start` and index `24` is the end of a fixed knot vector), fixed 1D sin-cos (`get_1d_sincos_pos_embed`) is completely adequate; RoPE only matters if you later want variable-length splines (`nxi` changing at test time). |
| **Causal vs. Bidirectional Attention** | `ScaleDP (2024)` and `ABPolicy (2026)` explicitly report **non-causal (bidirectional)** attention outperforms causal masking for action/spline chunks because early control points must coordinate with global future coverage. | Your bidirectional attention is strictly right—ergodic coverage is a global boundary-value / full-horizon allocation problem, not a causal autoregressive rollout. |
| **Depth / Width & Short Sequence (`L=25`)** | Standard DiT-S (`depth=12, D=384, heads=6`, ~40M) is designed for 256–1024 image patches. On `L=25` tokens, self-attention (`25×25`) is virtually free; >85% of FLOPs and parameters sit in the **FFNs** and **25×256 cross-attention**. | **Extrapolation:** Your 40M DiT-S and 87.5M U-Net are both heavily over-parameterized relative to ~775 unique base densities (even with geometric augmentation). A shallower/narrower DiT (`depth=6–8, D=256–384`, ~12–25M) likely matches or beats 40M on generalization while running ~2× faster—worth testing *only* if retraining. |

**(b) Code-level diagnosis of your current U-Net vs. DiT comparison.**
Your attached `flow_matching_cond_particles_start.py` reveals **three implementation asymmetries** that currently handicap the U-Net relative to the DiT:
1. **Unscaled flow time in U-Net:** `SinusoidalTimeEmbedding` feeds raw $t \in [0, 1]$ into `freqs` spanning $[10^{-4}, 1.0]$ (so half the channels sit in $\text{args} < 10^{-2}$), whereas `ParticleDiTFlowNetwork` multiplies `1000.0 * t` following SD3 (`Esser et al., 2024`).
2. **Missing zero-init on U-Net cross-attention:** `CrossAttentionBlock` does not zero-initialize `cross_attn.out_proj`, violating the adaLN-Zero / PixArt-$\alpha$ rule that your own `AGENTS.md` documents.
3. **Bottleneck bloat + boundary blurring:** Downsampling `25 -> 13 -> 7` with `stride=2` and widening to `D4 = 1536` burns ~65M of the U-Net's 87.5M parameters on 7 tokens and blurs the exact index-`0` `start_inpaint` anchor through `F.interpolate(..., mode='linear')`.

**Implication for the thesis:** If you report a head-to-head U-Net vs. DiT comparison, you *must* either fix the `1000 * t` scaling bug in the U-Net or explicitly disclose it as a confounding factor; otherwise a sharp examiner will immediately spot that the U-Net was time-embedding-starved.

---

## 2. Conditioning on Sets, Point Clouds, and Target Densities

### 2.1 Point-Cloud & Set Encoders in Generative Robotics

**(a) Reported in literature.**
- **DP3** (*3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations*, Ze et al., RSS 2024, `arXiv:2403.03954`) conducted one of the most cited encoder ablations in robotics: comparing a minimalist MLP + max-pooling encoder against PointNet, PointNet++, PointNeXt, and Point Transformer. **Complex hierarchical and self-attention point encoders underperformed the lightweight MLP encoder** on sample efficiency, generalization, and inference speed. Crucially, Ze et al. isolated *why* standard PointNet failed: **T-Net** (distorts metric spatial coordinates) and **BatchNorm** (destabilizes across shifting visual/spatial distributions). Removing both restored PointNet to top performance.
- **Set Transformer** (*Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks*, Lee et al., ICML 2019, `arXiv:1810.00825`) introduced **ISAB (Induced Set Attention Blocks)**: $M \ll N$ learnable inducing points cross-attend to $N$ set elements and back, capturing higher-order pairwise/global set interactions (like mode counting or cluster separation) in $\mathcal{O}(NM)$ instead of $\mathcal{O}(N^2)$.
- **Perceiver / Perceiver IO** (*Perceiver IO: A General Architecture for Structured Inputs & Outputs*, Jaegle et al., ICLR 2022, `arXiv:2107.14795`) generalizes ISAB into an asymmetric latent bottleneck: $M$ latent tokens cross-attend to raw point/pixel sets once (or twice), followed by self-attention strictly among the $M$ latents.
- **Slot Attention** (*Object-Centric Learning with Slot Attention*, Locatello et al., NeurIPS 2020, `arXiv:2006.15055`) uses iterative competitive softmax attention *over queries* (slots) to partition a spatial field into discrete object/mode slots.

**(b) Extrapolation to this project.**
Your `ParticleTokenizer` is a purely pointwise MLP: each of the 256 particles `(x, y, mu)` is embedded in complete isolation, so no particle token knows whether its $\mu$ is a global maximum, part of a narrow isolated peak, or uniform background until the DiT's cross-attention aggregates them.
- **Why DP3's max-pooling alone is NOT enough here:** DP3 compresses a manipulation scene into *one* global vector via max-pooling. In ergodic coverage, global pooling destroys multi-modal spatial topology (your `AGENTS.md` already warns against GAP). You *need* spatial tokens for cross-attention.
- **Where Set Transformer (ISAB) / Perceiver Resampler shines:** Adding a lightweight **1–2-layer ISAB or Perceiver Resampler** (compressing `N=256` particles into `M=32–64` contextualized tokens) solves two problems at once: (i) particles exchange global normalization/mode-count context before DiT cross-attention, and (ii) DiT cross-attention cost across all 12 layers drops by **4–8×**. However, **DP3's caution applies strongly to your 775-shape dataset**: keep any set encoder shallow (1–2 layers, LayerNorm/RMSNorm only, zero BatchNorm, no T-Net) so it does not overfit the 775 base shapes.

### 2.2 Fourier-Feature Scale Choice ($\sigma$)

**(a) Reported in literature.**
- **Tancik et al.** (*Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*, NeurIPS 2020, `arXiv:2006.10739`) proved via Neural Tangent Kernel (NTK) theory that random Gaussian features $\gamma(\mathbf{x}) = [\sin(2\pi \mathbf{B}\mathbf{x}), \cos(2\pi \mathbf{B}\mathbf{x})]$ with $B_{ij} \sim \mathcal{N}(0, \sigma^2)$ tune the NTK spatial bandwidth directly through $\sigma$. Too small $\sigma$ leaves spectral bias intact (blurring sharp modes); too large $\sigma$ induces high-frequency ringing and poor interpolation/generalization. Optimal $\sigma$ scales inversely with the smallest spatial feature width relative to the coordinate domain (typically tuned per domain; e.g. $\sigma \in [1, 10]$ on $[0,1]^2$).

**(b) Extrapolation to this project.**
Inspecting your code reveals an interesting mismatch:
- `ParticleTokenizer` uses `GaussianFourierProjection2D(embed_dim=D//2, scale=1.0)` on $[0,1]^2$. Because $95\%$ of Gaussian frequencies have $|\mathbf{b}| \lesssim 2$, a single scale $\sigma=1.0$ resolves wavelengths $\sim 0.5\text{–}1.0$ well, but has weak resolution for narrow letter strokes or localized active-sensing peaks of width $0.05\text{–}0.10$ (which need frequencies up to $5\text{–}10$).
- Meanwhile, `StartEmbedding` uses deterministic **multi-scale dyadic** frequencies $2^0\pi, 2^1\pi, \dots, 2^7\pi$ (up to $128\pi$, i.e., wavelength $\approx 0.015$).
- **Actionable takeaway:** Multi-scale Fourier features (concatenating log-spaced bands or two Gaussian scales, e.g., $\sigma \in \{1.0, 4.0\}$, plus raw `(x, y)`) give both smooth global geometry and sharp local peak resolution without risking the aliasing of a single high $\sigma$.

### 2.3 Injecting Density Values ($\mu$) into Attention

**(a) Reported in literature.**
In attention over probability measures and weighted point clouds, three mechanisms appear in the literature:
1. **Feature concatenation** (`[pos_enc(x), mu]`): simplest, but standard softmax attention weights keys solely by learned query-key dot products; if $\mu$ is 1 raw scalar next to 192 spatial channels, the MLP must learn to amplify it strongly.
2. **Measure-weighted attention / additive log-weight logit bias:** Recent continuous/measure-theoretic transformer formulations (e.g., *ISLA: A Coordinate-Free, Measure-Weighted Transformer for Boundary-Driven PDEs*, Nov 2026 [arXiv ID unverified in summary]; kernel/measure views of attention such as *From Kernels to Attention*, Nov 2025) replace the uniform empirical average $\frac{1}{N}\sum_j \text{softmax}(q^\top k_j) v_j$ with a measure-weighted integral by adding $\log(\mu_j + \epsilon)$ to the attention logits:
   $$\alpha_{ij} = \frac{\mu_j \exp(q_i^\top k_j / \sqrt{d})}{\sum_\ell \mu_\ell \exp(q_i^\top k_\ell / \sqrt{d})} = \text{softmax}_j\!\left(\frac{q_i^\top k_j}{\sqrt{d}} + \log(\mu_j + \epsilon)\right).$$
   Mathematically, this makes cross-attention **exact discrete integration against the target probability measure $\mu$**, invariant to zero-density padding particles!
3. **Importance sampling proportional to $\mu$** ($x_j \sim \mu$): turns the empirical distribution $\frac{1}{N}\sum_j \delta_{x_j}$ directly into an unweighted approximation of $\mu$, concentrating resolution where density is high. Its drawback is losing explicit negative/zero-density boundary information when $\mu$ has sharp support or during active-sensing exploration when flat background still carries UCB mass.

**(b) Extrapolation to this project.**
Your current codebase uses uniform particles over support + 1 raw scalar $\mu$ concatenated to 192 Fourier features (`1/193` channels). That directly explains your active-sensing round-4 OOD drift: on full-square `[0,1]^2` belief maps, 256 uniform particles form a coarse $16 \times 16$ grid where narrow discovered peaks get 1–2 particles whose raw $\mu$ signal is diluted 1:192.
- **Best combination for your setting:** (i) **Stratified 50/50 particle sampling** (128 uniform/quasi-random + 128 importance-sampled from $\mu$) so peaks are always well-resolved even on full-square belief maps; (ii) **rich density features** (`[mu / max(mu), log(mu + eps), rank/CDF(mu)]` projected via a dedicated MLP and fused via FiLM or balanced concat with position embeddings); and (iii) optionally an **additive $\beta \log(\mu_j + \epsilon)$ attention bias** (with learnable scalar $\beta$ per head, initialized at $0$ or $1$) in cross-attention. Adding a learnable $\beta \log(\mu_j + \epsilon)$ bias costs literally 2 lines of code and gives the cross-attention exact measure-theoretic inductive bias.

### 2.4 Global Conditioning (adaLN) vs. Token Cross-Attention vs. Both

**(a) Reported in literature & (b) Extrapolation.**
`Peebles & Xie (2023)`, `Chen et al. (2024)`, and `Dasari et al. (2024)` converge on a clear division of labor: **adaLN-Zero** excels at global low-dimensional context (`t`, start pose $p_0$, global path-length budget $L_{\text{target}}$), while **cross-attention** preserves spatially localized multi-modal sets.
- **Hybrid global + token conditioning:** Injecting a compact global summary of the density—specifically its low-order Fourier/spectral coefficients $\phi_k$ ($K=4\text{–}6$, already computed in your repo!) or first/second spatial moments (mean, covariance, entropy)—into the **adaLN vector `c`** alongside particle **cross-attention** gives the model instant global scale/orientation/spread awareness (fixing OOD belief shifts) without reintroducing GAP collapse.

### 2.5 Generative Models Conditioned on Target Distributions / Coverage Maps

**(a) Reported in literature.**
True conditional generative planners for ergodic coverage are surprisingly sparse—most 2024–2026 ergodic papers still perform *test-time optimization*:
- **Stein Variational Ergodic Search (SVES)** (Lee et al., RSS 2024, `arXiv:2406.11767`) uses SVGD to optimize a *distribution* of diverse ergodic trajectories at test time rather than learning a conditional neural generator.
- **Flow Matching Ergodic Coverage** (Sun et al., RSS 2025, `arXiv:2504.17872`) formulates the *trajectory itself* as a flow matching the target distribution (deriving equivalence to LQR and supporting Stein Variational and Sinkhorn Divergence flows over non-smooth maps like Mars water resources)—again, this is an online trajectory-optimization method (the very `sun` backend in your repo!), *not* a learned amortized flow over control points conditioned on new densities.
- **Stein Variational Ergodic Surface Coverage with SE(3) Constraints (TSVEC)** (Li et al., Mar 2026, `arXiv:2603.09458`) performs preconditioned $\mathrm{SE}(3)$ SVGD over 3D point-cloud surface targets.
- **Trajectory-Optimized Density Control with Flow Matching** (`arXiv:2510.06666`, Oct 2025) bridges optimal transport and mean-field control using flow matching for trajectory-dependent costs.
- **DIFF-IPPO** (*Diffusion-Based Informative Path Planning with Open-Vocabulary Belief Maps*, Karaf et al., 2026, `arXiv:2606.16780`) is one of the closest neighbors to your active-sensing loop: it conditions a diffusion trajectory planner on non-Gaussian open-vocabulary belief maps for exploratory drone search.

**(b) Extrapolation to this project.**
Because almost all prior ergodic coverage papers (SVES, Sun's FM-Ergodic, TSVEC) are *test-time solvers* rather than *amortized conditional generative priors*, **your thesis occupies a clean, well-differentiated research gap**: amortizing multi-modal ergodic B-spline warm starts conditioned on arbitrary particle densities for both static and closed-loop active-sensing belief maps.

---

## 3. Training Recipe for Flow Matching in Low-Dimensional, Small-Data Regimes

### 3.1 Time Sampling, Loss Weighting, and EMA

**(a) Reported in literature.**
- **Flow Matching foundations:** Lipman et al. (*Flow Matching for Generative Modeling*, ICLR 2023, `arXiv:2210.02747`) and the comprehensive Meta guide (*Flow Matching Guide and Code*, Lipman et al., Dec 2024, `arXiv:2412.06264`) establish the linear conditional path $x_t = (1-t)x_0 + t x_1$ with velocity target $u_t = x_1 - x_0$.
- **Logit-Normal time sampling:** Esser et al. (*Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* / SD3, ICML 2024, `arXiv:2403.03206`) systematically ablated uniform $t \sim \mathcal{U}[0,1]$ against **logit-normal** $t = \sigma(u), u \sim \mathcal{N}(m, s^2)$ (typically $m=0, s=1$) and mode-sampling. Focusing gradient budget on intermediate $t \approx 0.5$—where global mode selection occurs—consistently accelerated convergence and improved sample quality across scales. (Shifted schedules $t' = \frac{\alpha t}{1 + (\alpha-1)t}$ are specifically motivated by high-dimensional pixel redundancy where SNR changes with resolution.)
- **EMA & Post-Hoc EMA:** Karras et al. (*EDM*, NeurIPS 2022, `arXiv:2206.00364`; *EDM2*, CVPR 2024, `arXiv:2312.02696`) demonstrated that **EMA weights** are not an optional polish in generative velocity/score networks: without EMA, per-step SGD noise perturbs the learned vector field, creating choppy ODE trajectories and hurting few-step integration. EDM2 further introduced power-function **post-hoc EMA** (saving a few checkpoints with different decay profiles to synthesize optimal EMA decay after training without re-running).

**(b) Extrapolation to this project.**
- **EMA is your highest-value missing training primitive.** Your runner currently trains for 180 epochs with **zero EMA**. On 775 shapes with a heavy `w=630` Sinkhorn gradient, last-epoch weights carry substantial variance. Adding EMA (`decay=0.999` or `0.9995`, tuned for your total gradient-step count—note: `0.9999` is *too slow* if total training steps $< 30\text{k}$! Rule of thumb: half-life $\approx 5\text{–}10\%$ of total optimizer steps) is ~10 LOC and virtually risk-free.
- **Logit-Normal $t$ ($m=0, s=1$)** is a solid upgrade over $\mathcal{U}[0,1]$, *with one crucial interaction*: your auxiliary ergodic loss is already ramped by $t^2$, which suppresses small $t$ and emphasizes $t \to 1$. Under logit-normal $t \sim \text{LogitNormal}(0, 1)$, mass shifts away from both $t \approx 0$ and $t \approx 1$ toward $t \approx 0.5$—so you should verify the effective average weight of `ergodic.weight * t^2` (or shift $m \approx 0.2\text{–}0.5$ slightly if fine-endpoint polish matters). Do **not** use high-resolution SD3 shift $\alpha > 1$: your state dimension is only 50, not $1024^2$ pixels.

### 3.2 $x_1$- vs. $v$- vs. $\epsilon$-Prediction in Low Dimension

**(a) Reported in literature.**
- **JiT ("Back to Basics"):** Li & He (*Back to Basics: Let Denoising Generative Models Denoise*, Nov 2025, `arXiv:2511.13720`) argued that natural data lie on a low-dimensional manifold embedded in high-dimensional ambient space, whereas noise $\epsilon$ and velocity $v = x_1 - x_0$ fill the full ambient space. Consequently, predicting clean data ($x$-prediction) allows plain Transformers to model raw high-resolution pixels without VAEs, whereas $\epsilon$- and $v$-prediction suffer catastrophic capacity collapse when ambient dimension $\gg$ hidden dimension.

**(b) Extrapolation to this project.**
**Do not over-extrapolate JiT to 50D control points—but notice a hidden synergy!**
- Your ambient state dimension is only **$25 \times 2 = 50$** (or $25 \times 9 = 225$ in 3D), far *smaller* than your DiT width $D = 384$. Thus JiT's capacity bottleneck ("ambient dim $\gg$ network dim") does **not** hold here; standard $v$-prediction works cleanly in 50D.
- **However**, $x_1$-prediction (converting to velocity via $v_\theta = \frac{\hat{x}_1 - x_t}{1 - t}$ with a loss in $v$-space or clamped denominator $1-t \ge 0.05$, as in JiT) has a subtle practical benefit *specifically for your codebase*:
  1. Your auxiliary Sinkhorn loss already computes $\hat{x}_1 = x_t + (1 - t) v_\theta$. Under $v$-prediction, at $t \approx 0.99$, tiny errors in $v_\theta$ are shrunk by $(1-t) = 0.01$ in $\hat{x}_1$, whereas at $t \approx 0.1$, velocity errors are amplified $0.9\times$ in $\hat{x}_1$.
  2. Predicting $\hat{x}_1$ directly makes hard geometric constraints (e.g., bounding control points inside $[0,1]^2$ or clamping `start_inpaint` at index 0) completely natural on the output head.
- **Verdict:** $v$-prediction remains the safer, lower-variance default for ODE integration near $t \to 1$ (no division by $1-t$ singularity); $x_1$-prediction is an interesting ablation, not a must-have fix.

### 3.3 Minibatch Optimal Transport Coupling (OT-CFM)

**(a) Reported in literature.**
- **OT-CFM** (Tong et al., TMLR 2024, `arXiv:2302.00482`) and **Multisample Flow Matching** (Pooladian et al., ICML 2023, `arXiv:2304.14772`) replace independent coupling $(x_0, x_1) \sim \pi_0 \times \pi_1$ with a minibatch OT plan (Hungarian/Sinkhorn) pairing noise $x_0$ and data $x_1$ within each batch, reducing gradient variance and straightening ODE paths so fewer integration steps are needed.

**(b) Critical caveat & extrapolation to this project.**
**Naive minibatch OT is mathematically WRONG for conditional flow matching with heterogeneous conditions!**
- If a minibatch contains 64 trajectories from 64 *different* target densities $c_i$ and start points $p_{0,i}$, permuting $(x_{0,i}, x_{1,j})$ across different conditions violates the conditional marginal $p(x_1 \mid c_i)$ unless the OT cost matrix only pairs noise samples with trajectories sharing the **same** condition $c_i$ (or adds a huge condition-distance penalty, which reduces to independent coupling when every sample in the batch has a unique augmented density!).
- To actually benefit from conditional minibatch OT here, you must construct batches as $B_{\text{cond}}$ conditions $\times K$ ground-truth/noise samples per condition (only possible if you have multiple distinct GT trajectories per density+start, or by pairing $K$ noise draws against $K$ multi-modal GT trajectories of the same shape). Because your training DB has only a few trajectories per density+start and heavy random geometric augmentation makes every batch item unique, **standard minibatch OT will either be a no-op or actively corrupt conditioning**.

### 3.4 Fast 1–4 Step Generation (Reflow, Consistency FM, Shortcut Models, MeanFlow)

**(a) Reported in literature.**
- **Rectified Flow / 2-Reflow** (*Flow Straight and Fast*, Liu et al., ICLR 2023, `arXiv:2209.03003`): generates synthetic $(x_0, \text{ODE}(x_0))$ pairs from a trained 1-RF model and retrains a 2-RF model on those coupled pairs, straightening paths so 1–4 Euler steps match 50–100 steps.
- **Consistency Flow Matching** (Yang et al., 2024, `arXiv:2407.02398`): enforces self-consistency of velocity along the same trajectory without a separate reflow stage; adopted in robotics by **FlowPolicy** (`arXiv:2412.04987`) for 1-step 3D manipulation.
- **Shortcut Models** (*One Step Diffusion via Shortcut Models*, Frans et al., ICLR 2025 Oral, `arXiv:2410.12557`): conditions the network on both time $t$ and step size $d$, combining standard flow matching ($d=0$) with a self-consistency bootstrap $s(x_t, t, 2d) = \frac{1}{2} s(x_t, t, d) + \frac{1}{2} s(x_{t+d}, t+d, d)$ in a single training phase.
- **MeanFlow** (*Mean Flows for One-step Generative Modeling*, Geng et al., NeurIPS 2025 Oral, `arXiv:2505.13447`): replaces instantaneous velocity $v(x_t, t)$ with **average velocity** $u(x_t, r, t)$ governed by the exact Jacobian-vector product (JVP) identity $u = v - (t-r)\frac{d}{dt}u$, achieving strong 1-NFE generation from scratch without distillation.
- **Warm-Start Diffusion (WSD)** (*Warm Starts Accelerate Conditional Diffusion*, Scholz et al., 2025, `arXiv:2507.09212`): replaces $\mathcal{N}(0, I)$ with a context-conditioned Gaussian prior $(\mu_\phi(c), \Sigma_\phi(c))$ to shorten transport paths and cut NFEs.

**(b) Extrapolation to this project.**
First, **why `UNROLL-s8-w630` failed** in your experiments is clear in light of this literature: unrolling 8 Euler steps during training does *not* satisfy a continuous velocity-consistency identity (unlike Shortcut/MeanFlow), creates a train/test CFG mismatch (unrolled without CFG, sampled with `cfg=2.0`), and directly optimizes the misaligned `E_param` Fourier loss.
Second, **do you actually need 1-step CFM?** Look at your Phase 0 timings (`Kontext/2026-12-16_analyse_letzte_24h.md`):
- `dit630` at **16 Euler steps** for 16 candidates takes **338 ms** on an RTX 2070 SUPER—*without* KV-caching and *with* full CFG at all 16 steps.
- With **KV-caching + Interval CFG + 8-step Heun/Midpoint (RK2)** (`Karras et al., 2022`), 16 candidates will drop to **~120–180 ms** with **zero retraining**—already a tiny fraction of a 5-round active-sensing mission (where solver refinement takes seconds!).
- **Shortcut Models / MeanFlow / 2-Reflow** are therefore **over-engineered for your warm-start latency budget**, *except* if you want a clean follow-up paper or want to replace the failed `UNROLL-s8` ablation. Note also that MeanFlow requires `torch.func.jvp` through attention (incompatible with Flash/SDPA fused kernels without fallback, slowing training ~1.5–2×), and 2-Reflow can erode multi-modal diversity if synthetic reflow pairs are generated with strong CFG (`w=2.0`).

### 3.5 Classifier-Free Guidance (CFG) for Flow Matching

**(a) Reported in literature.**
- **Interval CFG** (*Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models*, Kynkäänniemi et al., NeurIPS 2024, `arXiv:2404.07724`): proves CFG is actively **harmful** at high noise (destroys diversity / pushes trajectories off-manifold) and **unnecessary** at low noise (already locked into a mode). Applying CFG only in a middle interval improves *both* fidelity and diversity while cutting guidance NFEs by 30–50%.
- **CFG-Zero\*** (*CFG-Zero\*: Improved Classifier-Free Guidance for Flow Matching Models*, Fan et al., 2025, `arXiv:2503.18886`): specifically analyzes flow matching (SD3, Flux) and finds early velocity estimates are noisy, causing standard CFG to overshoot. Proposes (i) **zero-init** (setting velocity/guidance to zero on the first step(s)) and (ii) **optimized projection scaling** $s_t^* = \frac{\langle v_{\text{cond}}, v_{\text{uncond}} \rangle}{\|v_{\text{uncond}}\|^2}$ in $v_{\text{cfg}} = (1 - w) s_t^* v_{\text{uncond}} + w v_{\text{cond}}$.
- **Autoguidance** (*Guiding a Diffusion Model with a Bad Version of Itself*, Karras et al., NeurIPS 2024 Oral, `arXiv:2406.02507`): replaces the unconditional branch with an under-trained or smaller *conditional* model, improving quality without the mode-collapsing diversity penalty of unconditional CFG.
- **Model-Guidance (MG)** (*Diffusion Models without Classifier-free Guidance*, Tang et al., 2025, `arXiv:2502.12154`): folds guidance into the training target so inference needs only **1 forward pass per step** (no 2× batch doubling).

**(b) Extrapolation to this project (and robotics evidence gap).**
*Honest evidence note:* Interval CFG, CFG-Zero*, Autoguidance, and Model-Guidance have **strong evidence in image/video generation**, and **weak/unverified published evidence specifically in robotic trajectory generation** (many robotics policies like Diffusion Policy, $\pi_0$, and DiffusionSeeder run with `cfg=1.0`—no CFG at all—because conditional robotics policies prioritize diversity and exact conditioning over "mode sharpening").
- **For your checkpoints (`p_drop=0.1`, currently evaluated at `cfg=2.0`):**
  1. **Test `cfg_weight` sweep (`1.0, 1.3, 1.5, 2.0`) + Interval CFG (`t in [0.15, 0.75]`) + CFG-Zero\*** immediately at **zero retraining cost**. Because your downstream optimizer *wants* diverse candidates, `cfg=2.0` across all $t \in [0, 1]$ may actually be over-collapsing candidate diversity! Interval CFG directly tests this while cutting inference compute ~35–40%.
  2. **Skip Autoguidance and Model-Guidance** for now: Autoguidance requires maintaining/evaluating a second checkpoint, and Model-Guidance requires retraining to fix a problem that Interval CFG (or simply lowering `cfg_weight` to `1.0–1.5`) may already solve for free.

---

## 4. Auxiliary Task Losses on $\hat{x}_1$ and Physics/Objective-Aware Training

### 4.1 Auxiliary Costs on $\hat{x}_0 / \hat{x}_1$ and Their Failure Modes

**(a) Reported in literature.**
Adding a differentiable downstream physics, PDE, or task cost on the one-step clean estimate $\hat{x}_1(x_t, t) = x_t + (1-t)v_\theta(x_t, t)$ (or $\hat{x}_0$ in DDPM) is widely explored in scientific ML and motion generation:
- **Physics-Informed Diffusion Models (PIDM)** (Bastek et al., ICLR 2025, `arXiv:2403.14404`) embeds PDE residual losses evaluated on $\hat{x}_0$ during diffusion training and analyzes the fundamental tension between matching the data distribution and minimizing deterministic physical residuals.
- **PhysDiff** (*PhysDiff: Physics-Guided Human Motion Diffusion Model*, Yuan et al., ICCV 2023 Oral, `arXiv:2212.02500`) avoids noisy training-time $\hat{x}_0$ penalty conflicts by projecting intermediate denoised motions through a physics simulator at inference time instead.
- Across physics-informed diffusion and RL/reward-aligned flow matching (e.g., *Reward Score Matching*, *GARDO*, *Adjoint Matching*), **three canonical failure modes** are documented:
  1. **Jensen's Inequality / Posterior Mean Bias:** The Bayes-optimal flow velocity predicts the conditional expectation $\hat{x}_1^* = \mathbb{E}[x_1 \mid x_t]$. At small/intermediate $t$, $x_t$ is compatible with *multiple* valid ergodic trajectories (e.g., clockwise vs. counter-clockwise loop). Their average $\mathbb{E}[x_1 \mid x_t]$ collapses toward the center of the domain and is **not** a valid ergodic trajectory! Applying a nonlinear task cost $J(\hat{x}_1)$ at small $t$ penalizes the true Bayes-optimal velocity, forcing the network to commit prematurely to a single mode (causing **mode collapse** and biased vector fields).
  2. **Proxy Reward Hacking:** When $J(\hat{x}_1)$ has a mathematical loophole relative to the true physical objective, gradient descent through $J$ exploits it aggressively (e.g., violating unpenalized kinematics or collapsing to degenerate solutions).
  3. **Gradient Dominance Across $t$:** Unweighted or overly aggressive auxiliary weights $\lambda$ overwhelm the score/flow matching loss near $t \to 1$ or destabilize noisy $t \to 0$ steps.

**(b) Extrapolation to this project — your data ALREADY exhibit all three failure modes!**
1. **Your `t^2` ramp is theoretically well-motivated** (it zeroes out the Jensen posterior-mean bias near $t=0$ and concentrates Sinkhorn pressure where $\hat{x}_1$ is already committed to one mode near $t \to 1$). However, at `weight = 630`, the auxiliary term can still dominate `loss_cfm` near $t \to 1$, biasing samples toward a single Sinkhorn-optimal mode and explaining why high `w` trades away diversity.
2. **Textbook proxy reward hacking already happened in your repo:** Because `sinkhorn_error` and `ErgodicEnergy` weight B-spline samples uniformly (`1/T`) rather than by arc length ($\Delta s_i / \sum \Delta s_j$), backpropagating through them rewards **control-point bunching** (spending tiny $\Delta s$ inside density peaks and leaping across gaps). That directly explains `selfsup`'s **3.40× `E_arclen / E_param` inflation** and the terrible within-shape Spearman rank correlation ($\rho = 0.16\text{–}0.33$) between `E_param` and `E_arclen`.
3. **Fix:** Replacing uniform weights `1/T` with differentiable arc-length weights $w_i = \frac{\|\Delta c_i\|}{\sum_j \|\Delta c_j\|}$ inside `sinkhorn_error` (and `ErgodicEnergy`) closes the reward-hacking loophole cleanly at the source. Also monitor candidate diversity vs. `ergodic.weight`—if `w=630` collapses mode spread, cutting `w` or raising the ramp exponent to $t^3$ (or $t^4$) protects early-flow multi-modality.

### 4.2 Amortized Optimization and Learning to Warm-Start Trajectory Optimizers

**(a) Reported in literature.**
- **Amortized Optimization** (*Tutorial on Amortized Optimization for Learning to Optimize over Continuous Domains*, Amos, *Foundations and Trends in Machine Learning*, `arXiv:2202.00665`): formalizes the distinction between **regression-based amortization** (supervised on offline solver outputs—prone to averaging multi-modal optima and distribution shift) and **objective-based amortization** (self-supervised directly on the downstream cost $f(\theta; c)$—requires no offline solver dataset, naturally generalizes to new contexts, and pairs directly with iterative solver refinement).
- **DiffusionSeeder** (*DiffusionSeeder: Seeding Motion Optimization with Diffusion for Rapid Motion Planning*, Huang et al., CoRL 2024, `arXiv:2410.16727`): the closest robotics template to your pipeline. A conditional DDPM generates diverse multi-modal seeds in **~6 ms** to warm-start GPU-parallel motion optimization (**cuRobo**). Key lesson: **raw seeds do not need to be collision-free or globally optimal**—they only need to land inside good basins of attraction so a few local ESDF-gradient iterations converge! Reported metrics: **average 12× speedup** (up to **36× on hard high-quantile problems**), **+10% sim success rate**, and **86% real Franka success in 26 ms** (+51% success, 2.5× faster than cold-start cuRobo).
- **Flow-Opt** (*Flow-Opt: Scalable Centralized Multi-Robot Trajectory Optimization with Flow Matching and Differentiable Optimization*, Idoko, Jadhav & Singh, Oct 2025, `arXiv:2510.09204`): pairs a DiT flow-matching prior with a **post-generation differentiable Safety Filter (SF)** solved via Alternating Minimization (AM) over primal trajectory coefficients $\xi$, slacks $s$, and **Lagrange multipliers $\lambda$**. Importantly, Flow-Opt does **not** interfere with noisy intermediate flow steps; instead, a separate transformer **initialization network** predicts context-specific $(\xi_0, \lambda_0)$ and is trained **self-supervised** by backpropagating through the unrolled differentiable AM solver's fixed-point residual!
- **EDMP** (*EDMP: Ensemble-of-costs-guided Diffusion for Motion Planning*, Saha et al., ICRA 2024, `arXiv:2309.11414`): combines a scene-agnostic trajectory diffusion prior with an ensemble of inference-time collision/task cost gradients across diverse environments without retraining per obstacle layout.

**(b) What metric should a warm-start model be trained and selected on?**
Literature (`Amos, 2023`; `Huang et al., 2024`; `Idoko et al., 2025`) points to a sharp conclusion: **never select checkpoints on raw CFM MSE or raw `E_param`.**
For a multi-start warm-starter feeding a solver $\mathcal{S}_K$ ($K$ iterations) with $M$ parallel candidates $\{x^{(1)}, \dots, x^{(M)}\}$:
1. **Primary selection metric (checkpoint validation):** **Best-of-$M$ post-refinement physical cost** $\min_{m=1..M} E_{\text{arclen}}(\mathcal{S}_K(x^{(m)}))$ at your target deployment budget ($K=40\text{–}100$), *subject to* hard start-point and feasibility constraints.
2. **Secondary thesis reporting metrics (the DiffusionSeeder / warm-start standard):**
   - **Anytime / Time-to-Target curve:** wall-clock time (generator + solver) to reach a target physical ergodic error $E_{\text{arclen}} \le \tau$ (showing the speedups at the 50th, 75th, and 90th-percentile "hard shapes").
   - **Catastrophic failure rate:** fraction of shapes exceeding $2\times$ independent reference cost (your Phase 1.2 metric—now valid with the `Adam b100@1000` reference!).
   - **Feasibility & Start-Error:** hard feasibility rate on obstacles and exact start-point error (exposing `selfsup`'s `0.41` start error transparently!).
   - **Downstream closed-loop utility:** in active sensing, matched-distance `E_truth`, `belief_rmse`, and `swept06` (which already revealed `selfsup`'s hidden `belief_rmse` degradation!).

---

## 5. Multi-Modality and Diversity for Warm Starts

### 5.1 Why Diversity Matters and How Papers Measure It

**(a) Reported in literature.**
- **DiffusionSeeder** (`Huang et al., 2024`, `arXiv:2410.16727`) explicitly attributes its 12×–36× speedup on hard cluttered scenes to generating **multi-modal seeds spanning distinct topological basins** (e.g., routing left vs. right of obstacles) so GPU-parallel local optimization escapes local traps.
- **CSVTO** (*Constrained Stein Variational Trajectory Optimization*, Power & Berenson, IEEE T-RO 2024, `arXiv:2308.12110`) and **SVES** (*Stein Variational Ergodic Search*, Lee et al., RSS 2024, `arXiv:2406.11767`) both frame trajectory optimization over *distributions of interacting trajectories*, proving that **SVGD kernel repulsion** prevents particle collapse into a single suboptimal local minimum in non-convex landscapes.
- **Standard diversity metrics in trajectory planning literature:**
  1. **Mean / Minimum Pairwise Trajectory Distance** (Euclidean on rendered curve points, Fréchet, or DTW—note: measuring in rendered curve space is invariant to control-point reparameterization!).
  2. **Kernel Diversity / DPP Log-Determinant** $\log\det(K + \epsilon I)$ or RBF energy $\frac{1}{M^2}\sum_{i,j} k(x^{(i)}, x^{(j)})$, which captures *spread across all $M$ candidates* better than mean pairwise distance (which can be gamed by 2 clusters of $M/2$ identical curves).
  3. **Best-of-$M$ vs. Mean-of-$M$ Gap** (and Best-of-$M$ improvement curve as $M$ grows from $1 \to 4 \to 16$): directly measures *useful* diversity for a downstream optimizer, rather than noisy junk diversity!

### 5.2 How One-Step Generators Preserve Diversity (and Why `selfsup` Collapsed)

**(a) Reported in literature.**
- **Amortized SVGD** (*Learning to Draw Samples: With Application to Amortized MLE*, Wang & Liu, `arXiv:1611.01722`; *Learning to Draw Samples with Amortized Stein Variational Gradient Descent*, Feng, Wang & Liu, UAI 2017): trains a neural sampler $x = f_\theta(z; c)$ by matching its output updates to the **SVGD functional gradient** $\phi^*(x_i) = \frac{1}{M}\sum_{j=1}^M \big[ k(x_j, x_i)\nabla_{x_j}\log p(x_j \mid c) + \nabla_{x_j} k(x_j, x_i) \big]$, rather than naively adding an uncalibrated scalar repulsion penalty. The kernel gradient $\nabla k$ automatically balances exploitation (score) against exploration (repulsion) using the **median heuristic** bandwidth $h = \text{med}^2 / \log M$.
- **Distributional one-step alignment:** Recent one-step diffusion/alignment literature (e.g., *f-divergence distribution matching*, *GARDO*) emphasizes that reverse-KL or direct energy minimization $\mathbb{E}[E(f_\theta(z))]$ is inherently **mode-seeking**; preserving multi-modality requires either an explicit entropy/repulsion term in a well-scaled metric space or latent conditioning that cannot be ignored by the architecture.

**(b) Extrapolation to `selfsup` in this project.**
Your `selfsup` model already gets strong `E_arclen` after Adam (`0.134`) in 56 ms (1-NFE), yet suffers from three fixable defects: (i) no `start_cond`/`start_inpaint`, (ii) uniform `E_param` causing 3.40× arc-length hacking, and (iii) collapsed diversity (`~0.08`).
Why did `selfsup`'s diversity collapse? Two structural reasons:
1. **Architectural noise suppression:** Injecting random noise $z$ only at the input layer of an 86.7M U-Net lets the first conv/residual blocks zero out $z$ to minimize deterministic `ErgodicEnergy`. Replacing the input-noise U-Net with a **DiT where $z$ enters every block via adaLN-Zero** (alongside `start_emb`)—or using $K$ learned diverse mode tokens—prevents $z$-ignoring.
2. **Curse-of-dimensionality RBF repulsion in 50D control-point space:** A fixed-floor RBF kernel in $\mathbb{R}^{50}$ produces vanishing repulsion gradients once candidates separate slightly or collapse onto a degenerate manifold. Switching to **Amortized SVGD updates** (with median-heuristic bandwidth on **rendered curve descriptors** or **Fourier coverage trajectories**, or maximizing $\log\det(K_{\text{curve}} + \epsilon I)$) maintains genuinely distinct geometric homotopy classes.

*Important caveat for active sensing:* Even if you fix `selfsup`, remember your Phase 2 result (`Kontext/2026-12-16_analyse_letzte_24h.md`): `selfsup` achieved lower `E_truth` than `linear` but **worse `belief_rmse` in all 6 cells**! Why? Likely because `selfsup` ignores the start point and bunches trajectories aggressively onto current belief peaks (exploiting the current wrong belief instead of smoothly sweeping uncertain regions). Fixing `start_inpaint` + `E_arclen` + `FLAT2400` belief shapes is mandatory before `selfsup` can be trusted in active sensing.

---

## 6. Inference-Time Guidance, Constraints, and Inpainting

### 6.1 Guidance on $\hat{x}_1$ vs. Backpropagation Through the ODE

**(a) Reported in literature.**
- **Diffusion Posterior Sampling (DPS)** (*Diffusion Posterior Sampling for General Noisy Inverse Problems*, Chung et al., ICLR 2023, `arXiv:2209.14687`) approximates the intractable posterior score $\nabla_{x_t}\log p(y \mid x_t)$ by evaluating the likelihood on the Tweedie clean estimate $\hat{x}_0(x_t)$ and taking $\nabla_{x_t} \ell(\hat{x}_0(x_t))$ (in practice, robotics implementations like MPD/EDMP often drop the expensive Jacobian $\frac{\partial \hat{x}_0}{\partial x_t}$ and apply $\nabla_{\hat{x}_1} \ell(\hat{x}_1)$ directly as a fast first-order surrogate).
- **D-Flow** (*D-Flow: Differentiating through Flows for Controlled Generation*, Ben-Hamu et al., ICML 2024, `arXiv:2402.14017`) differentiates through the entire ODE solver to optimize the *initial noise* $x_0$ via L-BFGS/Adam so that $\text{ODE}(x_0)$ minimizes a target cost while staying strictly on the learned data manifold.
- **Coupled / Flow-specific guidance** (2025–2026 literature, e.g., Feng et al., ICML 2025; *GuideFlow*, `arXiv:2511.18729`): highlights that naive diffusion guidance formulas break flow-matching couplings if applied at $t \approx 0$; ramping guidance in mid-to-late flow ($t \ge 0.3$) or pairing with EBM/projection steps stabilizes trajectories.

**(b) Extrapolation to this project.**
1. **Immediate bug fix (zero retrain):** In `flow_matching_cond_particles_start.py:496`, `obstacle` repulsion calls `curve_repulsion_grad(x, obstacle, B_basis)` on the **noisy state $x_t$**, whereas `guide` (line 503) correctly evaluates on the **predicted endpoint $\hat{x}_1 = x_t + (1 - t) v$**! Evaluating obstacle repulsion on $\hat{x}_1$ (DPS-style) steers the flow around barriers *early* while $x_t$ is still malleable, rather than pushing Gaussian noise near $t=0.3$.
2. **Do NOT use D-Flow at inference time:** Optimizing $x_0$ through 16 ODE steps via L-BFGS requires 5–20× more runtime and memory—completely defeating the speed advantage of a warm-starter when your downstream `Adam`/`TSVEC` solver can already optimize the B-spline curve directly on the true ergodic + obstacle cost in milliseconds!

### 6.2 Hard Obstacle & Constraint Handling

**(a) Reported in literature.**
- **SafeDiffuser** (*SafeDiffuser: Safe Planning with Diffusion Probabilistic Models*, Xiao et al., 2023, `arXiv:2306.00148`): embeds **Control Barrier Functions (CBFs)** into reverse diffusion steps to guarantee finite-time invariance of safe sets.
- **Projected Diffusion Models** (*Constrained Synthesis with Projected Diffusion Models*, Christopher, Baek & Fioretto, NeurIPS 2024, `arXiv:2402.03559`): projects intermediate samples onto feasible constraint sets via iterative constrained optimization during sampling, guaranteeing hard constraint satisfaction.
- **SafeFlowMatcher** (*SafeFlowMatcher: Safe and Fast Planning using Flow Matching with Control Barrier Functions*, Sept 2025, `arXiv:2509.24243`) and **Safe Flow Matching** (Apr 2025, `arXiv:2504.08661`): argue that constraining every noisy intermediate flow step causes local traps and distribution drift; instead, they use a **prediction-correction integrator** pairing fast flow steps with a vanishing time-scaled **CBF-QP** safety filter.
- **FlowMP** (*FlowMP: Learning Motion Fields for Robot Planning with Conditional Flow Matching*, IROS 2025, `arXiv:2503.06135`) and **GuideFlow** (*Constraint-Guided Flow Matching for Planning in End-to-End Autonomous Driving*, Nov 2025, `arXiv:2511.18729`) incorporate explicit second-order kinematics or EBM constraint guidance natively into flow matching.

**(b) Extrapolation to `u_trap` (0% feasibility) in this project.**
**Be brutally honest here:** No local inference-time gradient repulsion, CBF-QP, or polish step can solve a concave `u_trap` reliably when the unconditional/obstacle-blind generator places the entire B-spline across the closed back wall of the U-pocket! Local gradients push the curve *into the dead-end pocket* instead of reversing around the open mouth (wrong homotopy class).
- **What actually solves concave obstacles (`u_trap`):**
  1. *Zero-retrain partial mitigation:* evaluate repulsion on $\hat{x}_1$ + **zero out particle density $\mu = 0$ inside obstacle interiors** (and optionally mask/remove obstacle-interior particles before conditioning so the model stops trying to cover unreachable mass inside the wall!). Wait—verify whether your Phase 1.3 test already masks $\mu$ inside obstacles; even if it does, a wall *between* two high-density lobes still needs geometric wall awareness.
  2. *True retraining fix (2D & 3D unified):* append a **signed-distance channel `sdf(x)`** directly to each conditioning particle (`[x, y, mu, sdf]` in 2D; `[x, y, z, mu, sdf]` in 3D) and include obstacle-augmented training trajectories (generated with SDF barriers). That generalizes beyond single spheres (`obstacle_cond.py`) to arbitrary walls, gates, and concave traps with ~1 extra input channel.

### 6.3 Start/Goal Inpainting

**(a) Reported in literature.**
- **RePaint** (*RePaint: Inpainting using Denoising Diffusion Probabilistic Models*, Lugmayr et al., CVPR 2022, `arXiv:2201.09865`) demonstrated that naive replacement inpainting during reverse sampling causes **boundary disharmony** (the generated region fails to match the pinned boundary cleanly) unless harmonized via resampling steps or explicit conditioning.
- **Diffuser** (`Janner et al., 2022`) and **MPD** (`Carvalho et al., 2023`) pin start/goal states at every denoising step.

**(b) Extrapolation to this project.**
Your dual strategy—**feeding `start` via FiLM/adaLN AND hard-inpainting control point 0 at every training and sampling step (`start_inpaint=True`)**—is strictly superior to RePaint-style post-hoc replacement because the network is *trained* on the exact inpainted manifold (zero harmonization jump!). Fixing the silent `inpaint` overwrite bug in `flow_matching_cond_particles_start.py` (already committed per `Kontext/2026-12-16_analyse_letzte_24h.md`) closes the main inference leak here. One minor check for B-spline kinematics: in a clamped uniform B-spline, control point 0 pins $x(0) = p_0$, while the initial tangent $x'(0) \propto c_1 - c_0$ is controlled by control point 1—your `Conv1d(k=3)` `x_embedder` directly couples $c_0$ and $c_1$, which is why keeping `Conv1d(k=3)` in the DiT stem is a very smart design choice!

---

## 7. 3D / $\mathrm{SE}(3)$ Trajectories: Riemannian Flow Matching vs. `rot6d`

**(a) Reported in literature.**
- **Continuous 6D rotations (`rot6d`):** Zhou et al. (*On the Continuity of Rotation Representations in Neural Networks*, CVPR 2019, `arXiv:1812.07035`) proved all $\le 4\text{D}$ representations (Euler angles, axis-angle, unit quaternions) suffer topological discontinuities in Euclidean regression, whereas `rot6d` (two $\mathbb{R}^3$ columns orthogonalized via Gram-Schmidt) is continuous and widely adopted in robotics policies.
- **Riemannian Flow Matching (RFM):** Chen & Lipman (*Flow Matching on General Geometries*, ICLR 2024, `arXiv:2302.03660`) generalized flow matching to Riemannian manifolds (including $\mathrm{SO}(3)$ and meshes) using geodesic interpolants $R_t = R_0 \exp(t \log(R_0^\top R_1))$ and tangent-space velocity matching $\dot{R}_t \in T_{R_t}\mathrm{SO}(3)$.
- **Riemannian Flow Matching Policies (RFMP):** Braun, Jaquier, Rozo & Asfour (*Riemannian Flow Matching Policy for Robot Motion Learning*, IROS 2024, `arXiv:2403.10672`) applied RFM to robotic motion policies on $\mathbb{R}^3 \times \mathrm{SO}(3)$ / $\mathcal{S}^3$, showing smoother manifold-consistent trajectories and faster integration than Euclidean or diffusion baselines.
- **SE(3)-DiffusionFields:** Urain et al. (ICRA 2023, `arXiv:2209.03855`) learned $\mathrm{SE}(3)$ diffusion priors for joint grasp and motion optimization.
- **ReSeFlow:** Wang et al. (*ReSeFlow: Rectifying SE(3)-Equivariant Policy Learning Flows*, Sept 2025, `arXiv:2509.22695`) combined **$\mathrm{SE}(3)$-equivariant networks** with geodesic consistency and rectified flow for 1-step 3D manipulation, achieving strong error reductions in small-data 3D tasks (e.g., painting/rotating shapes).
- **TSVEC:** Li et al. (*Stein Variational Ergodic Surface Coverage with SE(3) Constraints*, Mar 2026, `arXiv:2603.09458`) performs preconditioned $\mathrm{SE}(3)$ SVGD directly on the Lie group for surface coverage.

**(b) Does Riemannian $\mathrm{SO}(3)$ actually matter for small datasets? Extrapolation to this project.**
We must carefully separate **two distinct ideas** that are often conflated:
1. **$\mathrm{SE}(3)$ Equivariance** (architecture commutes with 3D rigid transforms, as in ReSeFlow): **Strong evidence** for dramatic sample-efficiency gains on small 3D datasets (effectively multiplying dataset size by the continuous $\mathrm{SE}(3)$ group without relying solely on data augmentation).
2. **Geodesic $\mathrm{SO}(3)$ Flow Matching vs. ambient Euclidean `rot6d`:**
   - *Where geodesic $\mathrm{SO}(3)$ wins:* Ambient linear interpolation $(1-t)r_0 + t r_1$ in `rot6d` ($\mathbb{R}^6$) passes through near-singular / linearly dependent 2-column matrices when $R_0$ and $R_1$ are nearly opposite ($\theta \approx \pi$), causing angular-velocity distortion and Gram-Schmidt instability, especially in few-step ODE integration. Geodesic $\mathrm{SO}(3)$ interpolation gives exact constant angular velocity and zero singularities.
   - *Where evidence is modest for YOUR thesis:* Your 3D models (`lm630dit`, `lm630unet`) already exist, have 4,200 cluster evaluation runs with strong `belief_rmse`, and act as **warm starts** for a downstream $\mathrm{SE}(3)$ solver (which projects orientations onto $\mathrm{SO}(3)$ anyway). Moreover, `rot6d` + heavy $\mathrm{SE}(3)$ geometric augmentation avoids the engineering complexity of Lie-group B-spline differentiation and tangent-space CFG/ergodic-loss coupling.
   - **Verdict:** Treat Riemannian $\mathrm{SO}(3)$ flow matching (`Chen & Lipman, 2024`; `Braun et al., 2024`) and $\mathrm{SE}(3)$-equivariant backbones (`ReSeFlow, 2025`) as a **principled Limitations & Future Work section** in Chapter 5—do *not* rewrite your working 3D pipeline unless 3D orientation artifacts are actively failing your benchmarks. (If you *do* touch 3D inference, adding particle KV-caching to `lm630dit` at `N=512, D=768` gives an immediate zero-retrain speedup.)

---

## 8. Synthesis for THIS Project

### 8.1 Ranked Action Table

Ranked by **(expected thesis impact × evidence strength) / engineering & GPU cost**:

| Rank | Technique | Evidence Strength | Expected Effect Here | Cost | Main Risk |
|---:|---|---|---|---|---|
| **1** | **Particle KV-caching + Heun/Midpoint (RK2) + Interval CFG (`t ∈ [0.15, 0.75]`) + CFG weight sweep (`1.0–2.0`)** (`Karras 2022`; `Kynkäänniemi 2024`; `Fan 2025`) | **Strong** (RK2, Interval CFG, KV-cache); **Medium** (CFG-Zero* in robotics) | **~2–3× faster inference** on frozen `dit630`/`unet630`/`lm630dit`; potential diversity & best-of-$M$ gain if `cfg=2.0` is currently over-sharpening. | **Zero-retrain** (~40 LOC) | Minimal; easy to ablate in <1 h on Phase 0 grid. Note: Heun doubles NFEs per step (so 8 Heun = 16 Euler NFEs; test 4–8 Midpoint/Heun vs. 16 Euler!). |
| **2** | **Move inference obstacle guidance from noisy $x_t$ to $\hat{x}_1 = x_t + (1-t)v$** (`Chung 2023`; `GuideFlow 2025`) | **Strong** | Cleaner early homotopy avoidance on `narrow_gate` and `diagonal_barrier`; fixes inconsistency with `guide` (line 503). | **Zero-retrain** (~3 LOC) | Will *not* fix concave `u_trap` alone (local gradient limitation); step scale may need re-tuning. |
| **3** | **Arc-length-weighted Sinkhorn & Fourier auxiliary loss** ($w_i = \Delta s_i / \sum \Delta s_j$) | **Strong** (directly confirmed by your Phase 1.1 Spearman $\rho=0.16\text{–}0.33$ & 3.40× `selfsup` ratio!) | Eliminates control-point bunching reward hacking; aligns training objective with physical `E_arclen` evaluation. | **Retrain** (~6 LOC in loss) | None mathematically; only risk is GPU wall-time / breaking model freeze if thesis deadline is imminent. |
| **4** | **Training hygiene for DiT: EMA (`0.999–0.9995`) + Logit-Normal $t$ + QK-Norm** (`Karras 2024`; `Esser 2024`; `Liu 2025`) | **Strong** | Smoother vector field, better 4–8 step ODE quality, better stability under `w=630` auxiliary loss. | **Retrain** (~35 LOC) | Wrong EMA decay (e.g., `0.9999` on short runs) lags behind training; check total step count first! |
| **5** | **Density-aware particle encoding: stratified 50/50 sampling + rich `mu` features + learnable $\beta \log(\mu + \epsilon)$ cross-attn bias + multi-scale Fourier `(x,y)`** (`Tancik 2020`; measure-weighted attn) | **Medium–Strong** | Directly targets active-sensing OOD drift on full-square belief maps and narrow peaks (`1/193` dilution fix). | **Retrain** (~30 LOC) | Must keep particle sampling consistent between static DB and active-sensing loop; verify no shift on sparse shapes. |
| **6** | **Fix U-Net time scaling (`1000 * t`) + zero-init cross-attn + slim bottleneck (`D4=2*D`)** (`Esser 2024`; `Chen 2024`) | **Strong** | Restores a **scientifically fair** U-Net vs. DiT comparison; shrinks U-Net from 87.5M $\to$ ~30M and improves few-step U-Net ODE. | **Retrain** (~10 LOC) | Only needed if U-Net vs. DiT is a headline architectural comparison in Ch. 4 (otherwise disclose the bug transparently). |
| **7** | **Particle SDF channel `[x, y, mu, sdf]`** (for arbitrary 2D/3D obstacles) | **Medium** (standard in robotics motion planning, e.g., `DiffusionSeeder`/`MPD`) | Only principled way to fix concave `u_trap` (0% $\to$ high feasibility) and generalize 3D beyond single spheres. | **Retrain** + obstacle GT data | Requires generating obstacle-aware training trajectories (non-trivial data pipeline cost!). |
| **8** | **Upgraded 1-step `selfsup-v3` (DiT + `start_inpaint` + `E_arclen` + AdaLN-$z$ + Amortized SVGD curve diversity)** (`Amos 2023`; `Feng 2017`; `Power 2024`) | **Medium** (strong theory, needs tuning in practice) | Potential standout thesis contribution: <5 ms solver-free, start-respecting, multi-modal amortized warm-starter. | **Retrain** (new run + tuning) | High tuning risk for diversity vs. quality balance and active-sensing `belief_rmse`; easy to burn 1 week. |
| **9** | **Shallow 1–2 layer ISAB / Perceiver Resampler + global spectral $\phi_k$ in adaLN** (`Lee 2019`; `Jaegle 2022`) | **Medium** | Adds inter-particle global mode context and cuts cross-attn FLOPs 4–8× (mostly matters in 3D `N=512`). | **Retrain** (~50 LOC) | Over-parameterization risk on 775 shapes (`DP3` warning: heavier point encoders can hurt small-data generalization). |
| **10** | **Checkpoint selection on post-refinement Best-of-$M$ `E_arclen`** (`Huang 2024`; `Amos 2023`) | **Strong** | Selects models for what they are actually used for (downstream warm-start basins), not proxy MSE. | **Fine-tune / Eval-only** (works on existing saved epoch checkpoints!) | Slightly slower validation epochs (can run every 20 epochs on a 10-shape val subset). |
| **11** | **Shortcut Models / MeanFlow / 2-Reflow** (`Frans 2025`; `Geng 2025`; `Liu 2023`) | **Strong** (vision), **Weak–Medium** (your regime) | Cuts 8–16 steps down to 1–2 steps (~30–60 ms). | **Retrain** (complex) | High complexity, JVP/SDPA friction (MeanFlow), diversity loss (Reflow), tiny wall-clock savings vs. downstream solver time. |
| **12** | **Riemannian $\mathrm{SO}(3)$ Flow Matching + $\mathrm{SE}(3)$ Equivariance** (`Chen & Lipman 2024`; `Braun 2024`; `Wang 2025`) | **Strong** (for equivariance), **Medium** (for geodesic vs. `rot6d`) | Cleaner 3D rotation geometry and small-data efficiency in 3D. | **Major retrain / rewrite** | Severe scope creep; downstream TSVEC already projects onto $\mathrm{SE}(3)$. Keep for Ch. 5 Future Work. |

### 8.2 What Is *Over-Hyped* for This Setting (and Why)

For **~775 base shapes, 25 tokens, 2D B-splines, used as a warm start for a local solver**, the following widely discussed 2024–2026 techniques are **over-hyped traps**:

1. **1B-scale VLA/DiT tricks (MoDE sparse MoE, Dita in-context token fusion, massive depth/width scaling):** `RDT-1B`, `ScaleDP`, `Dita`, and `MoDE` solve multi-embodiment capacity bottlenecks across $10^5\text{–}10^6$ trajectories. On 775 densities and 25 tokens, your 40M DiT-S is already capacity-saturated; concatenating 256 particle tokens into self-attention (Dita-style) wastes ~10× FLOPs, and MoE routing will overfit.
2. **Naive Minibatch OT-CFM (`Tong 2024`; `Pooladian 2023`):** Frequently recommended as a "free 15-line flow-matching upgrade," but **mathematically broken** for conditional generation when every batch element has a unique augmented density + start point. Pairing $x_0$ across distinct conditions corrupts the conditional transport map.
3. **1-step CFM distillation (MeanFlow, Shortcut Models, 2-Reflow):** Great for 100 Hz closed-loop visuomotor policies (`FlowPolicy`) or billion-pixel image generators, but **solving the wrong bottleneck here**. With KV-cache + Interval CFG + 8-step RK2, `dit630` already generates 16 candidates in ~150 ms—negligible next to 40–100 iterations of TSVEC/Adam/Sun and a 5-round exploration mission.
4. **JiT $x$-prediction (`Li & He, 2025`) as a silver bullet:** JiT's manifold collapse argument applies when ambient dimension ($768\text{–}3072$ per raw image patch) exceeds network width. Your ambient trajectory dimension is **50** ($25 \times 2$)—nearly $8\times$ *smaller* than $D=384$.
5. **Heavy 3D point-cloud encoders (PointNet++, Point Transformer) and D-Flow test-time ODE backprop:** `DP3 (Ze et al., 2024)` explicitly proved complex point encoders lose to streamlined MLPs in small-data robotics; `D-Flow (Ben-Hamu et al., 2024)` is far slower than simply running your existing differentiable `Adam`/`TSVEC` solver directly on the generated B-spline!
6. **Autoguidance (`Karras 2024`) and Model-Guidance (`Tang 2025`):** Built to shave 0.5 FID on ImageNet-512. In a warm-starter where `cfg=1.0–1.5` or Interval CFG already gives fast, diverse multi-modal seeds, maintaining a second degraded checkpoint or rewriting the training objective is pure distraction.

### 8.3 What a Critical 2026 Thesis Examiner Considers the *Expected Baseline Recipe*

A robotics/ML thesis committee in 2026 evaluating conditional flow-matching trajectory warm-starters will **not** expect MeanFlow, MoE, or a full Riemannian rewrite—*but they will immediately probe these seven baseline hygiene items*:

1. **Fair Backbone Comparison:** Both U-Net and DiT must share the same time-embedding scaling (`1000 * t`), zero-initialized conditioning projections, and comparable parameter/FLOP budgets (or explicitly report the parameter-efficiency asymmetry and disclose the U-Net's unscaled-$t$ quirk as a limitation/ablation).
2. **Standard 2024–2026 CFM Training Hygiene:** Linear OT path, **EMA weights** (missing right now—likely the #1 question an ML examiner will ask!), and justification for time sampling (uniform vs. logit-normal) and CFG dropout/weight (including a `cfg=1.0` no-guidance baseline to prove CFG actually helps warm-start quality rather than hurting diversity!).
3. **Metric Consistency Between Training, Selection, and Evaluation:** Demonstrating awareness of the `E_param` vs. `E_arclen` discrepancy—as you already discovered in Phase 1.1!—is actually a **major scientific strength** if framed cleanly; leaving an unfixed `E_param` training loss without at least discussing its 3.40× reward-hacking effect in `selfsup` would be a glaring vulnerability.
4. **Warm-Start-Specific Evaluation Protocol (the `DiffusionSeeder` / `Flow-Opt` standard):**
   - Paired statistical tests across held-out densities (your Wilcoxon + Holm setup is already strong),
   - **Wall-clock Pareto / Anytime curves** (total time = neural generation + $K$ solver steps vs. physical `E_arclen`, compared against cold-start `linear` and `random_walk` given the *same total wall-clock budget*),
   - **Tail/hard-case failure rates** (`> 2× Ref` against a strong independent reference like `Adam b100@1000`),
   - **Explicit diversity vs. quality analysis** (showing how Best-of-$M$ scales with $M \in \{1, 4, 8, 16\}$ and proving the generative prior provides multi-modal basins rather than one memorized mode).
5. **Honest Handling of Constraints & Failures:** Showing hard feasibility rates (including honest failures like `u_trap` = 0% and `selfsup` start error = `0.41`), rather than burying them in aggregate averages, plus explaining *why* local inference-time repulsion cannot switch homotopy classes without obstacle/SDF conditioning.
6. **Solver-Agnostic & Closed-Loop Validation:** Testing across multiple downstream solvers (`Adam`, `TSVEC`, `Sun`) and under closed-loop distribution shift (active sensing with matched path-length budgets and equal-footing metrics `E_truth`, `belief_rmse`, `swept06`)—already a standout strength of your Phase 0–2 matrix once `unet630` vs. `old500` is resolved cleanly.
7. **Principled Positioning Against 2024–2026 Literature:** Explicitly contrasting your amortized conditional generator against test-time ergodic solvers (`SVES`, Lee et al. 2024; `Flow Matching Ergodic Coverage`, Sun et al. 2025; `TSVEC`, Li et al. 2026), warm-start planners (`DiffusionSeeder`, Huang et al. 2024; `Flow-Opt`, Idoko et al. 2025), and B-spline flow policies (`ABPolicy`, Yang et al. 2026), while placing Riemannian $\mathrm{SO}(3)$ flows (`Chen & Lipman, 2024`; `RFMP`, Braun et al. 2024; `ReSeFlow`, Wang et al. 2025) and primal-dual $(\xi_0, \lambda_0)$ warm-starting (`Flow-Opt`) cleanly in Future Work.
