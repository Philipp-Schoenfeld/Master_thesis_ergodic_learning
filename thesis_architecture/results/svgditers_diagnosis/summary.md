# Diagnosis of the SVGD-iterations objective

64 targets, budget 500, swarm 8, sigma 0.02, level = (1 + 0.1) x plateau of the initial model's reference swarm. Device: NVIDIA RTX A5000.

## 1. Training runs (jobs 262025-262027)

| run | val tau ep0 | val tau last5 | SD last5 | val cens ep0 | val cens last5 | val e0/l ep0 | val e0/l last5 | train cost first5 | train cost last5 |
|---|---|---|---|---|---|---|---|---|---|
| base | 324 | 393 | 7.96 | 0 | 0.424 | 5.05 | 1.3e+03 | 0.753 | 0.943 |
| kl1 | 324 | 324 | 8.35 | 0 | 0.072 | 5.05 | 5.08 | 0.752 | 0.753 |
| slow (kl1, lr 3e-6, B16) | 324 | 331 | 4.14 | 0 | 0.04 | 5.05 | 5.04 | 0.752 | 0.751 |

![](figures/f1_training_curves.png)

## 2. Noise in the reward (H1) and the reference level (H2)

16 repeats per target and condition; SDs in the measure's own unit (iterations for tau / it_*, ratio to the level for errors). ICC = share of the variance that is between targets.

| condition | tau mean | SD within target | SD between targets | ICC | never reached | own plateau above level | median e0/level |
|---|---|---|---|---|---|---|---|
| det | 243 | 0 | 183 | 1 | 0 | 0 | 2.44 |
| eps | 361 | 85.4 | 117 | 0.654 | 0.236 | 0.368 | 2.85 |
| z | 264 | 101 | 177 | 0.753 | 0.192 | 0.387 | 2.43 |
| train | 353 | 95.9 | 118 | 0.604 | 0.276 | 0.396 | 2.83 |
| particles | 257 | 70.6 | 189 | 0.878 | 0.177 | 0.348 | 2.26 |

Per measure, condition `train` (log for the error ratios), plus the within-target SD that the exploration noise alone (`eps`) and solver nondeterminism alone (`det`) produce:

| measure | SD within (train) | SD between | ICC (train) | SD within (eps) | SD within (det) |
|---|---|---|---|---|---|
| tau (training reward) | 95.9 | 118 | 0.604 | 85.4 | 0 |
| training cost | 0.213 | 0.309 | 0.677 | 0.185 | 0 |
| it_rel10 (own plateau) | 110 | 63.6 | 0.251 | 108 | 0 |
| it90 (own plateau) | 105 | 58 | 0.233 | 105 | 0 |
| error after 20 it. | 0.151 | 0.416 | 0.883 | 0.146 | 0 |
| error after 50 it. | 0.152 | 0.415 | 0.881 | 0.154 | 0 |
| error after 100 it. | 0.199 | 0.398 | 0.8 | 0.149 | 0 |
| error after 500 it. | 0.23 | 0.213 | 0.462 | 0.217 | 0 |
| log-error area | 0.143 | 0.3 | 0.815 | 0.111 | 0 |
| initial error | 0.166 | 0.557 | 0.919 | 0.153 | 0 |

![](figures/f2_noise_and_level.png)


What predicts tau? Spearman correlation of tau with properties of the initial swarm, within targets (mean over targets) and pooled:

| condition | feature | rho within target | rho pooled |
|---|---|---|---|
| train | e0_min | 0.0991 | 0.5 |
| train | e0_mean | -0.015 | 0.495 |
| train | diversity | -0.214 | -0.173 |
| train | smoothness | 0.0148 | -0.0427 |
| train | length | 0.0716 | 5.7e-05 |
| train | boundary | 0.134 | -0.0216 |
| train | own_plateau | 0.454 | 0.677 |
| z | e0_min | 0.191 | 0.694 |
| z | e0_mean | 0.117 | 0.68 |
| z | diversity | -0.0469 | 0.0222 |
| z | smoothness | 0.0531 | 0.322 |
| z | length | -0.0133 | 0.378 |
| z | boundary | 0.199 | 0.0719 |
| z | own_plateau | 0.28 | 0.425 |
## 3. Shape of the convergence curve (reference runs of the initial model)

| measure | median | mean |
|---|---|---|
| t_2x | 3 | 23.9 |
| t_15x | 9.5 | 83.8 |
| tau | 334 | 243 |
| it90 | 252 | 205 |
| it_rel10 | 334 | 248 |
| jitter (own plateau) | 0.0274 | 0.035 |
| e0 / level | 2.44 | 3.31 |

![](figures/f3_trace_shape.png)

## 4. Exploration noise sigma around the reference swarm (H3)

| sigma | tau mean | SD within target | never reached | median e0/level | median own plateau/level |
|---|---|---|---|---|---|
| 0 | 292 | 0 | 0 | 2.73 | 0.909 |
| 0.002 | 310 | 58 | 0.117 | 2.71 | 0.917 |
| 0.005 | 324 | 70.6 | 0.188 | 2.68 | 0.925 |
| 0.01 | 335 | 76.5 | 0.232 | 2.8 | 0.935 |
| 0.02 | 385 | 79.5 | 0.271 | 3.32 | 0.934 |
| 0.05 | 394 | 73.1 | 0.318 | 5.79 | 0.939 |
| 0.1 | 392 | 70.6 | 0.377 | 13.1 | 0.956 |

![](figures/f4_sigma.png)

## 5. Sensitivity to tiny perturbations (H3, chaos)

| delta | SD of tau within target | median distance at t=0 | median distance at T |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1e-06 | 1.44 | 1e-06 | 9.39e-05 |
| 0.0001 | 11.7 | 0.0001 | 0.00906 |
| 0.01 | 79.7 | 0.00996 | 0.208 |

![](figures/f5_chaos.png)

## 6. Headroom: inits between the network swarm (alpha 0) and the converged swarm (alpha 1) (H4)

| alpha | median e0/level | median tau | mean tau | never reached | median own plateau/level |
|---|---|---|---|---|---|
| 0 | 2.69 | 353 | 308 | 0.169 | 0.909 |
| 0.25 | 5.56 | 213 | 239 | 0.1 | 0.774 |
| 0.5 | 6.73 | 120 | 165 | 0.075 | 0.746 |
| 0.75 | 3.55 | 41 | 74.2 | 0.0375 | 0.721 |
| 0.9 | 1.53 | 11.5 | 36.7 | 0.05 | 0.699 |
| 0.95 | 1.06 | 3 | 17.3 | 0.025 | 0.72 |
| 0.99 | 0.882 | 0 | 1.31 | 0 | 0.686 |
| 1 | 0.909 | 0 | 2.53 | 0 | 0.691 |

![](figures/f6_path.png)

## 7. Init families on the same targets (H4, H5)

| init | median e0/level | median tau | mean tau | never reached | median own plateau/level | median it90 | median diversity |
|---|---|---|---|---|---|---|---|
| net | 2.82 | 387 | 318 | 0.258 | 0.937 | 234 | 0.0435 |
| rays | 113 | 116 | 197 | 0.176 | 0.725 | 15 | 0.532 |
| chords | 204 | 500 | 411 | 0.562 | 1.28 | 25 | 0.314 |
| random | 134 | 500 | 399 | 0.578 | 1.37 | 19 | 0.25 |
| net_N1 (best candidate alone) | 2.82 | 17 | 32.3 | 0 | 0.299 | 37 | 0 |

![](figures/f7_families.png)

## 8. Is there a usable gradient? (H6)

(a) Output space: 16 targets, two independent halves of 64 perturbations (sigma 0.02) around the reference swarm (400 dims). Cosine between the two half-estimates of the smoothed gradient; null = same with shuffled rewards; last two columns: cosine of the full-sample descent direction with the steepest descent of the initial error and with the direction to the converged swarm.

| reward | median cos(A,B) | share cos > 0 | median cos null | cos with -grad e0 | cos with way to solution |
|---|---|---|---|---|---|
| tau (training reward) | 0.00643 | 0.688 | 0.00751 | -0.0225 | 0.00028 |
| training cost | -0.00466 | 0.438 | -0.0242 | -0.0261 | 0.0204 |
| it90 (own plateau) | 0.0131 | 0.562 | -0.0158 | -0.0418 | 0.0143 |
| error after 20 it. | 0.0058 | 0.625 | 0.0176 | 0.0444 | 0.00852 |
| error after 50 it. | 0.0221 | 0.812 | -0.00258 | 0.0205 | 0.0261 |
| error after 100 it. | 0.0247 | 0.688 | 0.0325 | 0.0224 | 0.0268 |
| error after 500 it. | -0.00535 | 0.438 | 0.0148 | -0.0265 | 0.0187 |
| log-error area | 0.0354 | 0.75 | -0.00794 | 0.00185 | 0.0527 |
| initial error | 0.0543 | 0.938 | -0.00171 | 0.22 | 0.000489 |

(b) Parameter space (8 independent estimates each, same batch of 8 targets): signal share of the training gradient 0.049 (median pairwise cosine 0.136); selfsup energy gradient 0.955 (cosine 0.981). Cosine between the two mean gradients: 0.815. Costs of the 8 training batches: [0.755, 0.825, 0.834, 0.769, 0.809, 0.85, 0.861, 0.812].


![](figures/f8_gradients.png)

## 9. Trained checkpoints vs the initial model, same swarms (H7)

| model | tau mean | tau median | paired diff | CI low | CI high | never reached | median e0/level | median output shift | median diversity |
|---|---|---|---|---|---|---|---|---|---|
| initial selfsup | 270 | 335 | 0 | 0 | 0 | 0.205 | 2.4 | 0 | 0.0422 |
| base | 404 | 464 | 134 | 102 | 169 | 0.447 | 1.23e+03 | 2.6 | 0.393 |
| kl1 | 274 | 336 | 3.76 | -1.37 | 9 | 0.236 | 2.37 | 0.00193 | 0.0422 |
| slow | 270 | 330 | -0.961 | -3.67 | 1.63 | 0.205 | 2.42 | 0.000925 | 0.0425 |

![](figures/f9_checkpoints.png)

