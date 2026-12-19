# [INTERIM — PRE-ADAM-REFERENCE PHASE 1] Phase 0–2 Local GPU Report (RTX 2070 SUPER)

**Scope & Caveats:**
- **Stale-reference notice:** Embedded Phase 1 (`phase1_init_sensitivity_local_gpu_arclen`, `phase1_init_sensitivity_local_gpu_legacy`) still uses the retired `tsvec@250`/`tsvec@150` reference rather than `adam@1000` (`beta=100`). All `>2xRefBest` columns and Phase 1.4 OOD reference gaps are stale until the active `adam@1000` local GPU rerun finishes.
- Phase 2 (`phase2_pilot_local_gpu`) does not depend on the Phase 1 reference and is complete (`25` shapes x `1` variant).
- Primary U-Net is `old500` (recorded user choice in `best_models.json`); `unet630` appears only as a labelled Phase 0.2 ablation.
- All summary bullets below are computed directly from the CSV artifacts.

## Data-Derived Summary
0. **Phase 0.2 latency snapshot:** `dit630@16`: 338.0 ms (H=0.3033), `old500@16`: 805.5 ms (H=0.3529), `selfsup@1`: 56.3 ms (H=0.3460), `unet630@16`: 814.3 ms (H=0.3233).
1. **Metric ranking disagreement (`E_param` vs `E_arclen`):** Within-shape Spearman rho on raw candidates is `dit630` 0.216, `old500` 0.252, `selfsup` 0.032 for learned priors versus `linear` 0.990, `linear_L35` 0.998, `random_walk` 0.998 for baselines. Mean selection regret (`E_arclen(argmin E_param) - min E_arclen`): `dit630` 0.597, `old500` 1.171, `selfsup` 0.462.
2. **Static 3-solver init-sensitivity (`n=25` shapes, fixed-budget `E_arclen` against best non-learned baseline per solver; TSVEC ratio depends on `arclen_weights`, see 1.2b _[STALE pre-`adam@1000` ref: `>2xRef` omitted pending rerun]_):** `adam`: `dit630` 0.118 (5.8x vs `random_walk` 0.677, arclen=False 1.5x); `old500` 0.147 (4.6x vs `random_walk` 0.677, arclen=False 1.5x); `selfsup` 0.134 (5.0x vs `random_walk` 0.677, arclen=False 1.8x) | `sun`: `dit630` 1.304 (7.1x vs `linear` 9.269); `old500` 1.727 (5.4x vs `linear` 9.269); `selfsup` 3.066 (3.0x vs `linear` 9.269) | `tsvec`: `dit630` 1.016 (2.5x vs `linear` 2.549, arclen=False 1.3x); `old500` 1.097 (2.3x vs `linear` 2.549, arclen=False 1.2x); `selfsup` 0.784 (3.2x vs `linear` 2.549, arclen=False 1.1x).
3. **Closed 2D obstacle barriers (strict physical radius `<=1e-3` + zero wall crossings):** `narrow_gate` learned feas `60%-100%` vs baselines `0%-95%`; `diagonal_barrier` learned feas `5%-100%` vs baselines `10%-100%`; `u_trap` learned feas `0%-0%` vs baselines `0%-95%`.
4. **Stratified active-sensing OOD (`as_round_1 -> as_round_4`; round 0 is a single GP-prior target, like-with-like best-of-k) [STALE pre-`adam@1000` ref — awaiting rerun]:** `dit630` H_gap `-0.0540 -> -0.0037`, E_arc_gap `-0.55 -> +0.99`; `old500` H_gap `-0.0228 -> +0.0352`, E_arc_gap `-0.02 -> +1.87`; `selfsup` H_gap `-0.0002 -> +0.0491`, E_arc_gap `-0.08 -> +0.86`.
5. **Phase 2 active-sensing (`n=25` shapes x `1` variant, paired Wilcoxon vs `linear`, Holm-Bonferroni per model across 18 cell-metric tests, `alpha=0.05`):** cell-mean path length `98.2%-99.8%` of cap; `dit630`: E_truth 2W/0L/4ns, belief_rmse 1W/0L/5ns, swept06 6W/0L/0ns (joint-sig all-3: 0/6, directional by mean: 6/6); `old500`: E_truth 1W/3L/2ns, belief_rmse 0W/0L/6ns, swept06 0W/0L/6ns (joint-sig all-3: 0/6, directional by mean: 2/6); `selfsup`: E_truth 0W/0L/6ns, belief_rmse 0W/0L/6ns, swept06 0W/0L/6ns (joint-sig all-3: 0/6, directional by mean: 0/6).

---

## Phase 0.2 — Few-Step ODE Sweep

# Phase 0.2: Few-Step ODE Sweep (25 shapes x 16 candidates, device=cuda)

| Model | Steps | Wall (ms) | Hellinger | Best Hellinger | E_arclen | Best E_arclen | E_param | Smooth | Length | Start Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dit630` | 2 | 58.8 | 0.5577 | 0.4525 | 11.1976 | 4.9100 | 12.2948 | 0.0386 | 6.26 | 0.0000 |
| `dit630` | 4 | 92.4 | 0.4567 | 0.3800 | 5.3650 | 2.0899 | 5.1039 | 0.0187 | 4.40 | 0.0000 |
| `dit630` | 8 | 168.5 | 0.3533 | 0.3056 | 2.5181 | 1.2791 | 1.5851 | 0.0082 | 3.80 | 0.0000 |
| `dit630` | 12 | 252.8 | 0.3155 | 0.2835 | 1.7766 | 0.9769 | 0.8090 | 0.0061 | 3.70 | 0.0000 |
| `dit630` | 16 | 338.0 | 0.3033 | 0.2747 | 1.5610 | 0.8336 | 0.6158 | 0.0055 | 3.66 | 0.0000 |
| `dit630` | 25 | 522.4 | 0.2966 | 0.2708 | 1.4478 | 0.7627 | 0.5103 | 0.0052 | 3.64 | 0.0000 |
| `dit630` | 50 | 1046.3 | 0.2935 | 0.2677 | 1.4290 | 0.7448 | 0.5153 | 0.0053 | 3.65 | 0.0000 |
| `dit630` | 100 | 2093.5 | 0.2938 | 0.2680 | 1.4279 | 0.7397 | 0.5315 | 0.0055 | 3.66 | 0.0000 |
| `old500` | 2 | 100.8 | 0.5998 | 0.5244 | 13.6573 | 8.3435 | 14.5301 | 0.0521 | 8.36 | 0.0000 |
| `old500` | 4 | 199.5 | 0.5182 | 0.4417 | 7.2186 | 3.3715 | 7.1110 | 0.0446 | 5.99 | 0.0000 |
| `old500` | 8 | 397.0 | 0.4243 | 0.3559 | 4.2734 | 2.0181 | 4.0325 | 0.0228 | 4.08 | 0.0000 |
| `old500` | 12 | 595.9 | 0.3750 | 0.3227 | 3.1289 | 1.5791 | 2.6362 | 0.0192 | 3.72 | 0.0000 |
| `old500` | 16 | 805.5 | 0.3529 | 0.3085 | 2.7524 | 1.3966 | 2.1049 | 0.0183 | 3.62 | 0.0000 |
| `old500` | 25 | 1278.0 | 0.3362 | 0.2965 | 2.6439 | 1.4023 | 1.9231 | 0.0180 | 3.56 | 0.0000 |
| `old500` | 50 | 2530.9 | 0.3320 | 0.2926 | 2.5311 | 1.3034 | 1.9234 | 0.0187 | 3.60 | 0.0000 |
| `old500` | 100 | 5065.9 | 0.3313 | 0.2913 | 2.5101 | 1.2670 | 1.9235 | 0.0192 | 3.63 | 0.0000 |
| `selfsup` | 1 | 56.3 | 0.3460 | 0.3296 | 1.1881 | 0.8153 | 0.5689 | 0.0025 | 3.23 | 0.4115 |
| `unet630` | 2 | 101.7 | 0.5226 | 0.4235 | 10.1338 | 4.0850 | 11.6816 | 0.0385 | 5.81 | 0.0000 |
| `unet630` | 4 | 203.4 | 0.4498 | 0.3765 | 6.0094 | 2.3671 | 5.2998 | 0.0181 | 4.34 | 0.0000 |
| `unet630` | 8 | 403.6 | 0.3668 | 0.3133 | 2.9853 | 1.4378 | 1.9792 | 0.0084 | 3.82 | 0.0000 |
| `unet630` | 12 | 604.3 | 0.3361 | 0.2925 | 2.1573 | 1.0666 | 1.1816 | 0.0065 | 3.74 | 0.0000 |
| `unet630` | 16 | 814.3 | 0.3233 | 0.2857 | 1.9071 | 0.9434 | 0.9732 | 0.0057 | 3.68 | 0.0000 |
| `unet630` | 25 | 1246.4 | 0.3166 | 0.2824 | 1.7431 | 0.7870 | 0.9044 | 0.0054 | 3.65 | 0.0000 |
| `unet630` | 50 | 2499.4 | 0.3158 | 0.2817 | 1.7445 | 0.7935 | 0.9303 | 0.0055 | 3.67 | 0.0000 |
| `unet630` | 100 | 5062.2 | 0.3171 | 0.2824 | 1.7556 | 0.8029 | 0.9600 | 0.0058 | 3.69 | 0.0000 |

---

## Phase 1.1 & 1.2 — Within-Shape Metric Ranking, Selection Regret & 3-Solver Init-Sensitivity

# Phase 1.1 & 1.2: Within-Shape Metric Integrity & 3-Solver Init-Sensitivity

**Configuration:** `n_shapes=25, n_cand=20, cfm_steps=16, unet=old500, walk_len=6.1, arclen_weights(tsvec/adam)=True (sun=native LQR), beta=(tsvec:1.0, adam:100.0), iters={'tsvec': 150, 'adam': 300, 'sun': 300}, ref_iters=250, device=cuda`  
**Note:** Raw `selfsup` curves ignore `start` (`start_cond=False`); solver-refined curves enforce `start`.

## 1.1 Within-Shape Metric Ranking & Selection Regret (`E_param` vs. `E_arclen`)

| Source | N Shapes | N Cand | Mean Within-Shape rho | 95% CI (rho) | Selection Regret (E_arc) | 95% CI (Regret) | Median Rel Gap | Median E_arc/E_par | Mean E_param | Mean E_arclen |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| `raw:dit630` | 25 | 20 | 0.2156 | [0.113, 0.312] | 0.5970 | [0.394, 0.841] | 0.4949 | 1.917 | 0.6203 | 1.5230 |
| `raw:linear` | 25 | 20 | 0.9901 | [0.987, 0.993] | 0.0182 | [0.002, 0.043] | 0.0159 | 0.990 | 22.8546 | 22.7086 |
| `raw:linear_L35` | 25 | 20 | 0.9978 | [0.997, 0.999] | 0.0000 | [0.000, 0.000] | 0.0087 | 1.002 | 32.2643 | 32.3817 |
| `raw:old500` | 25 | 20 | 0.2522 | [0.128, 0.372] | 1.1708 | [0.680, 1.754] | 0.4009 | 1.232 | 2.0971 | 2.6891 |
| `raw:random_walk` | 25 | 20 | 0.9980 | [0.997, 0.999] | 0.0070 | [0.000, 0.021] | 0.0109 | 1.000 | 35.4208 | 35.3884 |
| `raw:selfsup` | 25 | 20 | 0.0316 | [-0.084, 0.137] | 0.4623 | [0.317, 0.689] | 0.5823 | 2.196 | 0.5637 | 1.1714 |
| `solver:adam:dit630` | 25 | 20 | 0.1901 | [0.094, 0.293] | 0.0230 | [0.015, 0.032] | 10.4107 | 0.088 | 1.1707 | 0.1175 |
| `solver:adam:linear` | 25 | 20 | 0.4746 | [0.373, 0.566] | 0.1186 | [0.081, 0.159] | 4.6183 | 0.178 | 3.4974 | 0.7655 |
| `solver:adam:linear_L35` | 25 | 20 | 0.5414 | [0.482, 0.593] | 0.1052 | [0.057, 0.166] | 5.7556 | 0.148 | 6.4922 | 0.8274 |
| `solver:adam:old500` | 25 | 20 | 0.1029 | [-0.002, 0.207] | 0.0302 | [0.021, 0.040] | 10.4013 | 0.088 | 1.5855 | 0.1472 |
| `solver:adam:random_walk` | 25 | 20 | 0.3997 | [0.328, 0.473] | 0.1399 | [0.088, 0.198] | 5.8326 | 0.149 | 5.1257 | 0.6771 |
| `solver:adam:selfsup` | 25 | 20 | 0.0757 | [-0.027, 0.171] | 0.0148 | [0.008, 0.022] | 11.2006 | 0.082 | 1.4051 | 0.1343 |
| `solver:sun:dit630` | 25 | 20 | 0.2280 | [0.148, 0.311] | 0.5685 | [0.339, 0.856] | 0.5957 | 2.080 | 0.5616 | 1.3039 |
| `solver:sun:linear` | 25 | 20 | 0.8435 | [0.814, 0.868] | 0.6754 | [0.396, 1.012] | 0.2816 | 0.975 | 9.6378 | 9.2692 |
| `solver:sun:linear_L35` | 25 | 20 | 0.8878 | [0.845, 0.925] | 0.2231 | [0.090, 0.393] | 0.2472 | 0.885 | 13.9445 | 12.7768 |
| `solver:sun:old500` | 25 | 20 | 0.1534 | [0.048, 0.272] | 0.9198 | [0.581, 1.278] | 0.5637 | 1.849 | 1.0760 | 1.7275 |
| `solver:sun:random_walk` | 25 | 20 | 0.9077 | [0.880, 0.930] | 0.5093 | [0.214, 0.854] | 0.2137 | 0.867 | 15.3090 | 13.7547 |
| `solver:sun:selfsup` | 25 | 20 | 0.1371 | [0.020, 0.272] | 1.0239 | [0.660, 1.395] | 0.7775 | 4.498 | 0.6497 | 3.0656 |
| `solver:tsvec:dit630` | 25 | 20 | 0.2565 | [0.158, 0.361] | 0.3050 | [0.217, 0.406] | 3.3690 | 0.229 | 4.6964 | 1.0157 |
| `solver:tsvec:linear` | 25 | 20 | 0.3891 | [0.301, 0.473] | 0.8896 | [0.513, 1.274] | 2.7968 | 0.263 | 10.8375 | 2.5488 |
| `solver:tsvec:linear_L35` | 25 | 20 | 0.3453 | [0.230, 0.454] | 0.9746 | [0.710, 1.291] | 3.5693 | 0.219 | 16.0620 | 2.9583 |
| `solver:tsvec:old500` | 25 | 20 | 0.3269 | [0.233, 0.419] | 0.4283 | [0.302, 0.573] | 3.2404 | 0.236 | 4.5400 | 1.0967 |
| `solver:tsvec:random_walk` | 25 | 20 | 0.3427 | [0.235, 0.450] | 0.9609 | [0.658, 1.330] | 3.0615 | 0.246 | 14.4538 | 3.0710 |
| `solver:tsvec:selfsup` | 25 | 20 | 0.3925 | [0.290, 0.488] | 0.2558 | [0.151, 0.383] | 3.5992 | 0.219 | 3.6592 | 0.7844 |

## 1.2 Static Init-Sensitivity Across Solvers (Final `E_arclen` & `E_param`, Independent Ref `tsvec@250` at `walk_len=6.1`)

| Solver | arclen | Method | E_arc Mean | Med | p90 | Max | E_par Mean | Mean>2xRefBest | Best>2xRefBest | Hellinger | Init Len (raw/proj) | Final Len | OOD Frac | Init ms | Solver ms | Total ms |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `tsvec` | `True` | `random_walk` | 3.0710 | 2.8741 | 4.1782 | 5.4551 | 14.4537 | 72.0% | 12.0% | 0.4179 | 3.95 / 3.63 | 5.83 | 0.0000 | 21.0 | 510.4 | 531.5 |
| `tsvec` | `True` | `linear` | 2.5488 | 2.5374 | 3.6426 | 5.3244 | 10.8375 | 60.0% | 12.0% | 0.4142 | 5.98 / 5.59 | 5.96 | 0.0000 | 6.1 | 497.7 | 503.8 |
| `tsvec` | `True` | `linear_L35` | 2.9583 | 3.0202 | 3.8715 | 4.4341 | 16.0620 | 72.0% | 8.0% | 0.4194 | 3.46 / 3.33 | 5.86 | 0.0000 | 5.7 | 529.1 | 534.8 |
| `tsvec` | `True` | `dit630` | 1.0157 | 0.9290 | 1.4514 | 3.0200 | 4.6964 | 8.0% | 0.0% | 0.3587 | 3.67 / 3.67 | 4.66 | 0.0000 | 416.8 | 535.5 | 952.3 |
| `tsvec` | `True` | `old500` | 1.0967 | 0.9059 | 2.1125 | 2.7889 | 4.5400 | 4.0% | 0.0% | 0.3627 | 3.63 / 3.63 | 5.03 | 0.0000 | 1015.2 | 514.8 | 1530.0 |
| `tsvec` | `True` | `selfsup` | 0.7844 | 0.7558 | 1.0572 | 1.7043 | 3.6592 | 0.0% | 0.0% | 0.3547 | 3.24 / 3.48 | 4.59 | 0.0000 | 34.3 | 517.4 | 551.7 |
| `adam` | `True` | `random_walk` | 0.6771 | 0.6539 | 1.0384 | 1.1420 | 5.1257 | 0.0% | 0.0% | 0.3678 | 3.95 / 3.63 | 3.73 | 0.0000 | 21.0 | 835.8 | 856.9 |
| `adam` | `True` | `linear` | 0.7655 | 0.6932 | 1.3477 | 2.8269 | 3.4974 | 0.0% | 0.0% | 0.3613 | 5.98 / 5.59 | 4.63 | 0.0000 | 6.1 | 855.0 | 861.1 |
| `adam` | `True` | `linear_L35` | 0.8274 | 0.8425 | 1.4822 | 1.5778 | 6.4922 | 4.0% | 0.0% | 0.3757 | 3.46 / 3.33 | 3.36 | 0.0000 | 5.7 | 835.1 | 840.8 |
| `adam` | `True` | `dit630` | 0.1175 | 0.0959 | 0.2200 | 0.3441 | 1.1707 | 0.0% | 0.0% | 0.2822 | 3.67 / 3.67 | 3.94 | 0.0000 | 416.8 | 858.9 | 1275.6 |
| `adam` | `True` | `old500` | 0.1472 | 0.1334 | 0.2501 | 0.3495 | 1.5855 | 0.0% | 0.0% | 0.2845 | 3.63 / 3.63 | 4.02 | 0.0000 | 1015.2 | 837.1 | 1852.3 |
| `adam` | `True` | `selfsup` | 0.1343 | 0.1184 | 0.2519 | 0.4005 | 1.4051 | 0.0% | 0.0% | 0.2898 | 3.24 / 3.48 | 3.96 | 0.0000 | 34.3 | 863.7 | 898.0 |
| `sun` | `False` | `random_walk` | 13.7547 | 12.8480 | 19.4144 | 25.8739 | 15.3090 | 100.0% | 36.0% | 0.3978 | 3.95 / 3.63 | 3.63 | 0.0015 | 21.0 | 13235.2 | 13256.2 |
| `sun` | `False` | `linear` | 9.2692 | 7.9947 | 16.6886 | 21.2069 | 9.6378 | 96.0% | 20.0% | 0.3566 | 5.98 / 5.59 | 4.36 | 0.0009 | 6.1 | 13015.0 | 13021.1 |
| `sun` | `False` | `linear_L35` | 12.7768 | 11.5522 | 19.2509 | 25.5223 | 13.9445 | 100.0% | 24.0% | 0.3939 | 3.46 / 3.33 | 3.29 | 0.0009 | 5.7 | 13130.3 | 13135.9 |
| `sun` | `False` | `dit630` | 1.3039 | 0.9342 | 2.4197 | 4.8724 | 0.5616 | 16.0% | 4.0% | 0.2759 | 3.67 / 3.67 | 3.86 | 0.0003 | 416.8 | 13405.6 | 13822.4 |
| `sun` | `False` | `old500` | 1.7275 | 1.4467 | 3.0836 | 4.3793 | 1.0760 | 24.0% | 0.0% | 0.2921 | 3.63 / 3.63 | 4.12 | 0.0008 | 1015.2 | 13688.0 | 14703.2 |
| `sun` | `False` | `selfsup` | 3.0656 | 2.5454 | 5.8093 | 8.0735 | 0.6497 | 48.0% | 32.0% | 0.3061 | 3.24 / 3.48 | 4.14 | 0.0042 | 34.3 | 13212.7 | 13247.0 |

---

## Phase 1.2b — Controlled `arclen_weights` On vs Off Ablation (Identical Initializations)

Init-curve hash parity across matched `(shape, solver, method)` rows: `300/300` identical.

| Solver | Method | N | E_arclen (arclen=True) | E_arclen (arclen=False) | Delta E_arc | E_param (arclen=True) | E_param (arclen=False) |
|---|---|---:|---:|---:|---:|---:|---:|
| `adam` | `dit630` | 25 | 0.1175 | 1.0894 | -0.9719 | 1.1707 | 0.0657 |
| `adam` | `linear` | 25 | 0.7655 | 1.7180 | -0.9525 | 3.4974 | 0.8961 |
| `adam` | `linear_L35` | 25 | 0.8274 | 2.0318 | -1.2043 | 6.4922 | 0.9645 |
| `adam` | `old500` | 25 | 0.1472 | 1.1425 | -0.9953 | 1.5855 | 0.1145 |
| `adam` | `random_walk` | 25 | 0.6771 | 1.6608 | -0.9838 | 5.1257 | 0.6529 |
| `adam` | `selfsup` | 25 | 0.1343 | 0.9475 | -0.8132 | 1.4051 | 0.0709 |
| `tsvec` | `dit630` | 25 | 1.0157 | 1.3341 | -0.3184 | 4.6964 | 0.4239 |
| `tsvec` | `linear` | 25 | 2.5488 | 1.7168 | +0.8320 | 10.8375 | 0.8180 |
| `tsvec` | `linear_L35` | 25 | 2.9583 | 1.7506 | +1.2077 | 16.0620 | 0.6957 |
| `tsvec` | `old500` | 25 | 1.0967 | 1.4513 | -0.3546 | 4.5400 | 0.4368 |
| `tsvec` | `random_walk` | 25 | 3.0710 | 1.7392 | +1.3317 | 14.4537 | 0.7257 |
| `tsvec` | `selfsup` | 25 | 0.7844 | 1.5186 | -0.7342 | 3.6592 | 0.5672 |

---

## Phase 1.2c — TSVEC Convergence Trace Diagnostic (Best Iteration vs Final Iteration)

Fixed-step `tsvec(arclen, beta=1)` reaches its lowest mean `E_arclen` for learned priors at iteration 20-40 before SVGD repulsion causes gradual upward drift through iteration 150:

| Method | Init E_arc (iter 0) | Min Mean E_arc | Best Iter | Final E_arc (max iter) | Drift (Final - Min) |
|---|---:|---:|---:|---:|---:|
| `dit630` | 1.5230 | 0.4759 | 20 | 1.0157 (it=150) | +0.5398 |
| `linear` | 21.8761 | 2.4477 | 100 | 2.5488 (it=150) | +0.1011 |
| `linear_L35` | 31.5678 | 2.9583 | 150 | 2.9583 (it=150) | +0.0000 |
| `old500` | 2.6891 | 0.7010 | 40 | 1.0967 (it=150) | +0.3957 |
| `random_walk` | 33.8997 | 3.0710 | 150 | 3.0710 (it=150) | +0.0000 |
| `selfsup` | 1.5815 | 0.4620 | 40 | 0.7844 (it=150) | +0.3225 |

---

## Phase 1.3 — Closed 2D Obstacle Barriers (Strict Physical + Topological Check)

# Phase 1.3: Closed 2D Obstacle Barriers (n_iters=200, cfm_steps=16, arclen_weights=True, device=cuda)

**Strict feasibility criterion:** physical radius penetration `<= 1e-3` on 512 dense arc-length samples AND zero topological wall-segment crossings.  
**Initializer obstacle handling:** `linear` uses obstacle-reflecting `wo.ray_init_fn`; `dit630`/`unet` use guided ODE + polish; `selfsup` uses 250-step obstacle polish; `random_walk` has no obstacle preprocessing.  
**Note:** Sun FM-Stein is omitted here (`BatchedSunTorch` does not yet expose obstacle terms).

| Scenario | Solver | Method | Feasible Rate | Wall Cross Rate | E_arc (Feasible Mean) | E_arc (Feasible Best) | E_arc (All Mean) | Max Phys Pen | OOD Frac |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `narrow_gate` | `tsvec` | `random_walk` | 0.0% | 90.0% | N/A | N/A | 48.1101 | 0.0467 | 0.0000 |
| `narrow_gate` | `tsvec` | `linear` | 20.0% | 50.0% | 78.8082 | 10.7085 | 86.1976 | 0.0300 | 0.0000 |
| `narrow_gate` | `tsvec` | `linear_L35` | 95.0% | 0.0% | 91.9693 | 3.9887 | 92.2498 | 0.0022 | 0.0000 |
| `narrow_gate` | `tsvec` | `dit630` | 95.0% | 0.0% | 3.0896 | 1.9310 | 3.0682 | 0.0003 | 0.0000 |
| `narrow_gate` | `tsvec` | `old500` | 100.0% | 0.0% | 3.1661 | 2.2079 | 3.1661 | 0.0000 | 0.0000 |
| `narrow_gate` | `tsvec` | `selfsup` | 60.0% | 0.0% | 5.6079 | 4.8368 | 5.5197 | 0.0023 | 0.0000 |
| `narrow_gate` | `adam` | `random_walk` | 20.0% | 80.0% | 59.7259 | 24.8163 | 33.9318 | 0.0461 | 0.0000 |
| `narrow_gate` | `adam` | `linear` | 60.0% | 30.0% | 69.5155 | 3.2459 | 69.6653 | 0.0152 | 0.0000 |
| `narrow_gate` | `adam` | `linear_L35` | 90.0% | 0.0% | 70.7271 | 2.0782 | 72.4603 | 0.0043 | 0.0000 |
| `narrow_gate` | `adam` | `dit630` | 100.0% | 0.0% | 1.3705 | 1.0495 | 1.3705 | 0.0000 | 0.0000 |
| `narrow_gate` | `adam` | `old500` | 100.0% | 0.0% | 1.3741 | 0.8697 | 1.3741 | 0.0000 | 0.0000 |
| `narrow_gate` | `adam` | `selfsup` | 100.0% | 0.0% | 7.2232 | 6.4055 | 7.2232 | 0.0001 | 0.0000 |
| `u_trap` | `tsvec` | `random_walk` | 5.0% | 80.0% | 153.9933 | 153.9933 | 75.9792 | 0.0413 | 0.0000 |
| `u_trap` | `tsvec` | `linear` | 0.0% | 80.0% | N/A | N/A | 92.8861 | 0.0495 | 0.0000 |
| `u_trap` | `tsvec` | `linear_L35` | 90.0% | 5.0% | 59.4859 | 6.0830 | 73.5896 | 0.0037 | 0.0000 |
| `u_trap` | `tsvec` | `dit630` | 0.0% | 100.0% | N/A | N/A | 1.1168 | 0.0495 | 0.0000 |
| `u_trap` | `tsvec` | `old500` | 0.0% | 100.0% | N/A | N/A | 1.2730 | 0.0475 | 0.0000 |
| `u_trap` | `tsvec` | `selfsup` | 0.0% | 100.0% | N/A | N/A | 0.8483 | 0.0469 | 0.0000 |
| `u_trap` | `adam` | `random_walk` | 30.0% | 70.0% | 92.6969 | 14.9379 | 75.3157 | 0.0342 | 0.0000 |
| `u_trap` | `adam` | `linear` | 80.0% | 20.0% | 67.2484 | 7.9377 | 75.5844 | 0.0092 | 0.0000 |
| `u_trap` | `adam` | `linear_L35` | 95.0% | 5.0% | 67.8920 | 6.9752 | 66.7123 | 0.0022 | 0.0000 |
| `u_trap` | `adam` | `dit630` | 0.0% | 100.0% | N/A | N/A | 0.6539 | 0.0468 | 0.0000 |
| `u_trap` | `adam` | `old500` | 0.0% | 100.0% | N/A | N/A | 0.5883 | 0.0478 | 0.0000 |
| `u_trap` | `adam` | `selfsup` | 0.0% | 100.0% | N/A | N/A | 0.6924 | 0.0356 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `random_walk` | 10.0% | 85.0% | 30.0829 | 11.7122 | 25.7895 | 0.0482 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `linear` | 35.0% | 30.0% | 47.3097 | 12.5054 | 54.7900 | 0.0185 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `linear_L35` | 60.0% | 0.0% | 46.7375 | 10.3495 | 49.6404 | 0.0093 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `dit630` | 25.0% | 35.0% | 6.4707 | 5.3157 | 8.1849 | 0.0241 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `old500` | 5.0% | 65.0% | 7.3111 | 7.3111 | 6.7295 | 0.0422 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `selfsup` | 70.0% | 0.0% | 9.9819 | 5.5399 | 10.4200 | 0.0023 | 0.0000 |
| `diagonal_barrier` | `adam` | `random_walk` | 20.0% | 80.0% | 30.1647 | 8.0135 | 22.7103 | 0.0439 | 0.0000 |
| `diagonal_barrier` | `adam` | `linear` | 90.0% | 5.0% | 43.3912 | 6.6310 | 45.6721 | 0.0038 | 0.0000 |
| `diagonal_barrier` | `adam` | `linear_L35` | 100.0% | 0.0% | 43.3618 | 7.0550 | 43.3618 | 0.0000 | 0.0000 |
| `diagonal_barrier` | `adam` | `dit630` | 95.0% | 0.0% | 4.9304 | 2.5276 | 5.2180 | 0.0001 | 0.0000 |
| `diagonal_barrier` | `adam` | `old500` | 100.0% | 0.0% | 7.0876 | 2.4742 | 7.0876 | 0.0000 | 0.0000 |
| `diagonal_barrier` | `adam` | `selfsup` | 45.0% | 10.0% | 6.8699 | 5.0757 | 10.9914 | 0.0220 | 0.0000 |

---

## Phase 1.4 — Stratified Active-Sensing OOD Check with Per-Target Reference

# Phase 1.4: Stratified Active-Sensing `debt_density` OOD Check (n=25/round, cfm_steps=16, ref_iters=150, walk_len=6.1, device=cuda)

Each round's targets are randomly stratified across distinct shapes (`seed=42`) and scored against a per-target multi-start `tsvec(arclen)` reference on the same `(phi, start)`. Round-0 mean pairwise `phi` RMS difference: `0.0000` (near zero indicates GP-prior pseudo-replication). Gaps compare **like with like** (`best-of-k` vs `ref best-of-k`, with `mean` vs `ref mean` also logged in CSV) for both Hellinger and `E_arclen`. Note `selfsup` ignores `start` (`start_err > 0`).

| Model | Split | N | H_best | Ref H_best | H_best Gap (95% CI) | Ea_best | Ref Ea_best | Ea_best Gap (95% CI) | Start Err |
|---|---|---:|---:|---:|---|---:|---:|---|---:|
| `dit630` | `static_holdout` | 25 | 0.2784 | 0.3603 | -0.0819 [-0.100, -0.063] | 0.8637 | 1.2153 | -0.3516 [-0.73, +0.07] | 0.0000 |
| `dit630` | `as_round_0` | 25 | 0.2266 | 0.2822 | -0.0556 [-0.060, -0.051] | 0.5165 | 2.6509 | -2.1344 [-2.17, -2.10] | 0.0000 |
| `dit630` | `as_round_1` | 25 | 0.2857 | 0.3398 | -0.0540 [-0.064, -0.044] | 1.1017 | 1.6492 | -0.5475 [-0.78, -0.23] | 0.0000 |
| `dit630` | `as_round_2` | 25 | 0.3286 | 0.3750 | -0.0464 [-0.056, -0.036] | 1.3587 | 2.4791 | -1.1205 [-1.61, -0.65] | 0.0000 |
| `dit630` | `as_round_3` | 25 | 0.3448 | 0.3780 | -0.0332 [-0.040, -0.025] | 1.7267 | 1.7454 | -0.0188 [-0.39, +0.35] | 0.0000 |
| `dit630` | `as_round_4` | 25 | 0.3838 | 0.3874 | -0.0037 [-0.014, +0.006] | 2.3294 | 1.3440 | +0.9853 [+0.45, +1.57] | 0.0000 |
| `old500` | `static_holdout` | 25 | 0.3070 | 0.3603 | -0.0534 [-0.077, -0.028] | 1.2554 | 1.2153 | +0.0401 [-0.25, +0.32] | 0.0000 |
| `old500` | `as_round_0` | 25 | 0.2793 | 0.2822 | -0.0030 [-0.009, +0.003] | 0.8437 | 2.6509 | -1.8072 [-1.88, -1.73] | 0.0000 |
| `old500` | `as_round_1` | 25 | 0.3170 | 0.3398 | -0.0228 [-0.032, -0.014] | 1.6336 | 1.6492 | -0.0156 [-0.18, +0.15] | 0.0000 |
| `old500` | `as_round_2` | 25 | 0.3647 | 0.3750 | -0.0103 [-0.021, +0.001] | 1.7760 | 2.4791 | -0.7031 [-1.17, -0.20] | 0.0000 |
| `old500` | `as_round_3` | 25 | 0.3845 | 0.3780 | +0.0065 [-0.005, +0.019] | 2.6923 | 1.7454 | +0.9468 [+0.51, +1.43] | 0.0000 |
| `old500` | `as_round_4` | 25 | 0.4226 | 0.3874 | +0.0352 [+0.023, +0.046] | 3.2173 | 1.3440 | +1.8732 [+1.19, +2.69] | 0.0000 |
| `selfsup` | `static_holdout` | 25 | 0.3281 | 0.3603 | -0.0322 [-0.051, -0.015] | 0.8447 | 1.2153 | -0.3706 [-0.66, -0.07] | 0.4107 |
| `selfsup` | `as_round_0` | 25 | 0.2776 | 0.2822 | -0.0047 [-0.007, -0.003] | 0.9349 | 2.6509 | -1.7160 [-1.75, -1.68] | 0.5753 |
| `selfsup` | `as_round_1` | 25 | 0.3396 | 0.3398 | -0.0002 [-0.010, +0.010] | 1.5657 | 1.6492 | -0.0834 [-0.32, +0.16] | 0.8164 |
| `selfsup` | `as_round_2` | 25 | 0.3840 | 0.3750 | +0.0090 [-0.002, +0.020] | 1.7670 | 2.4791 | -0.7121 [-1.22, -0.27] | 0.5199 |
| `selfsup` | `as_round_3` | 25 | 0.4134 | 0.3780 | +0.0354 [+0.023, +0.048] | 1.8614 | 1.7454 | +0.1160 [-0.22, +0.45] | 0.5317 |
| `selfsup` | `as_round_4` | 25 | 0.4365 | 0.3874 | +0.0491 [+0.038, +0.060] | 2.2001 | 1.3440 | +0.8560 [+0.43, +1.31] | 0.5219 |

---

## Phase 2 — Multi-Solver Active-Sensing Holdout

# Phase 2 Active-Sensing Pilot (25 shapes x 1 vars, seg_budget_cap=4.0, walk_len=6.1, cfm_steps=16, unet=old500, arclen_tsvec_adam=True, select_arclen_all=True, sun=native_LQR)

Note: `seg_budget` caps per-round driven length; methods shorter than `seg_budget * n_rounds` are flagged below so unequal-distance rows are never misread as equal-distance wins.

| Kernel | Solver | Method | E_truth | belief_rmse | swept06 | Path Len | % of Cap | t_init (s) | t_refine (s) | t_mission (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ak` | `adam` | `dit630` | 4.744 | 0.0814 | 0.989 | 19.87 | 99.3% | 1.20 | 1.41 | 7.66 |
| `ak` | `adam` | `linear` | 5.138 | 0.0862 | 0.974 | 19.94 | 99.7% | 0.08 | 1.50 | 6.59 |
| `ak` | `adam` | `old500` | 5.607 | 0.0830 | 0.979 | 19.68 | 98.4% | 2.69 | 1.43 | 9.17 |
| `ak` | `adam` | `selfsup` | 4.555 | 0.0932 | 0.980 | 19.65 | 98.2% | 0.17 | 1.50 | 6.76 |
| `ak` | `baseline` | `lawn` | 18.940 | 0.0942 | 0.972 | 19.84 | 99.2% | 0.00 | 0.00 | 5.69 |
| `ak` | `sun` | `dit630` | 4.813 | 0.0758 | 0.992 | 19.64 | 98.2% | 1.20 | 6.77 | 13.09 |
| `ak` | `sun` | `linear` | 7.548 | 0.0835 | 0.982 | 19.91 | 99.6% | 0.08 | 6.92 | 12.16 |
| `ak` | `sun` | `old500` | 5.453 | 0.0795 | 0.989 | 19.65 | 98.2% | 2.68 | 6.74 | 14.57 |
| `ak` | `sun` | `selfsup` | 7.053 | 0.1039 | 0.966 | 19.71 | 98.6% | 0.17 | 6.86 | 12.19 |
| `ak` | `tsvec` | `dit630` | 4.376 | 0.0793 | 0.988 | 19.89 | 99.4% | 1.20 | 0.67 | 6.89 |
| `ak` | `tsvec` | `linear` | 4.482 | 0.0901 | 0.976 | 19.88 | 99.4% | 0.08 | 0.75 | 5.89 |
| `ak` | `tsvec` | `old500` | 5.691 | 0.0841 | 0.983 | 19.89 | 99.5% | 2.69 | 0.67 | 8.41 |
| `ak` | `tsvec` | `selfsup` | 3.953 | 0.1023 | 0.972 | 19.76 | 98.8% | 0.17 | 0.74 | 5.97 |
| `rbf` | `adam` | `dit630` | 7.447 | 0.1307 | 0.988 | 19.93 | 99.7% | 1.26 | 1.44 | 2.85 |
| `rbf` | `adam` | `linear` | 8.044 | 0.1479 | 0.974 | 19.95 | 99.8% | 0.09 | 1.59 | 1.85 |
| `rbf` | `adam` | `old500` | 9.505 | 0.1421 | 0.969 | 19.89 | 99.4% | 2.71 | 1.53 | 4.39 |
| `rbf` | `adam` | `selfsup` | 6.768 | 0.1607 | 0.979 | 19.96 | 99.8% | 0.17 | 1.57 | 1.90 |
| `rbf` | `baseline` | `lawn` | 18.940 | 0.1391 | 0.972 | 19.84 | 99.2% | 0.00 | 0.00 | 0.27 |
| `rbf` | `sun` | `dit630` | 8.617 | 0.1333 | 0.992 | 19.92 | 99.6% | 1.37 | 7.20 | 8.73 |
| `rbf` | `sun` | `linear` | 10.042 | 0.1370 | 0.982 | 19.95 | 99.8% | 0.11 | 7.54 | 8.11 |
| `rbf` | `sun` | `old500` | 9.319 | 0.1244 | 0.983 | 19.91 | 99.5% | 2.75 | 7.24 | 10.17 |
| `rbf` | `sun` | `selfsup` | 10.048 | 0.1638 | 0.965 | 19.92 | 99.6% | 0.36 | 7.29 | 7.98 |
| `rbf` | `tsvec` | `dit630` | 7.001 | 0.1346 | 0.984 | 19.92 | 99.6% | 1.31 | 0.74 | 2.22 |
| `rbf` | `tsvec` | `linear` | 7.465 | 0.1501 | 0.970 | 19.89 | 99.5% | 0.09 | 0.87 | 1.18 |
| `rbf` | `tsvec` | `old500` | 9.122 | 0.1398 | 0.970 | 19.91 | 99.6% | 2.71 | 0.74 | 3.66 |
| `rbf` | `tsvec` | `selfsup` | 6.217 | 0.1591 | 0.976 | 19.94 | 99.7% | 0.17 | 0.76 | 1.10 |

---

## Phase 2b — Paired Wilcoxon + Holm-Bonferroni Tests (`learned` vs `linear`, Co-Primary Metrics)

Each row pairs `(shape, variant)` strictly within the same `(kernel, solver)` cell; Holm-Bonferroni correction is applied **per learned model across all 18 `(kernel, solver, metric)` tests** (`alpha = 0.05`). Negative `Med Diff` favors the learned model for `E_truth` and `belief_rmse`; positive `Med Diff` favors the learned model for `swept06`.

| Kernel | Solver | Metric | Learned vs `linear` | N | Med Diff | Favors | p_raw | p_holm | Sig |
|---|---|---|---|---:|---:|:---:|---:|---:|:---:|
| `ak` | `adam` | `E_truth` | `dit630` | 25 | -0.501 | learned | 8.51e-02 | 4.26e-01 | no |
| `ak` | `adam` | `E_truth` | `old500` | 25 | +0.311 | linear | 4.83e-02 | 5.79e-01 | no |
| `ak` | `adam` | `E_truth` | `selfsup` | 25 | -0.824 | learned | 4.51e-02 | 5.90e-01 | no |
| `ak` | `adam` | `belief_rmse` | `dit630` | 25 | -0.0075 | learned | 1.01e-01 | 4.26e-01 | no |
| `ak` | `adam` | `belief_rmse` | `old500` | 25 | -0.0030 | learned | 1.23e-01 | 1.00e+00 | no |
| `ak` | `adam` | `belief_rmse` | `selfsup` | 25 | -0.0013 | learned | 6.92e-01 | 1.00e+00 | no |
| `ak` | `adam` | `swept06` | `dit630` | 25 | +0.0077 | learned | 7.47e-04 | 9.72e-03 | yes |
| `ak` | `adam` | `swept06` | `old500` | 25 | +0.0013 | learned | 2.04e-01 | 1.00e+00 | no |
| `ak` | `adam` | `swept06` | `selfsup` | 25 | +0.0011 | learned | 2.78e-01 | 1.00e+00 | no |
| `ak` | `sun` | `E_truth` | `dit630` | 25 | -2.305 | learned | 4.17e-06 | 7.51e-05 | yes |
| `ak` | `sun` | `E_truth` | `old500` | 25 | -1.059 | learned | 3.29e-04 | 5.27e-03 | yes |
| `ak` | `sun` | `E_truth` | `selfsup` | 25 | -0.520 | learned | 4.42e-01 | 1.00e+00 | no |
| `ak` | `sun` | `belief_rmse` | `dit630` | 25 | -0.0077 | learned | 3.18e-02 | 2.54e-01 | no |
| `ak` | `sun` | `belief_rmse` | `old500` | 25 | -0.0037 | learned | 6.93e-02 | 7.63e-01 | no |
| `ak` | `sun` | `belief_rmse` | `selfsup` | 25 | +0.0131 | linear | 1.87e-02 | 3.00e-01 | no |
| `ak` | `sun` | `swept06` | `dit630` | 25 | +0.0046 | learned | 3.76e-04 | 5.95e-03 | yes |
| `ak` | `sun` | `swept06` | `old500` | 25 | +0.0005 | learned | 2.06e-01 | 1.00e+00 | no |
| `ak` | `sun` | `swept06` | `selfsup` | 25 | -0.0027 | linear | 3.70e-02 | 5.55e-01 | no |
| `ak` | `tsvec` | `E_truth` | `dit630` | 25 | -0.121 | learned | 9.37e-01 | 1.00e+00 | no |
| `ak` | `tsvec` | `E_truth` | `old500` | 25 | +0.814 | linear | 2.17e-04 | 3.69e-03 | yes |
| `ak` | `tsvec` | `E_truth` | `selfsup` | 25 | -0.317 | learned | 2.10e-01 | 1.00e+00 | no |
| `ak` | `tsvec` | `belief_rmse` | `dit630` | 25 | -0.0106 | learned | 1.26e-04 | 2.14e-03 | yes |
| `ak` | `tsvec` | `belief_rmse` | `old500` | 25 | -0.0053 | learned | 2.19e-02 | 2.85e-01 | no |
| `ak` | `tsvec` | `belief_rmse` | `selfsup` | 25 | +0.0119 | linear | 4.22e-02 | 5.90e-01 | no |
| `ak` | `tsvec` | `swept06` | `dit630` | 25 | +0.0072 | learned | 3.72e-04 | 5.95e-03 | yes |
| `ak` | `tsvec` | `swept06` | `old500` | 25 | +0.0031 | learned | 9.26e-02 | 9.26e-01 | no |
| `ak` | `tsvec` | `swept06` | `selfsup` | 25 | +0.0023 | learned | 9.77e-01 | 1.00e+00 | no |
| `rbf` | `adam` | `E_truth` | `dit630` | 25 | -0.704 | learned | 3.42e-02 | 2.54e-01 | no |
| `rbf` | `adam` | `E_truth` | `old500` | 25 | +1.734 | linear | 4.30e-04 | 6.45e-03 | yes |
| `rbf` | `adam` | `E_truth` | `selfsup` | 25 | -1.487 | learned | 8.07e-03 | 1.37e-01 | no |
| `rbf` | `adam` | `belief_rmse` | `dit630` | 25 | -0.0044 | learned | 1.85e-02 | 1.67e-01 | no |
| `rbf` | `adam` | `belief_rmse` | `old500` | 25 | -0.0030 | learned | 3.67e-01 | 1.00e+00 | no |
| `rbf` | `adam` | `belief_rmse` | `selfsup` | 25 | +0.0120 | linear | 6.67e-02 | 7.34e-01 | no |
| `rbf` | `adam` | `swept06` | `dit630` | 25 | +0.0079 | learned | 1.88e-03 | 2.26e-02 | yes |
| `rbf` | `adam` | `swept06` | `old500` | 25 | -0.0001 | linear | 6.68e-01 | 1.00e+00 | no |
| `rbf` | `adam` | `swept06` | `selfsup` | 25 | +0.0071 | learned | 2.01e-01 | 1.00e+00 | no |
| `rbf` | `sun` | `E_truth` | `dit630` | 25 | -1.467 | learned | 2.03e-03 | 2.26e-02 | yes |
| `rbf` | `sun` | `E_truth` | `old500` | 25 | -1.048 | learned | 3.00e-01 | 1.00e+00 | no |
| `rbf` | `sun` | `E_truth` | `selfsup` | 25 | -0.580 | learned | 8.53e-01 | 1.00e+00 | no |
| `rbf` | `sun` | `belief_rmse` | `dit630` | 25 | -0.0010 | learned | 5.96e-01 | 1.00e+00 | no |
| `rbf` | `sun` | `belief_rmse` | `old500` | 25 | -0.0083 | learned | 1.73e-02 | 2.42e-01 | no |
| `rbf` | `sun` | `belief_rmse` | `selfsup` | 25 | +0.0191 | linear | 3.09e-03 | 5.56e-02 | no |
| `rbf` | `sun` | `swept06` | `dit630` | 25 | +0.0097 | learned | 2.26e-03 | 2.26e-02 | yes |
| `rbf` | `sun` | `swept06` | `old500` | 25 | +0.0004 | learned | 7.91e-01 | 1.00e+00 | no |
| `rbf` | `sun` | `swept06` | `selfsup` | 25 | -0.0073 | linear | 1.01e-01 | 9.06e-01 | no |
| `rbf` | `tsvec` | `E_truth` | `dit630` | 25 | -0.626 | learned | 2.10e-01 | 6.30e-01 | no |
| `rbf` | `tsvec` | `E_truth` | `old500` | 25 | +1.811 | linear | 1.40e-04 | 2.52e-03 | yes |
| `rbf` | `tsvec` | `E_truth` | `selfsup` | 25 | -0.912 | learned | 5.16e-02 | 6.19e-01 | no |
| `rbf` | `tsvec` | `belief_rmse` | `dit630` | 25 | -0.0086 | learned | 5.51e-02 | 3.30e-01 | no |
| `rbf` | `tsvec` | `belief_rmse` | `old500` | 25 | -0.0034 | learned | 2.00e-01 | 1.00e+00 | no |
| `rbf` | `tsvec` | `belief_rmse` | `selfsup` | 25 | +0.0086 | linear | 8.03e-02 | 8.03e-01 | no |
| `rbf` | `tsvec` | `swept06` | `dit630` | 25 | +0.0102 | learned | 5.45e-04 | 7.63e-03 | yes |
| `rbf` | `tsvec` | `swept06` | `old500` | 25 | +0.0008 | learned | 5.42e-01 | 1.00e+00 | no |
| `rbf` | `tsvec` | `swept06` | `selfsup` | 25 | +0.0040 | learned | 1.41e-01 | 1.00e+00 | no |

---

