# [SUPERSEDED BY LOCAL GPU RUNS] Phase 0–2 CPU Smoke Verification Report (`v2`)

**Scope & Caveats:**
- **Status:** Superseded for quantitative claims by the 25-shape local RTX 2070 SUPER GPU runs (`results/phase01_local_gpu_report.md`). Kept strictly as a small-scale (`n=6` static, `n=12/round` OOD, `n=1` Phase 2) CPU verification artifact.
- All headline bullets below are derived directly from the CSV files (zero hardcoded claims).

## Data-Derived Summary
0. **Phase 0.2 latency snapshot:** `dit630@16`: 2919.8 ms (H=0.2667), `selfsup@1`: 227.1 ms (H=0.2804), `unet630@16`: 6107.7 ms (H=0.2908).
1. **Metric ranking disagreement (`E_param` vs `E_arclen`):** Within-shape Spearman rho on raw candidates is low for learned priors (`dit630` 0.289, `old500` 0.329, `selfsup` 0.158) versus high for wide-spread baselines (`linear` 0.988, `random_walk` 0.994). This shows the two metrics disagree on candidate ranking; proving whether arc-length weighting improves downstream outcomes requires a dedicated selection-regret / `arclen_weights` on-off ablation.
2. **Static 3-solver init-sensitivity (`n=6` shapes, per-iteration `E_arclen` against best non-learned baseline per solver):** `adam`: `dit630` 0.112 (12.3x vs `random_walk` 1.379, mean>2xRef=0%); `old500` 0.169 (8.1x vs `random_walk` 1.379, mean>2xRef=0%); `selfsup` 0.145 (9.5x vs `random_walk` 1.379, mean>2xRef=0%) | `sun`: `dit630` 0.856 (14.2x vs `linear` 12.203, mean>2xRef=0%); `old500` 1.829 (6.7x vs `linear` 12.203, mean>2xRef=0%); `selfsup` 3.187 (3.8x vs `linear` 12.203, mean>2xRef=33%) | `tsvec`: `dit630` 0.418 (5.3x vs `linear` 2.204, mean>2xRef=0%); `old500` 0.618 (3.6x vs `linear` 2.204, mean>2xRef=0%); `selfsup` 0.366 (6.0x vs `linear` 2.204, mean>2xRef=0%).
3. **Closed 2D obstacle barriers (strict physical radius `<=1e-3` + zero wall crossings):** `narrow_gate` learned feas `60%-100%` vs baselines `0%-60%`; `diagonal_barrier` learned feas `0%-100%` vs baselines `20%-90%`; `u_trap` learned feas `0%-0%` vs baselines `0%-60%`. On `u_trap`, all learned priors cross the wall (`0%` feasible), reflecting the lack of global obstacle conditioning plus pointwise penalty refinement.
4. **Stratified active-sensing OOD (`as_round_4`, legacy mean-vs-min ref (re-run current code for best-vs-best parity)):** `dit630` H_gap `+0.0220`, E_arc_gap `+1.95`; `old500` H_gap `+0.0707`, E_arc_gap `+3.97`; `selfsup` H_gap `+0.0660`, E_arc_gap `+1.11`. Both Hellinger and `E_arclen` gaps must be read together; `E_arclen` gap rises in later rounds even where Hellinger gap looks small.
5. **Phase 2 active-sensing pilot (`n=1` shapes):** executed `86.7%-99.6%` of cap; `rbf/adam` best=`linear` (6.11 vs `linear` 6.11); `rbf/sun` best=`dit630` (9.26 vs `linear` 19.97); `rbf/tsvec` best=`linear` (5.49 vs `linear` 5.49). Outcomes vary by solver (strong learned gains on `sun`, mixed/no consistent `E_truth` lead over `linear` under `tsvec`).

---

## Phase 0.2 — Few-Step ODE Sweep

# Phase 0.2: Few-Step ODE Sweep (6 shapes x 6 candidates, device=cpu)

| Model | Steps | Wall (ms) | Hellinger | Best Hellinger | E_arclen | Best E_arclen | E_param | Smooth | Length | Start Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dit630` | 2 | 360.1 | 0.5328 | 0.4606 | 11.2524 | 6.1720 | 12.6025 | 0.0339 | 5.62 | 0.0000 |
| `dit630` | 4 | 714.1 | 0.4414 | 0.3642 | 4.9385 | 2.0878 | 4.8628 | 0.0144 | 3.94 | 0.0000 |
| `dit630` | 8 | 1467.1 | 0.3212 | 0.2798 | 1.6111 | 0.9468 | 1.3188 | 0.0065 | 3.55 | 0.0000 |
| `dit630` | 12 | 2173.1 | 0.2801 | 0.2555 | 1.0608 | 0.5972 | 0.7511 | 0.0051 | 3.52 | 0.0000 |
| `dit630` | 16 | 2919.8 | 0.2667 | 0.2389 | 1.0174 | 0.5268 | 0.5613 | 0.0045 | 3.47 | 0.0000 |
| `dit630` | 25 | 4796.6 | 0.2555 | 0.2356 | 0.7697 | 0.4428 | 0.4448 | 0.0042 | 3.42 | 0.0000 |
| `dit630` | 50 | 11320.8 | 0.2535 | 0.2397 | 0.7937 | 0.4072 | 0.4287 | 0.0044 | 3.41 | 0.0000 |
| `selfsup` | 1 | 227.1 | 0.2804 | 0.2657 | 0.7001 | 0.5067 | 0.3166 | 0.0022 | 3.07 | 0.4580 |
| `unet630` | 2 | 998.5 | 0.4948 | 0.4060 | 9.9002 | 5.4920 | 10.2797 | 0.0291 | 5.00 | 0.0000 |
| `unet630` | 4 | 1685.3 | 0.4065 | 0.3470 | 4.5989 | 1.9408 | 4.2760 | 0.0170 | 4.03 | 0.0000 |
| `unet630` | 8 | 3275.2 | 0.3143 | 0.2844 | 1.7747 | 0.9772 | 1.7557 | 0.0065 | 3.64 | 0.0000 |
| `unet630` | 12 | 4838.3 | 0.2964 | 0.2570 | 1.4677 | 0.8214 | 1.1516 | 0.0055 | 3.59 | 0.0000 |
| `unet630` | 16 | 6107.7 | 0.2908 | 0.2647 | 1.3589 | 0.6908 | 0.9069 | 0.0047 | 3.44 | 0.0000 |
| `unet630` | 25 | 9574.1 | 0.2720 | 0.2466 | 1.3059 | 0.6658 | 0.8303 | 0.0045 | 3.49 | 0.0000 |
| `unet630` | 50 | 20376.7 | 0.2727 | 0.2459 | 1.0451 | 0.4535 | 0.7730 | 0.0046 | 3.49 | 0.0000 |

---

## Phase 1.1 & 1.2 — Within-Shape Metric Disagreement & 3-Solver Init-Sensitivity

# Phase 1.1 & 1.2: Within-Shape Metric Integrity & 3-Solver Init-Sensitivity

**Configuration:** `n_shapes=6, n_cand=10, cfm_steps=16, unet=old500, walk_len=6.1, arclen_weights(tsvec/adam)=True (sun=native LQR), beta=(tsvec:1.0, adam:100.0), iters={'tsvec': 80, 'adam': 150, 'sun': 120}, device=cpu`  
**Note:** Raw `selfsup` curves ignore `start` (`start_cond=False`); solver-refined curves enforce `start`.

## 1.1 Within-Shape Spearman Rank Correlation (`E_param` vs. `E_arclen`)

| Source | N Shapes | N Cand | Mean Within-Shape rho | 95% Bootstrap CI | Median Rel Gap | Median E_arc/E_par | Mean E_param | Mean E_arclen |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `raw:dit630` | 6 | 10 | 0.2889 | [0.052, 0.515] | 0.5042 | 1.584 | 0.5767 | 0.9806 |
| `raw:linear` | 6 | 10 | 0.9879 | [0.976, 0.998] | 0.0151 | 1.003 | 23.3103 | 23.1932 |
| `raw:old500` | 6 | 10 | 0.3293 | [-0.032, 0.596] | 0.4279 | 1.375 | 1.8521 | 2.1334 |
| `raw:random_walk` | 6 | 10 | 0.9939 | [0.990, 0.998] | 0.0092 | 1.005 | 31.4488 | 31.4763 |
| `raw:selfsup` | 6 | 10 | 0.1576 | [-0.083, 0.394] | 0.7505 | 3.401 | 0.3273 | 0.7683 |
| `solver:adam:dit630` | 6 | 10 | 0.0101 | [-0.281, 0.263] | 8.8465 | 0.104 | 0.9669 | 0.1122 |
| `solver:adam:linear` | 6 | 10 | 0.5960 | [0.451, 0.753] | 2.2007 | 0.326 | 5.1159 | 3.1100 |
| `solver:adam:old500` | 6 | 10 | 0.1313 | [-0.147, 0.406] | 9.2804 | 0.099 | 1.7071 | 0.1695 |
| `solver:adam:random_walk` | 6 | 10 | 0.4323 | [0.263, 0.582] | 3.0031 | 0.254 | 5.4223 | 1.3792 |
| `solver:adam:selfsup` | 6 | 10 | 0.2384 | [0.052, 0.440] | 14.1916 | 0.074 | 1.8396 | 0.1448 |
| `solver:sun:dit630` | 6 | 10 | 0.2222 | [-0.079, 0.509] | 0.6277 | 1.967 | 0.5740 | 0.8564 |
| `solver:sun:linear` | 6 | 10 | 0.8808 | [0.834, 0.925] | 0.2642 | 0.823 | 14.2732 | 12.2031 |
| `solver:sun:old500` | 6 | 10 | 0.3030 | [0.030, 0.547] | 0.5880 | 1.860 | 1.1937 | 1.8289 |
| `solver:sun:random_walk` | 6 | 10 | 0.9111 | [0.834, 0.960] | 0.1867 | 0.962 | 22.0945 | 20.4889 |
| `solver:sun:selfsup` | 6 | 10 | -0.1596 | [-0.337, -0.026] | 0.8303 | 6.042 | 0.3866 | 3.1872 |
| `solver:tsvec:dit630` | 6 | 10 | 0.1293 | [-0.156, 0.392] | 4.5369 | 0.182 | 2.6063 | 0.4181 |
| `solver:tsvec:linear` | 6 | 10 | 0.3838 | [0.186, 0.584] | 1.6732 | 0.429 | 7.7857 | 2.2035 |
| `solver:tsvec:old500` | 6 | 10 | -0.1232 | [-0.438, 0.239] | 4.3932 | 0.186 | 2.8144 | 0.6184 |
| `solver:tsvec:random_walk` | 6 | 10 | 0.4121 | [-0.014, 0.782] | 4.3658 | 0.188 | 15.7876 | 2.3901 |
| `solver:tsvec:selfsup` | 6 | 10 | 0.2384 | [0.006, 0.463] | 5.4955 | 0.156 | 2.6230 | 0.3664 |

## 1.2 Static Init-Sensitivity Across Solvers (Final `E_arclen` & `E_param`, Independent Ref `tsvec@200`)

| Solver | arclen | Method | E_arc Mean | Med | p90 | Max | E_par Mean | Fail (>2x Ref) | Hellinger | Init Len | Final Len | OOD Frac | Init ms | Solver ms | Total ms |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tsvec` | `True` | `random_walk` | 2.3901 | 2.4334 | 3.0025 | 3.0780 | 15.7876 | 16.7% | 0.3670 | 3.95 | 5.44 | 0.0000 | 13.6 | 1046.8 | 1060.4 |
| `tsvec` | `True` | `linear` | 2.2035 | 2.4092 | 3.3581 | 3.5149 | 7.7857 | 33.3% | 0.3654 | 5.98 | 5.66 | 0.0000 | 5.8 | 1017.4 | 1023.2 |
| `tsvec` | `True` | `dit630` | 0.4181 | 0.3135 | 0.6942 | 0.7601 | 2.6063 | 0.0% | 0.2830 | 3.43 | 3.98 | 0.0000 | 6058.9 | 1049.5 | 7108.3 |
| `tsvec` | `True` | `old500` | 0.6184 | 0.3922 | 1.1621 | 1.6122 | 2.8144 | 0.0% | 0.2945 | 3.51 | 4.52 | 0.0000 | 13049.4 | 994.4 | 14043.8 |
| `tsvec` | `True` | `selfsup` | 0.3664 | 0.3360 | 0.5124 | 0.6132 | 2.6230 | 0.0% | 0.2837 | 3.06 | 3.98 | 0.0000 | 472.7 | 971.4 | 1444.1 |
| `adam` | `True` | `random_walk` | 1.3792 | 1.2696 | 1.9996 | 2.4604 | 5.4223 | 0.0% | 0.3768 | 3.95 | 3.47 | 0.0000 | 13.6 | 1544.5 | 1558.1 |
| `adam` | `True` | `linear` | 3.1100 | 2.3198 | 5.5091 | 7.5222 | 5.1159 | 33.3% | 0.3780 | 5.98 | 4.42 | 0.0000 | 5.8 | 1552.7 | 1558.5 |
| `adam` | `True` | `dit630` | 0.1122 | 0.0739 | 0.1998 | 0.2165 | 0.9669 | 0.0% | 0.2466 | 3.43 | 3.61 | 0.0000 | 6058.9 | 1674.8 | 7733.7 |
| `adam` | `True` | `old500` | 0.1695 | 0.1498 | 0.2602 | 0.2680 | 1.7071 | 0.0% | 0.2565 | 3.51 | 3.77 | 0.0000 | 13049.4 | 1666.2 | 14715.6 |
| `adam` | `True` | `selfsup` | 0.1448 | 0.1085 | 0.2700 | 0.3197 | 1.8396 | 0.0% | 0.2526 | 3.06 | 3.71 | 0.0000 | 472.7 | 1697.6 | 2170.2 |
| `sun` | `False` | `random_walk` | 20.4889 | 21.6065 | 23.5253 | 23.8252 | 22.0945 | 100.0% | 0.4353 | 3.95 | 3.36 | 0.0035 | 13.6 | 3502.3 | 3515.9 |
| `sun` | `False` | `linear` | 12.2031 | 12.0407 | 16.5418 | 18.0044 | 14.2732 | 100.0% | 0.3631 | 5.98 | 4.05 | 0.0047 | 5.8 | 3560.8 | 3566.7 |
| `sun` | `False` | `dit630` | 0.8564 | 0.6309 | 1.4446 | 1.9346 | 0.5740 | 0.0% | 0.2503 | 3.43 | 3.57 | 0.0000 | 6058.9 | 3571.1 | 9630.0 |
| `sun` | `False` | `old500` | 1.8289 | 1.7773 | 2.3975 | 2.5728 | 1.1937 | 0.0% | 0.2815 | 3.51 | 3.99 | 0.0008 | 13049.4 | 3496.1 | 16545.5 |
| `sun` | `False` | `selfsup` | 3.1872 | 2.4246 | 6.1153 | 8.6801 | 0.3866 | 33.3% | 0.2840 | 3.06 | 3.99 | 0.0049 | 472.7 | 3581.0 | 4053.7 |

---

## Phase 1.3 — Closed 2D Obstacle Barriers (Strict Physical + Topological Check)

# Phase 1.3: Closed 2D Obstacle Barriers (n_iters=120, cfm_steps=16, arclen_weights=True, device=cpu)

**Strict feasibility criterion:** physical radius penetration `<= 1e-3` on 512 dense arc-length samples AND zero topological wall-segment crossings.  
**Initializer obstacle handling:** `linear` uses obstacle-reflecting `wo.ray_init_fn`; `dit630`/`unet` use guided ODE + polish; `selfsup` uses 250-step obstacle polish; `random_walk` has no obstacle preprocessing.  
**Note:** Sun FM-Stein is omitted here (`BatchedSunTorch` does not yet expose obstacle terms).

| Scenario | Solver | Method | Feasible Rate | Wall Cross Rate | E_arc (Feasible Mean) | E_arc (Feasible Best) | E_arc (All Mean) | Max Phys Pen | OOD Frac |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `narrow_gate` | `tsvec` | `random_walk` | 0.0% | 90.0% | N/A | N/A | 49.4227 | 0.0486 | 0.0000 |
| `narrow_gate` | `tsvec` | `linear` | 0.0% | 80.0% | N/A | N/A | 85.9718 | 0.0471 | 0.0000 |
| `narrow_gate` | `tsvec` | `dit630` | 60.0% | 0.0% | 2.5699 | 2.2383 | 3.8717 | 0.0066 | 0.0000 |
| `narrow_gate` | `tsvec` | `old500` | 90.0% | 0.0% | 3.0591 | 1.6386 | 3.3965 | 0.0001 | 0.0000 |
| `narrow_gate` | `tsvec` | `selfsup` | 70.0% | 0.0% | 8.3619 | 7.6302 | 8.1556 | 0.0035 | 0.0000 |
| `narrow_gate` | `adam` | `random_walk` | 10.0% | 90.0% | 115.2481 | 115.2481 | 43.2005 | 0.0460 | 0.0000 |
| `narrow_gate` | `adam` | `linear` | 60.0% | 40.0% | 86.7698 | 6.9906 | 76.8150 | 0.0185 | 0.0000 |
| `narrow_gate` | `adam` | `dit630` | 100.0% | 0.0% | 2.9789 | 1.5067 | 2.9789 | 0.0000 | 0.0000 |
| `narrow_gate` | `adam` | `old500` | 100.0% | 0.0% | 2.5452 | 1.8340 | 2.5452 | 0.0000 | 0.0000 |
| `narrow_gate` | `adam` | `selfsup` | 100.0% | 0.0% | 11.8689 | 10.6544 | 11.8689 | 0.0000 | 0.0000 |
| `u_trap` | `tsvec` | `random_walk` | 0.0% | 100.0% | N/A | N/A | 74.8687 | 0.0454 | 0.0000 |
| `u_trap` | `tsvec` | `linear` | 10.0% | 70.0% | 14.0965 | 14.0965 | 88.2658 | 0.0359 | 0.0000 |
| `u_trap` | `tsvec` | `dit630` | 0.0% | 100.0% | N/A | N/A | 1.0923 | 0.0466 | 0.0000 |
| `u_trap` | `tsvec` | `old500` | 0.0% | 100.0% | N/A | N/A | 1.2099 | 0.0467 | 0.0000 |
| `u_trap` | `tsvec` | `selfsup` | 0.0% | 100.0% | N/A | N/A | 1.1924 | 0.0459 | 0.0000 |
| `u_trap` | `adam` | `random_walk` | 0.0% | 100.0% | N/A | N/A | 76.5263 | 0.0439 | 0.0000 |
| `u_trap` | `adam` | `linear` | 60.0% | 40.0% | 79.8237 | 17.1881 | 97.4224 | 0.0183 | 0.0000 |
| `u_trap` | `adam` | `dit630` | 0.0% | 100.0% | N/A | N/A | 0.8334 | 0.0498 | 0.0000 |
| `u_trap` | `adam` | `old500` | 0.0% | 100.0% | N/A | N/A | 0.7445 | 0.0469 | 0.0000 |
| `u_trap` | `adam` | `selfsup` | 0.0% | 100.0% | N/A | N/A | 1.0782 | 0.0402 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `random_walk` | 20.0% | 70.0% | 31.8563 | 14.5716 | 27.2532 | 0.0409 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `linear` | 30.0% | 40.0% | 60.7179 | 19.4011 | 53.4325 | 0.0263 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `dit630` | 10.0% | 10.0% | 3.8532 | 3.8532 | 3.5951 | 0.0216 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `old500` | 0.0% | 30.0% | N/A | N/A | 12.6690 | 0.0340 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `selfsup` | 80.0% | 0.0% | 11.9020 | 6.2734 | 11.5774 | 0.0010 | 0.0000 |
| `diagonal_barrier` | `adam` | `random_walk` | 40.0% | 60.0% | 34.9346 | 18.3337 | 33.0102 | 0.0299 | 0.0000 |
| `diagonal_barrier` | `adam` | `linear` | 90.0% | 0.0% | 52.3837 | 13.2792 | 56.7255 | 0.0008 | 0.0000 |
| `diagonal_barrier` | `adam` | `dit630` | 90.0% | 10.0% | 2.8652 | 0.4872 | 2.7622 | 0.0052 | 0.0000 |
| `diagonal_barrier` | `adam` | `old500` | 90.0% | 0.0% | 8.4997 | 7.0773 | 8.3991 | 0.0002 | 0.0000 |
| `diagonal_barrier` | `adam` | `selfsup` | 100.0% | 0.0% | 13.2597 | 6.0515 | 13.2597 | 0.0000 | 0.0000 |

---

## Phase 1.4 — Stratified Active-Sensing OOD Check with Per-Target Reference

# Phase 1.4: Stratified Active-Sensing `debt_density` OOD Check (n=12/round, cfm_steps=16, ref_iters=80, device=cpu)

Each round's targets are scored against a per-target converged `tsvec(arclen)` reference on the same `(phi, start)` to separate genuine OOD shift from target difficulty. Note `selfsup` ignores `start` (`start_err > 0`).

| Model | Split | N | Hellinger | Ref Hellinger | Gap vs Ref | 95% CI (Gap) | E_arclen | E_arc Gap | Start Err |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `dit630` | `static_holdout` | 12 | 0.2893 | 0.3138 | -0.0244 | [-0.049, +0.001] | 1.9111 | +1.1224 | 0.0000 |
| `dit630` | `as_round_0` | 12 | 0.2560 | 0.3008 | -0.0447 | [-0.048, -0.041] | 0.9194 | -0.4683 | 0.0000 |
| `dit630` | `as_round_1` | 12 | 0.3224 | 0.3421 | -0.0197 | [-0.028, -0.013] | 1.7239 | +0.5620 | 0.0000 |
| `dit630` | `as_round_2` | 12 | 0.3682 | 0.3886 | -0.0203 | [-0.044, -0.001] | 2.8614 | +0.7747 | 0.0000 |
| `dit630` | `as_round_3` | 12 | 0.3937 | 0.3883 | +0.0055 | [-0.006, +0.016] | 3.2368 | +1.9253 | 0.0000 |
| `dit630` | `as_round_4` | 12 | 0.4305 | 0.4086 | +0.0220 | [+0.009, +0.036] | 3.3035 | +1.9525 | 0.0000 |
| `old500` | `static_holdout` | 12 | 0.3369 | 0.3138 | +0.0231 | [-0.017, +0.064] | 3.0453 | +2.2566 | 0.0000 |
| `old500` | `as_round_0` | 12 | 0.3241 | 0.3008 | +0.0233 | [+0.016, +0.031] | 1.7982 | +0.4106 | 0.0000 |
| `old500` | `as_round_1` | 12 | 0.3641 | 0.3421 | +0.0220 | [+0.012, +0.032] | 3.1839 | +2.0220 | 0.0000 |
| `old500` | `as_round_2` | 12 | 0.4075 | 0.3886 | +0.0189 | [-0.001, +0.035] | 4.3128 | +2.2262 | 0.0000 |
| `old500` | `as_round_3` | 12 | 0.4333 | 0.3883 | +0.0451 | [+0.032, +0.057] | 4.5804 | +3.2690 | 0.0000 |
| `old500` | `as_round_4` | 12 | 0.4793 | 0.4086 | +0.0707 | [+0.058, +0.084] | 5.3186 | +3.9676 | 0.0000 |
| `selfsup` | `static_holdout` | 12 | 0.3218 | 0.3138 | +0.0080 | [-0.015, +0.029] | 1.4062 | +0.6175 | 0.4446 |
| `selfsup` | `as_round_0` | 12 | 0.2912 | 0.3008 | -0.0095 | [-0.011, -0.008] | 1.1339 | -0.2538 | 0.5712 |
| `selfsup` | `as_round_1` | 12 | 0.3640 | 0.3421 | +0.0219 | [+0.015, +0.030] | 2.1374 | +0.9754 | 0.8134 |
| `selfsup` | `as_round_2` | 12 | 0.4125 | 0.3886 | +0.0239 | [-0.005, +0.050] | 2.3544 | +0.2677 | 0.5879 |
| `selfsup` | `as_round_3` | 12 | 0.4459 | 0.3883 | +0.0577 | [+0.043, +0.071] | 2.3881 | +1.0767 | 0.5303 |
| `selfsup` | `as_round_4` | 12 | 0.4745 | 0.4086 | +0.0660 | [+0.049, +0.083] | 2.4563 | +1.1053 | 0.4888 |

---

## Phase 2 — Multi-Solver Active-Sensing Pilot

# Phase 2 Active-Sensing Pilot (1 shapes x 1 vars, seg_budget_cap=5.0, cfm_steps=12, unet=old500, arclen_tsvec_adam=True, sun=native_LQR)

Note: `seg_budget` caps per-round driven length; methods shorter than `seg_budget * n_rounds` are flagged below so unequal-distance rows are never misread as equal-distance wins.

| Kernel | Solver | Method | E_truth | belief_rmse | swept06 | Path Len | % of Cap | t_init (s) | t_refine (s) | t_mission (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rbf` | `adam` | `dit630` | 8.897 | 0.1599 | 0.995 | 14.01 | 93.4% | 7.67 | 1.57 | 9.40 |
| `rbf` | `adam` | `linear` | 6.112 | 0.2323 | 0.729 | 13.86 | 92.4% | 0.02 | 1.64 | 1.83 |
| `rbf` | `adam` | `old500` | 9.322 | 0.1413 | 0.953 | 14.40 | 96.0% | 14.23 | 1.28 | 15.63 |
| `rbf` | `adam` | `selfsup` | 8.875 | 0.1364 | 0.982 | 13.01 | 86.7% | 0.69 | 1.24 | 2.04 |
| `rbf` | `baseline` | `lawn` | 22.884 | 0.1461 | 0.949 | 14.89 | 99.3% | 0.00 | 0.00 | 0.26 |
| `rbf` | `sun` | `dit630` | 9.260 | 0.1716 | 0.994 | 14.40 | 96.0% | 6.45 | 1.28 | 7.85 |
| `rbf` | `sun` | `linear` | 19.974 | 0.2073 | 0.857 | 14.92 | 99.4% | 0.02 | 3.90 | 4.04 |
| `rbf` | `sun` | `old500` | 11.173 | 0.1796 | 0.937 | 13.17 | 87.8% | 14.55 | 1.32 | 16.02 |
| `rbf` | `sun` | `selfsup` | 10.083 | 0.1191 | 0.989 | 13.93 | 92.9% | 0.82 | 1.36 | 2.30 |
| `rbf` | `tsvec` | `dit630` | 8.145 | 0.1317 | 1.000 | 14.86 | 99.0% | 8.24 | 0.99 | 9.40 |
| `rbf` | `tsvec` | `linear` | 5.494 | 0.1996 | 0.988 | 14.92 | 99.5% | 0.02 | 0.68 | 0.82 |
| `rbf` | `tsvec` | `old500` | 9.449 | 0.1872 | 0.998 | 14.94 | 99.6% | 17.38 | 0.96 | 18.49 |
| `rbf` | `tsvec` | `selfsup` | 7.171 | 0.1665 | 0.999 | 13.94 | 92.9% | 0.86 | 0.84 | 1.86 |

---

