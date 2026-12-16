# Phase 0–2 Local GPU Report (RTX 2070 SUPER)

**Scope & Caveats:**
- Generated from existing local CUDA runs (`phase0_fewstep_gpu`, `phase1_init_sensitivity_gpu_arclen`, `phase2_pilot_gpu`).
- **Caveat:** `phase1_init_sensitivity_gpu_arclen/phase1_static_summary.md` and `debt_density_ood.csv` were produced by an earlier code revision (pre-`ref_iters` / legacy mean-vs-min OOD reference) and should be re-run locally via `run_local_phase012.sh` (into `*_local_gpu` dirs) for final publication tables.
- All headline bullets below are derived directly from the CSV files.

## Data-Derived Summary
0. **Phase 0.2 latency snapshot:** `dit630@16`: 324.4 ms (H=0.3023), `old500@16`: 774.8 ms (H=0.3511), `selfsup@1`: 63.8 ms (H=0.3459).
1. **Metric ranking disagreement (`E_param` vs `E_arclen`):** Within-shape Spearman rho on raw candidates is low for learned priors (`dit630` 0.156, `old500` 0.261, `selfsup` 0.080) versus high for wide-spread baselines (`linear` 0.990, `random_walk` 0.998). This shows the two metrics disagree on candidate ranking; proving whether arc-length weighting improves downstream outcomes requires a dedicated selection-regret / `arclen_weights` on-off ablation.
2. **Static 3-solver init-sensitivity (`n=25` shapes, per-iteration `E_arclen` against best non-learned baseline per solver _(stale pre-`ref_iters` schema; no independent reference column in CSV)_):** `adam`: `dit630` 0.117 (5.8x vs `random_walk` 0.677); `old500` 0.152 (4.4x vs `random_walk` 0.677); `selfsup` 0.135 (5.0x vs `random_walk` 0.677) | `sun`: `dit630` 1.235 (7.5x vs `linear` 9.269); `old500` 1.746 (5.3x vs `linear` 9.269); `selfsup` 3.121 (3.0x vs `linear` 9.269) | `tsvec`: `dit630` 1.077 (2.4x vs `linear` 2.549); `old500` 1.219 (2.1x vs `linear` 2.549); `selfsup` 0.788 (3.2x vs `linear` 2.549).
3. **Closed 2D obstacle barriers (strict physical radius `<=1e-3` + zero wall crossings):** `narrow_gate` learned feas `55%-100%` vs baselines `0%-60%`; `diagonal_barrier` learned feas `0%-100%` vs baselines `10%-90%`; `u_trap` learned feas `0%-0%` vs baselines `0%-80%`. On `u_trap`, all learned priors cross the wall (`0%` feasible), reflecting the lack of global obstacle conditioning plus pointwise penalty refinement.
4. **Stratified active-sensing OOD (`as_round_4`, legacy mean-vs-min ref (re-run current code for best-vs-best parity)):** `dit630` H_gap `+0.0200`, E_arc_gap `+2.36`; `old500` H_gap `+0.0679`, E_arc_gap `+4.21`; `selfsup` H_gap `+0.0598`, E_arc_gap `+1.60`. Both Hellinger and `E_arclen` gaps must be read together; `E_arclen` gap rises in later rounds even where Hellinger gap looks small.
5. **Phase 2 active-sensing pilot (`n=5` shapes):** executed `82.2%-99.9%` of cap; `ak/adam` best=`dit630` (5.67 vs `linear` 5.86); `ak/sun` best=`selfsup` (5.92 vs `linear` 11.13); `ak/tsvec` best=`linear` (4.67 vs `linear` 4.67); `rbf/adam` best=`dit630` (8.76 vs `linear` 9.41); `rbf/sun` best=`selfsup` (9.21 vs `linear` 12.86); `rbf/tsvec` best=`selfsup` (7.30 vs `linear` 8.18). Outcomes vary by solver (strong learned gains on `sun`, mixed/no consistent `E_truth` lead over `linear` under `tsvec`).

---

## Phase 0.2 — Few-Step ODE Sweep

# Phase 0.2: Few-Step ODE Sweep (25 shapes x 16 candidates, device=cuda)

| Model | Steps | Wall (ms) | Hellinger | Best Hellinger | E_arclen | Best E_arclen | E_param | Smooth | Length | Start Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dit630` | 2 | 63.1 | 0.5658 | 0.4711 | 11.7420 | 5.3840 | 12.8196 | 0.0396 | 6.26 | 0.0000 |
| `dit630` | 4 | 86.6 | 0.4541 | 0.3725 | 5.3285 | 1.9731 | 4.8399 | 0.0192 | 4.42 | 0.0000 |
| `dit630` | 8 | 162.3 | 0.3521 | 0.3037 | 2.4772 | 1.4105 | 1.5591 | 0.0084 | 3.79 | 0.0000 |
| `dit630` | 12 | 242.5 | 0.3157 | 0.2828 | 1.7819 | 0.9223 | 0.8411 | 0.0062 | 3.70 | 0.0000 |
| `dit630` | 16 | 324.4 | 0.3023 | 0.2723 | 1.4949 | 0.8417 | 0.6179 | 0.0055 | 3.66 | 0.0000 |
| `dit630` | 25 | 507.6 | 0.2952 | 0.2710 | 1.4557 | 0.7477 | 0.5099 | 0.0051 | 3.62 | 0.0000 |
| `dit630` | 50 | 1018.5 | 0.2941 | 0.2720 | 1.4193 | 0.7393 | 0.5278 | 0.0053 | 3.65 | 0.0000 |
| `dit630` | 100 | 2055.2 | 0.2936 | 0.2708 | 1.4425 | 0.8170 | 0.5409 | 0.0056 | 3.67 | 0.0000 |
| `old500` | 2 | 98.7 | 0.6009 | 0.5348 | 13.7586 | 9.1396 | 14.5113 | 0.0528 | 8.41 | 0.0000 |
| `old500` | 4 | 195.4 | 0.5162 | 0.4360 | 6.9096 | 3.5504 | 6.8788 | 0.0459 | 6.06 | 0.0000 |
| `old500` | 8 | 387.9 | 0.4265 | 0.3632 | 4.3022 | 2.2278 | 4.2042 | 0.0240 | 4.14 | 0.0000 |
| `old500` | 12 | 581.4 | 0.3759 | 0.3247 | 3.0517 | 1.5082 | 2.7070 | 0.0187 | 3.74 | 0.0000 |
| `old500` | 16 | 774.8 | 0.3511 | 0.3068 | 2.6378 | 1.4573 | 2.0862 | 0.0183 | 3.64 | 0.0000 |
| `old500` | 25 | 1210.8 | 0.3336 | 0.2979 | 2.5004 | 1.3682 | 1.8272 | 0.0161 | 3.55 | 0.0000 |
| `old500` | 50 | 2423.3 | 0.3331 | 0.2953 | 2.4432 | 1.1876 | 1.9142 | 0.0193 | 3.62 | 0.0000 |
| `old500` | 100 | 4858.3 | 0.3318 | 0.2939 | 2.4640 | 1.3235 | 1.9189 | 0.0190 | 3.65 | 0.0000 |
| `selfsup` | 1 | 63.8 | 0.3459 | 0.3271 | 1.1870 | 0.8025 | 0.5643 | 0.0025 | 3.24 | 0.4116 |

---

## Phase 1.1 & 1.2 — Within-Shape Metric Disagreement & 3-Solver Init-Sensitivity

> **[STALE SCHEMA — PRE-`ref_iters` CODE REVISION]** This summary was generated by an earlier revision of `run_phase1_init_sensitivity.py` (`>2x Shape Best`, `Len`, `iters_sun=300`, no `ref_iters` column) via `run_local_phase012.sh`. Re-run Phase 1 static with the current code to obtain `Mean>2xRefBest`, `Best>2xRefBest`, `Init Len`, and `Final Len` against the independent angle-offset reference.

# Phase 1.1 & 1.2: Within-Shape Metric Integrity & 3-Solver Init-Sensitivity

**Configuration:** `n_shapes=25, n_cand=20, cfm_steps=16, unet=old500, walk_len=6.1, arclen_weights(tsvec/adam)=True (sun=native LQR), beta=(tsvec:1.0, adam:100.0), iters={'tsvec': 150, 'adam': 300, 'sun': 300}, device=cuda`  
**Note:** Raw `selfsup` curves ignore `start` (`start_cond=False`); solver-refined curves enforce `start`.

## 1.1 Within-Shape Spearman Rank Correlation (`E_param` vs. `E_arclen`)

| Source | N Shapes | N Cand | Mean Within-Shape rho | 95% Bootstrap CI | Median Rel Gap | Median E_arc/E_par | Mean E_param | Mean E_arclen |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `raw:dit630` | 25 | 20 | 0.1558 | [0.035, 0.272] | 0.4911 | 1.952 | 0.6227 | 1.5229 |
| `raw:linear` | 25 | 20 | 0.9901 | [0.987, 0.993] | 0.0159 | 0.990 | 22.8546 | 22.7086 |
| `raw:old500` | 25 | 20 | 0.2609 | [0.126, 0.379] | 0.3430 | 1.166 | 2.0939 | 2.7380 |
| `raw:random_walk` | 25 | 20 | 0.9980 | [0.997, 0.999] | 0.0109 | 1.000 | 35.4208 | 35.3884 |
| `raw:selfsup` | 25 | 20 | 0.0796 | [-0.002, 0.148] | 0.5878 | 2.206 | 0.5700 | 1.1933 |
| `solver:adam:dit630` | 25 | 20 | 0.2669 | [0.180, 0.365] | 7.9778 | 0.112 | 1.0722 | 0.1171 |
| `solver:adam:linear` | 25 | 20 | 0.4746 | [0.373, 0.566] | 4.6183 | 0.178 | 3.4974 | 0.7655 |
| `solver:adam:old500` | 25 | 20 | 0.1164 | [0.021, 0.210] | 11.1702 | 0.082 | 1.6218 | 0.1524 |
| `solver:adam:random_walk` | 25 | 20 | 0.3997 | [0.328, 0.473] | 5.8326 | 0.149 | 5.1257 | 0.6771 |
| `solver:adam:selfsup` | 25 | 20 | 0.0831 | [-0.031, 0.204] | 11.2917 | 0.081 | 1.3952 | 0.1348 |
| `solver:sun:dit630` | 25 | 20 | 0.1433 | [0.035, 0.247] | 0.5736 | 1.664 | 0.5602 | 1.2353 |
| `solver:sun:linear` | 25 | 20 | 0.8435 | [0.814, 0.868] | 0.2816 | 0.975 | 9.6378 | 9.2692 |
| `solver:sun:old500` | 25 | 20 | 0.2378 | [0.139, 0.351] | 0.5101 | 1.470 | 1.0218 | 1.7458 |
| `solver:sun:random_walk` | 25 | 20 | 0.9077 | [0.880, 0.930] | 0.2137 | 0.867 | 15.3090 | 13.7547 |
| `solver:sun:selfsup` | 25 | 20 | 0.1457 | [0.023, 0.278] | 0.7764 | 4.479 | 0.6514 | 3.1215 |
| `solver:tsvec:dit630` | 25 | 20 | 0.2646 | [0.153, 0.360] | 3.9114 | 0.204 | 4.3416 | 1.0767 |
| `solver:tsvec:linear` | 25 | 20 | 0.3891 | [0.301, 0.473] | 2.7968 | 0.263 | 10.8375 | 2.5488 |
| `solver:tsvec:old500` | 25 | 20 | 0.2841 | [0.177, 0.384] | 3.0178 | 0.249 | 4.7961 | 1.2191 |
| `solver:tsvec:random_walk` | 25 | 20 | 0.3427 | [0.235, 0.450] | 3.0615 | 0.246 | 14.4538 | 3.0710 |
| `solver:tsvec:selfsup` | 25 | 20 | 0.2727 | [0.181, 0.361] | 3.4290 | 0.229 | 3.5237 | 0.7876 |

## 1.2 Static Init-Sensitivity Across Solvers (Final `E_arclen` & `E_param`)

| Solver | arclen | Method | E_arc Mean | Med | p90 | Max | E_par Mean | >2x Shape Best | Hellinger | Len | OOD Frac | Init ms | Solver ms | Total ms |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tsvec` | `True` | `random_walk` | 3.0710 | 2.8741 | 4.1782 | 5.4551 | 14.4537 | 100.0% | 0.4179 | 5.83 | 0.0000 | 27.8 | 537.5 | 565.3 |
| `tsvec` | `True` | `linear` | 2.5488 | 2.5374 | 3.6426 | 5.3244 | 10.8375 | 100.0% | 0.4142 | 5.96 | 0.0000 | 7.8 | 525.8 | 533.5 |
| `tsvec` | `True` | `dit630` | 1.0767 | 0.8008 | 1.5446 | 4.2067 | 4.3417 | 100.0% | 0.3581 | 4.73 | 0.0000 | 658.9 | 553.4 | 1212.2 |
| `tsvec` | `True` | `old500` | 1.2191 | 1.0711 | 2.1669 | 2.5547 | 4.7961 | 100.0% | 0.3635 | 5.10 | 0.0000 | 963.8 | 562.8 | 1526.6 |
| `tsvec` | `True` | `selfsup` | 0.7876 | 0.7646 | 1.1320 | 1.3907 | 3.5237 | 100.0% | 0.3535 | 4.62 | 0.0000 | 32.2 | 558.0 | 590.2 |
| `adam` | `True` | `random_walk` | 0.6771 | 0.6539 | 1.0384 | 1.1420 | 5.1257 | 100.0% | 0.3678 | 3.73 | 0.0000 | 27.8 | 874.3 | 902.1 |
| `adam` | `True` | `linear` | 0.7655 | 0.6932 | 1.3477 | 2.8269 | 3.4974 | 100.0% | 0.3613 | 4.63 | 0.0000 | 7.8 | 877.5 | 885.3 |
| `adam` | `True` | `dit630` | 0.1171 | 0.0925 | 0.2190 | 0.3328 | 1.0722 | 44.0% | 0.2821 | 3.92 | 0.0000 | 658.9 | 878.4 | 1537.3 |
| `adam` | `True` | `old500` | 0.1524 | 0.1175 | 0.2682 | 0.3942 | 1.6218 | 68.0% | 0.2860 | 4.01 | 0.0000 | 963.8 | 878.5 | 1842.4 |
| `adam` | `True` | `selfsup` | 0.1348 | 0.1121 | 0.2429 | 0.4170 | 1.3952 | 40.0% | 0.2894 | 3.95 | 0.0000 | 32.2 | 883.1 | 915.3 |
| `sun` | `False` | `random_walk` | 13.7547 | 12.8480 | 19.4144 | 25.8739 | 15.3090 | 100.0% | 0.3978 | 3.63 | 0.0015 | 27.8 | 13408.2 | 13436.0 |
| `sun` | `False` | `linear` | 9.2692 | 7.9947 | 16.6886 | 21.2069 | 9.6378 | 100.0% | 0.3566 | 4.36 | 0.0009 | 7.8 | 13425.9 | 13433.6 |
| `sun` | `False` | `dit630` | 1.2353 | 0.9458 | 2.3280 | 4.4420 | 0.5602 | 100.0% | 0.2758 | 3.84 | 0.0002 | 658.9 | 13420.9 | 14079.8 |
| `sun` | `False` | `old500` | 1.7458 | 1.4525 | 3.3023 | 3.6081 | 1.0218 | 100.0% | 0.2910 | 4.12 | 0.0005 | 963.8 | 13404.5 | 14368.4 |
| `sun` | `False` | `selfsup` | 3.1215 | 2.5699 | 5.8054 | 8.1643 | 0.6514 | 100.0% | 0.3072 | 4.15 | 0.0043 | 32.2 | 13418.9 | 13451.1 |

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
| `narrow_gate` | `tsvec` | `dit630` | 95.0% | 0.0% | 2.7286 | 1.7527 | 3.3893 | 0.0003 | 0.0000 |
| `narrow_gate` | `tsvec` | `old500` | 55.0% | 10.0% | 6.6560 | 5.0517 | 8.2399 | 0.0113 | 0.0000 |
| `narrow_gate` | `tsvec` | `selfsup` | 80.0% | 0.0% | 5.3413 | 4.5824 | 5.3376 | 0.0011 | 0.0000 |
| `narrow_gate` | `adam` | `random_walk` | 20.0% | 80.0% | 59.7259 | 24.8163 | 33.9318 | 0.0461 | 0.0000 |
| `narrow_gate` | `adam` | `linear` | 60.0% | 30.0% | 69.5155 | 3.2459 | 69.6653 | 0.0152 | 0.0000 |
| `narrow_gate` | `adam` | `dit630` | 100.0% | 0.0% | 1.4544 | 0.8112 | 1.4544 | 0.0000 | 0.0000 |
| `narrow_gate` | `adam` | `old500` | 100.0% | 0.0% | 1.9213 | 1.0497 | 1.9213 | 0.0000 | 0.0000 |
| `narrow_gate` | `adam` | `selfsup` | 100.0% | 0.0% | 7.7391 | 5.6981 | 7.7391 | 0.0000 | 0.0000 |
| `u_trap` | `tsvec` | `random_walk` | 5.0% | 80.0% | 153.9933 | 153.9933 | 75.9792 | 0.0413 | 0.0000 |
| `u_trap` | `tsvec` | `linear` | 0.0% | 80.0% | N/A | N/A | 92.8861 | 0.0495 | 0.0000 |
| `u_trap` | `tsvec` | `dit630` | 0.0% | 100.0% | N/A | N/A | 1.0352 | 0.0492 | 0.0000 |
| `u_trap` | `tsvec` | `old500` | 0.0% | 100.0% | N/A | N/A | 1.2513 | 0.0471 | 0.0000 |
| `u_trap` | `tsvec` | `selfsup` | 0.0% | 100.0% | N/A | N/A | 1.3379 | 0.0471 | 0.0000 |
| `u_trap` | `adam` | `random_walk` | 30.0% | 70.0% | 92.6969 | 14.9379 | 75.3157 | 0.0342 | 0.0000 |
| `u_trap` | `adam` | `linear` | 80.0% | 20.0% | 67.2484 | 7.9377 | 75.5844 | 0.0092 | 0.0000 |
| `u_trap` | `adam` | `dit630` | 0.0% | 100.0% | N/A | N/A | 0.6717 | 0.0458 | 0.0000 |
| `u_trap` | `adam` | `old500` | 0.0% | 100.0% | N/A | N/A | 0.6935 | 0.0472 | 0.0000 |
| `u_trap` | `adam` | `selfsup` | 0.0% | 100.0% | N/A | N/A | 0.7597 | 0.0392 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `random_walk` | 10.0% | 85.0% | 30.0829 | 11.7122 | 25.7895 | 0.0482 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `linear` | 35.0% | 30.0% | 47.3097 | 12.5054 | 54.7900 | 0.0185 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `dit630` | 0.0% | 35.0% | N/A | N/A | 6.5267 | 0.0440 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `old500` | 15.0% | 45.0% | 7.9919 | 7.9306 | 7.8343 | 0.0307 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `selfsup` | 70.0% | 0.0% | 11.4072 | 6.1565 | 11.0218 | 0.0044 | 0.0000 |
| `diagonal_barrier` | `adam` | `random_walk` | 20.0% | 80.0% | 30.1647 | 8.0135 | 22.7103 | 0.0439 | 0.0000 |
| `diagonal_barrier` | `adam` | `linear` | 90.0% | 5.0% | 43.3912 | 6.6310 | 45.6721 | 0.0038 | 0.0000 |
| `diagonal_barrier` | `adam` | `dit630` | 90.0% | 5.0% | 2.0077 | 0.3254 | 2.3715 | 0.0029 | 0.0000 |
| `diagonal_barrier` | `adam` | `old500` | 100.0% | 0.0% | 6.5350 | 5.0732 | 6.5350 | 0.0000 | 0.0000 |
| `diagonal_barrier` | `adam` | `selfsup` | 35.0% | 15.0% | 7.6805 | 5.0771 | 11.7388 | 0.0227 | 0.0000 |

---

## Phase 1.4 — Stratified Active-Sensing OOD Check with Per-Target Reference

# Phase 1.4: Stratified Active-Sensing `debt_density` OOD Check (n=25/round, cfm_steps=16, ref_iters=80, device=cuda)

Each round's targets are scored against a per-target converged `tsvec(arclen)` reference on the same `(phi, start)` to separate genuine OOD shift from target difficulty. Note `selfsup` ignores `start` (`start_err > 0`).

| Model | Split | N | Hellinger | Ref Hellinger | Gap vs Ref | 95% CI (Gap) | E_arclen | E_arc Gap | Start Err |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `dit630` | `static_holdout` | 25 | 0.3054 | 0.3379 | -0.0325 | [-0.049, -0.016] | 1.6399 | +0.7593 | 0.0000 |
| `dit630` | `as_round_0` | 25 | 0.2561 | 0.2791 | -0.0230 | [-0.026, -0.021] | 0.9848 | +0.0672 | 0.0000 |
| `dit630` | `as_round_1` | 25 | 0.3146 | 0.3328 | -0.0182 | [-0.025, -0.012] | 1.7521 | +0.5998 | 0.0000 |
| `dit630` | `as_round_2` | 25 | 0.3568 | 0.3713 | -0.0145 | [-0.028, -0.003] | 2.5347 | +0.5401 | 0.0000 |
| `dit630` | `as_round_3` | 25 | 0.3760 | 0.3808 | -0.0048 | [-0.013, +0.005] | 3.0514 | +1.4705 | 0.0000 |
| `dit630` | `as_round_4` | 25 | 0.4094 | 0.3894 | +0.0200 | [+0.010, +0.031] | 3.6951 | +2.3634 | 0.0000 |
| `old500` | `static_holdout` | 25 | 0.3518 | 0.3379 | +0.0139 | [-0.012, +0.038] | 2.7468 | +1.8662 | 0.0000 |
| `old500` | `as_round_0` | 25 | 0.3192 | 0.2791 | +0.0401 | [+0.035, +0.045] | 1.6293 | +0.7117 | 0.0000 |
| `old500` | `as_round_1` | 25 | 0.3585 | 0.3328 | +0.0257 | [+0.016, +0.036] | 3.1142 | +1.9618 | 0.0000 |
| `old500` | `as_round_2` | 25 | 0.4016 | 0.3713 | +0.0303 | [+0.014, +0.046] | 3.7407 | +1.7461 | 0.0000 |
| `old500` | `as_round_3` | 25 | 0.4241 | 0.3808 | +0.0433 | [+0.034, +0.054] | 4.3018 | +2.7209 | 0.0000 |
| `old500` | `as_round_4` | 25 | 0.4572 | 0.3894 | +0.0679 | [+0.055, +0.080] | 5.5405 | +4.2088 | 0.0000 |
| `selfsup` | `static_holdout` | 25 | 0.3487 | 0.3379 | +0.0108 | [-0.006, +0.028] | 1.2598 | +0.3792 | 0.4107 |
| `selfsup` | `as_round_0` | 25 | 0.2922 | 0.2791 | +0.0131 | [+0.012, +0.015] | 1.1769 | +0.2593 | 0.5753 |
| `selfsup` | `as_round_1` | 25 | 0.3562 | 0.3328 | +0.0234 | [+0.018, +0.029] | 2.0151 | +0.8628 | 0.8163 |
| `selfsup` | `as_round_2` | 25 | 0.4005 | 0.3713 | +0.0292 | [+0.015, +0.043] | 2.2301 | +0.2355 | 0.5443 |
| `selfsup` | `as_round_3` | 25 | 0.4272 | 0.3808 | +0.0464 | [+0.035, +0.057] | 2.4542 | +0.8733 | 0.5588 |
| `selfsup` | `as_round_4` | 25 | 0.4492 | 0.3894 | +0.0598 | [+0.046, +0.074] | 2.9311 | +1.5994 | 0.5874 |

---

## Phase 2 — Multi-Solver Active-Sensing Pilot

# Phase 2 Active-Sensing Pilot (5 shapes x 2 vars, seg_budget_cap=5.0, cfm_steps=12, unet=old500, arclen_tsvec_adam=True, sun=native_LQR)

Note: `seg_budget` caps per-round driven length; methods shorter than `seg_budget * n_rounds` are flagged below so unequal-distance rows are never misread as equal-distance wins.

| Kernel | Solver | Method | E_truth | belief_rmse | swept06 | Path Len | % of Cap | t_init (s) | t_refine (s) | t_mission (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ak` | `adam` | `dit630` | 5.665 | 0.0756 | 0.998 | 24.17 | 96.7% | 1.04 | 2.25 | 11.29 |
| `ak` | `adam` | `linear` | 5.858 | 0.0756 | 0.998 | 24.16 | 96.6% | 0.03 | 2.26 | 10.28 |
| `ak` | `adam` | `old500` | 5.982 | 0.0779 | 0.997 | 23.95 | 95.8% | 2.03 | 2.22 | 12.16 |
| `ak` | `adam` | `selfsup` | 6.025 | 0.0751 | 0.994 | 22.01 | 88.0% | 0.12 | 2.12 | 9.77 |
| `ak` | `baseline` | `lawn` | 21.076 | 0.0868 | 0.985 | 24.82 | 99.3% | 0.00 | 0.00 | 8.21 |
| `ak` | `sun` | `dit630` | 6.416 | 0.0699 | 0.999 | 23.00 | 92.0% | 1.09 | 13.00 | 23.00 |
| `ak` | `sun` | `linear` | 11.126 | 0.0781 | 0.993 | 24.78 | 99.1% | 0.03 | 12.74 | 21.69 |
| `ak` | `sun` | `old500` | 5.967 | 0.0739 | 0.996 | 23.39 | 93.6% | 2.03 | 12.72 | 23.44 |
| `ak` | `sun` | `selfsup` | 5.920 | 0.0771 | 0.998 | 22.44 | 89.7% | 0.12 | 12.79 | 21.74 |
| `ak` | `tsvec` | `dit630` | 5.479 | 0.0745 | 0.999 | 24.62 | 98.5% | 1.06 | 1.00 | 9.89 |
| `ak` | `tsvec` | `linear` | 4.674 | 0.0792 | 0.998 | 24.85 | 99.4% | 0.03 | 0.96 | 8.70 |
| `ak` | `tsvec` | `old500` | 5.585 | 0.0778 | 0.997 | 24.73 | 98.9% | 2.01 | 0.96 | 10.55 |
| `ak` | `tsvec` | `selfsup` | 5.638 | 0.0760 | 0.998 | 23.10 | 92.4% | 0.12 | 0.93 | 8.81 |
| `rbf` | `adam` | `dit630` | 8.756 | 0.1226 | 0.998 | 24.74 | 98.9% | 0.89 | 1.33 | 2.37 |
| `rbf` | `adam` | `linear` | 9.409 | 0.1334 | 0.996 | 24.74 | 99.0% | 0.02 | 1.44 | 1.63 |
| `rbf` | `adam` | `old500` | 9.532 | 0.1210 | 0.995 | 24.65 | 98.6% | 1.92 | 1.31 | 3.39 |
| `rbf` | `adam` | `selfsup` | 9.024 | 0.1304 | 0.990 | 23.71 | 94.8% | 0.11 | 1.45 | 1.72 |
| `rbf` | `baseline` | `lawn` | 21.076 | 0.1283 | 0.985 | 24.82 | 99.3% | 0.00 | 0.00 | 0.29 |
| `rbf` | `sun` | `dit630` | 9.765 | 0.1161 | 0.997 | 24.48 | 97.9% | 1.00 | 7.25 | 8.41 |
| `rbf` | `sun` | `linear` | 12.858 | 0.1208 | 0.996 | 24.94 | 99.7% | 0.03 | 7.42 | 7.89 |
| `rbf` | `sun` | `old500` | 10.301 | 0.1133 | 0.995 | 24.36 | 97.4% | 1.97 | 7.28 | 9.41 |
| `rbf` | `sun` | `selfsup` | 9.212 | 0.1263 | 0.994 | 24.54 | 98.2% | 0.31 | 7.22 | 7.84 |
| `rbf` | `tsvec` | `dit630` | 8.201 | 0.1203 | 0.999 | 24.90 | 99.6% | 0.90 | 0.62 | 1.70 |
| `rbf` | `tsvec` | `linear` | 8.179 | 0.1409 | 0.996 | 24.85 | 99.4% | 0.02 | 0.71 | 0.91 |
| `rbf` | `tsvec` | `old500` | 9.550 | 0.1279 | 0.997 | 24.88 | 99.5% | 1.92 | 0.61 | 2.69 |
| `rbf` | `tsvec` | `selfsup` | 7.302 | 0.1296 | 0.999 | 24.76 | 99.1% | 0.11 | 0.67 | 0.94 |

---

