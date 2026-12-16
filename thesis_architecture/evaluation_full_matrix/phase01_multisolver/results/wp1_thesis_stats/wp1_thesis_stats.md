# WP1 Paired Statistical Analysis & Thesis Figures (`transfer/15_12_26` + 3D SE(3))

**Methodology & Integrity Notes:**
- All `transfer/15_12_26` SQLite databases are opened read-only via WAL-safe access (preserving `-wal`/`-shm` sidecars; zero mutations to `transfer/`).
- `complete_ak.db`: deduplicated (3780/3780 rows match `stress_active.db` AK rows within 1e-9).
- GT-mode tables report `belief_rmse = N/A` (belief is fixed ground truth).
- Active-sensing tables report `E_truth`, `belief_rmse`, and `swept06` jointly as co-primary metrics, because `gpgoal` (`gp_goal_source='mean'`) camps on discovered peaks (`E_truth` low with poor `belief_rmse` & `swept06`).
- `tsp_fill` in `stress_test_L40` vs `stress_test_L60`: `252/252` rows bit-for-bit identical (`path_len` median `1.86`, min `0.15` despite `walk_len=4.0` vs `6.0`); flagged/excluded from L60 budget rankings.
- ¹ `Run n_iters` is the run-level solver budget stored with each run; non-iterative baselines (`lawn`, `rw`, `linray`, `gpgoal`, `tsp`, `tsp_fill`, `cgreedy`, `igreedy`, ...) do not use it.
- Paired comparisons use per-`(kernel, shape, variant, seed)` differences with median effect size, bootstrap 95% CI, and two-sided Wilcoxon signed-rank p-values adjusted via **Holm-Bonferroni** within each benchmark family.
- **Pre-fix `start_inpaint` audit:** The overwrite bug in `flow_matching_cond_particles_start.py:469` affected direct `model_zoo.generate` / `visualise_set` callers (`evaluate_models.py`, `visualize_checkpoint.py`, `compare_unknown_structured_cluster.py`), NOT `CfmPlanner`-based benchmarks (`phase01_multisolver`, `exploration_comparison_*`, `stress_test_*`, `showcase25_*`). Any pre-fix artifact cited in the thesis must be regenerated or replaced by A1–A3 outputs.

## 1. Audited Database Inventory & Row Counts

| Database | Regime / Scope | Rows | Status |
|---|---|---:|---|
| `showcase25_L40_with_isvgd.db` | GT mode, 25 shapes, L=4.0 | 2625 | loaded |
| `stress_L40_with_isvgd.db` | GT mode, 126 shapes, L=4.0 | 3780 | loaded |
| `stress_test_L40_solver/plans.db` | GT mode, 126 shapes, solver coupling | 1260 | loaded |
| `stress_test_L40_solver_gn/plans.db` | GT mode, 126 shapes, b10/gn | 2772 | loaded |
| `stress_test_L40_selfsup_v2_fix/plans.db` | GT mode, 126 shapes, selfsup fix | 1260 | loaded |
| `stress_test_L40/plans.db` | GT mode, 126 shapes, L=4.0 | 2016 | loaded |
| `stress_test_L60/plans.db` | GT mode, 126 shapes, L=6.0 (tsp_fill flagged) | 2016 | loaded |
| `screen_s13_as_L40.db` | Active mode, 25 shapes, L=4.0 @500 | 400 | loaded |
| `screen_s14_as_L50.db` | Active mode, 25 shapes, L=5.0 @500 | 400 | loaded |
| `screen_s15_as_L40_it25.db` | Active mode, 25 shapes, L=4.0 @25 | 400 | loaded |
| `exploration_comparison_stress_active.db` | Active mode, 126 shapes, L=6.1 | 7560 | loaded |
| `3d_flat_obstacles_dice6_r0.08/exploration_comparison.db` | 3D Active mode + obstacles, 25 shapes | 4200 | loaded |
| `complete_ak.db` | Duplicate AK subset of stress_active.db | 3780 | deduplicated (3780/3780 rows match `stress_active.db` AK rows within 1e-9) |

## 2. Distribution-Free Summaries (Median, IQR, Bootstrap 95% CI)

### Showcase 25 Shapes (L=4.0, GT Mode)

| Method | N | Run n_iters¹ | E_truth Median [IQR] | 95% CI (Med) | E_truth Mean | belief_rmse | Path Len Med | Sec Med |
|---|---:|---:|---|---|---:|---|---:|---:|
| `unet630_isvgd` | 175 | 25 | 0.923 [1.089] | [0.802, 1.097] | 1.301 | N/A | 12.28 | 4.26 |
| `unet630` | 175 | 25 | 1.005 [1.213] | [0.746, 1.208] | 1.355 | N/A | 12.14 | 3.33 |
| `lintsvec_full` | 175 | 500 | 1.599 [1.973] | [0.950, 1.928] | 2.580 | N/A | 18.48 | 4.73 |
| `dit630` | 175 | 25 | 1.603 [1.987] | [1.233, 1.953] | 2.294 | N/A | 14.39 | 5.25 |
| `dit630_isvgd` | 175 | 25 | 1.655 [1.928] | [1.309, 1.881] | 2.221 | N/A | 14.45 | 5.68 |
| `linadam_full` | 175 | 500 | 1.784 [2.542] | [1.361, 2.160] | 2.704 | N/A | 15.43 | 4.09 |
| `tsp_fill` | 175 | 25 | 2.079 [3.970] | [1.693, 2.705] | 5.598 | N/A | 6.36 | 0.36 |
| `smc` | 175 | 25 | 2.105 [1.985] | [1.863, 2.515] | 2.742 | N/A | 19.13 | 0.23 |
| `tsp` | 175 | 25 | 3.176 [4.297] | [2.020, 3.954] | 6.109 | N/A | 5.99 | 0.41 |
| `cgreedy` | 175 | 25 | 3.514 [3.955] | [2.772, 4.105] | 4.095 | N/A | 17.52 | 0.67 |
| `lintsvec` | 175 | 25 | 3.535 [3.094] | [2.850, 3.667] | 4.325 | N/A | 18.82 | 0.35 |
| `gpgoal` | 175 | 25 | 6.121 [5.721] | [5.233, 6.852] | 8.223 | N/A | 19.47 | 0.13 |
| `lawn` | 175 | 25 | 38.378 [23.546] | [33.749, 41.109] | 40.672 | N/A | 19.84 | 0.11 |
| `linray` | 175 | 25 | 44.543 [27.752] | [39.832, 45.784] | 49.525 | N/A | 19.50 | 0.12 |
| `rw` | 175 | 25 | 53.588 [48.382] | [48.666, 60.451] | 65.846 | N/A | 18.98 | 1.34 |

### Hard Stress 126 Shapes (L=4.0, GT Mode)

| Method | N | Run n_iters¹ | E_truth Median [IQR] | 95% CI (Med) | E_truth Mean | belief_rmse | Path Len Med | Sec Med |
|---|---:|---:|---|---|---:|---|---:|---:|
| `unet630_isvgd` | 252 | 25 | 1.201 [2.290] | [0.964, 1.494] | 2.099 | N/A | 14.74 | 4.27 |
| `unet630` | 252 | 25 | 1.269 [2.251] | [1.023, 1.499] | 2.096 | N/A | 14.72 | 3.31 |
| `linadam_full` | 252 | 500 | 1.392 [2.464] | [1.123, 1.716] | 2.725 | N/A | 15.48 | 4.08 |
| `smc` | 252 | 25 | 1.449 [2.485] | [1.273, 1.788] | 2.389 | N/A | 19.11 | 0.19 |
| `dit630_isvgd` | 252 | 25 | 1.719 [2.766] | [1.502, 2.038] | 2.843 | N/A | 15.86 | 5.87 |
| `dit630` | 252 | 25 | 1.762 [2.561] | [1.431, 2.064] | 2.917 | N/A | 15.80 | 5.31 |
| `lintsvec_full` | 252 | 500 | 2.428 [3.902] | [2.234, 3.002] | 3.987 | N/A | 19.11 | 4.53 |
| `tsp_fill` | 252 | 25 | 2.709 [5.963] | [2.226, 3.233] | 6.533 | N/A | 9.04 | 0.98 |
| `tsp` | 252 | 25 | 2.759 [7.998] | [2.100, 3.324] | 7.407 | N/A | 7.16 | 0.97 |
| `cgreedy` | 252 | 25 | 3.035 [5.776] | [2.689, 3.406] | 4.950 | N/A | 18.74 | 0.61 |
| `lintsvec` | 252 | 25 | 4.284 [4.075] | [3.651, 4.588] | 7.342 | N/A | 18.81 | 0.32 |
| `gpgoal` | 252 | 25 | 5.452 [7.004] | [4.711, 6.613] | 7.220 | N/A | 19.48 | 0.10 |
| `lawn` | 252 | 25 | 39.103 [42.410] | [33.749, 42.362] | 50.776 | N/A | 19.84 | 0.08 |
| `linray` | 252 | 25 | 39.768 [36.856] | [37.914, 44.558] | 60.019 | N/A | 19.50 | 0.09 |
| `rw` | 252 | 25 | 53.447 [67.670] | [47.497, 61.430] | 74.899 | N/A | 18.98 | 1.33 |

### 126 Stress Solver Coupling (Adam / TSVEC beta=10 / beta=100)

| Method | N | Run n_iters¹ | E_truth Median [IQR] | 95% CI (Med) | E_truth Mean | belief_rmse | Path Len Med | Sec Med |
|---|---:|---:|---|---|---:|---|---:|---:|
| `unet630_adam` | 252 | 1000 | 2.282 [3.540] | [1.818, 2.750] | 3.660 | N/A | 2.79 | 3.04 |
| `unet630_b100` | 252 | 1000 | 2.342 [3.981] | [2.014, 2.765] | 3.948 | N/A | 2.94 | 3.22 |
| `unet630_b10` | 252 | 1000 | 2.368 [3.900] | [2.002, 2.708] | 3.768 | N/A | 3.07 | 3.39 |
| `dit630_b10` | 252 | 1000 | 2.384 [4.189] | [2.063, 2.984] | 4.631 | N/A | 3.35 | 2.93 |
| `dit630_adam` | 252 | 1000 | 2.395 [3.678] | [2.029, 2.937] | 3.810 | N/A | 2.90 | 2.53 |
| `dit630_b100` | 252 | 1000 | 2.577 [3.782] | [2.267, 3.021] | 4.575 | N/A | 3.17 | 2.73 |
| `selfsup_b10` | 252 | 1000 | 2.673 [4.451] | [2.336, 3.365] | 4.406 | N/A | 3.43 | 2.02 |
| `selfsup_adam` | 252 | 1000 | 3.024 [3.520] | [2.525, 3.591] | 4.498 | N/A | 3.24 | 1.60 |
| `lintsvec_b10` | 252 | 1000 | 3.287 [6.736] | [2.547, 4.001] | 6.863 | N/A | 3.93 | 2.03 |
| `lintsvec_b100` | 252 | 1000 | 3.554 [6.738] | [2.854, 4.332] | 6.436 | N/A | 3.95 | 1.83 |

### Active Sensing Screen s13 (L=4.0, 500 iters, RBF)

| Method | N | Run n_iters¹ | E_truth Med [IQR] | 95% CI (Med) | belief_rmse Med | swept06 Med | Path Len Med | Sec Med |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `tsp_fill` | 50 | 500 | 5.947 [8.080] | [4.167, 7.019] | 0.1522 | 0.976 | 19.16 | 1.10 |
| `dit630` | 50 | 500 | 7.171 [4.879] | [6.014, 8.374] | 0.1352 | 0.988 | 19.94 | 9.84 |
| `lintsvec` | 50 | 500 | 7.492 [8.195] | [5.461, 9.511] | 0.1339 | 0.979 | 19.93 | 4.81 |
| `unet630` | 50 | 500 | 7.618 [5.291] | [5.648, 8.609] | 0.1361 | 0.993 | 19.94 | 13.16 |
| `gpgoal` | 50 | 500 | 8.262 [6.049] | [6.270, 9.328] | 0.2362 | 0.856 | 19.60 | 0.11 |
| `smc` | 50 | 500 | 8.793 [7.441] | [7.741, 10.279] | 0.1381 | 0.973 | 19.93 | 0.20 |
| `linadam` | 50 | 500 | 10.207 [7.514] | [7.856, 12.409] | 0.1253 | 0.985 | 19.95 | 4.25 |
| `cgreedy` | 50 | 500 | 11.856 [11.321] | [9.232, 14.560] | 0.1321 | 0.987 | 19.10 | 0.63 |

### Active Sensing Screen s15 (L=4.0, 25 iters, RBF)

| Method | N | Run n_iters¹ | E_truth Med [IQR] | 95% CI (Med) | belief_rmse Med | swept06 Med | Path Len Med | Sec Med |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `tsp_fill` | 50 | 25 | 5.947 [8.080] | [4.167, 7.019] | 0.1522 | 0.976 | 19.16 | 1.10 |
| `linadam` | 50 | 25 | 7.158 [6.025] | [5.062, 9.035] | 0.1626 | 0.868 | 18.07 | 0.34 |
| `dit630` | 50 | 25 | 7.570 [7.117] | [5.604, 9.972] | 0.1269 | 0.996 | 19.96 | 5.51 |
| `lintsvec` | 50 | 25 | 8.062 [7.593] | [6.006, 10.328] | 0.1343 | 0.985 | 19.89 | 0.36 |
| `gpgoal` | 50 | 25 | 8.262 [6.049] | [6.270, 9.328] | 0.2362 | 0.856 | 19.60 | 0.11 |
| `unet630` | 50 | 25 | 8.533 [5.947] | [6.914, 9.242] | 0.1310 | 0.988 | 19.96 | 8.85 |
| `smc` | 50 | 25 | 8.793 [7.441] | [7.741, 10.279] | 0.1381 | 0.973 | 19.93 | 0.20 |
| `cgreedy` | 50 | 25 | 11.856 [11.321] | [9.232, 14.560] | 0.1321 | 0.987 | 19.10 | 0.63 |

### Active Sensing Screen s14 (L=5.0, 500 iters, RBF)

| Method | N | Run n_iters¹ | E_truth Med [IQR] | 95% CI (Med) | belief_rmse Med | swept06 Med | Path Len Med | Sec Med |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `lintsvec` | 50 | 500 | 6.867 [5.326] | [5.420, 8.117] | 0.1303 | 0.994 | 24.91 | 4.83 |
| `gpgoal` | 50 | 500 | 7.261 [7.251] | [5.260, 8.564] | 0.2119 | 0.898 | 24.47 | 0.13 |
| `tsp_fill` | 50 | 500 | 7.307 [9.600] | [4.409, 10.203] | 0.1429 | 0.990 | 23.74 | 1.14 |
| `dit630` | 50 | 500 | 7.648 [7.116] | [4.968, 9.335] | 0.1194 | 0.998 | 24.93 | 9.83 |
| `unet630` | 50 | 500 | 8.400 [6.343] | [6.766, 9.496] | 0.1234 | 0.997 | 24.92 | 13.19 |
| `linadam` | 50 | 500 | 8.902 [8.076] | [7.185, 10.855] | 0.1240 | 0.997 | 24.23 | 4.28 |
| `smc` | 50 | 500 | 9.035 [6.358] | [6.849, 10.774] | 0.1263 | 0.992 | 24.84 | 0.24 |
| `cgreedy` | 50 | 500 | 13.368 [11.220] | [9.073, 16.000] | 0.1206 | 0.998 | 23.68 | 0.78 |

### 126-Shape Stress Active (L=6.1, AK Kernel — note unequal lintsvec len & gpgoal peak-camping)

| Method | N | Run n_iters¹ | E_truth Med [IQR] | 95% CI (Med) | belief_rmse Med | swept06 Med | Path Len Med | Sec Med |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `gpgoal` | 252 | 500 | 14.751 [20.005] | [12.113, 16.774] | 0.0857 | 0.992 | 29.82 | 4.37 |
| `tsp` | 252 | 500 | 16.684 [20.834] | [14.556, 19.005] | 0.0766 | 0.934 | 10.51 | 5.28 |
| `unet630` | 252 | 500 | 20.115 [21.975] | [18.400, 23.834] | 0.0518 | 1.000 | 30.64 | 18.08 |
| `lintsvec` | 252 | 500 | 20.147 [22.804] | [18.110, 22.925] | 0.0526 | 1.000 | 33.85 | 9.10 |
| `old500` | 252 | 500 | 20.547 [24.711] | [18.267, 23.095] | 0.0516 | 1.000 | 30.50 | 17.98 |
| `selfsup` | 252 | 500 | 20.877 [21.632] | [18.653, 23.958] | 0.0505 | 1.000 | 29.47 | 9.13 |
| `dit630` | 252 | 500 | 20.950 [24.082] | [18.702, 24.593] | 0.0513 | 1.000 | 29.97 | 14.43 |
| `smc` | 252 | 500 | 21.360 [23.611] | [19.047, 24.376] | 0.0563 | 1.000 | 29.63 | 4.54 |
| `linadam` | 252 | 500 | 22.627 [25.035] | [19.489, 25.513] | 0.0518 | 1.000 | 27.11 | 8.56 |
| `tsp_fill` | 252 | 500 | 24.261 [26.663] | [20.232, 27.280] | 0.0587 | 1.000 | 23.34 | 5.34 |
| `linray` | 252 | 500 | 26.672 [31.249] | [23.882, 31.451] | 0.0757 | 0.829 | 29.89 | 4.38 |
| `cgreedy` | 252 | 500 | 30.185 [34.891] | [26.852, 34.222] | 0.0573 | 1.000 | 28.68 | 5.20 |
| `igreedy` | 252 | 500 | 32.149 [35.019] | [28.326, 38.632] | 0.0579 | 1.000 | 28.66 | 5.21 |
| `lawn` | 252 | 500 | 35.283 [37.029] | [30.874, 37.780] | 0.0648 | 1.000 | 30.15 | 4.37 |
| `rw` | 252 | 500 | 51.907 [57.170] | [44.139, 57.737] | 0.0948 | 0.897 | 28.93 | 5.68 |

### 3D Flat + Obstacles (dice6 r=0.08, AK Kernel)

| Method | N | Run n_iters¹ | E_truth Med [IQR] | 95% CI (Med) | belief_rmse Med | swept06 Med | Path Len Med | Sec Med |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `lintsvec` | 175 | 500 | 1.662 [1.346] | [1.513, 1.836] | 0.0839 | 0.944 | 26.23 | 14.60 |
| `nooffset200` | 175 | 500 | 1.938 [1.968] | [1.706, 2.301] | 0.0832 | 0.931 | 21.39 | 29.95 |
| `gpgoal` | 175 | 500 | 1.994 [2.258] | [1.735, 2.263] | 0.1125 | 0.911 | 25.35 | 6.98 |
| `dits_old` | 175 | 500 | 2.246 [1.906] | [1.856, 2.514] | 0.0823 | 0.947 | 25.34 | 27.31 |
| `dit630` | 175 | 500 | 2.263 [2.068] | [2.021, 2.588] | 0.0819 | 0.941 | 25.23 | 35.82 |
| `linadam` | 175 | 500 | 2.282 [2.155] | [2.114, 2.474] | 0.0846 | 0.954 | 26.05 | 11.86 |
| `tsp_fill` | 175 | 500 | 2.339 [4.009] | [1.699, 3.495] | 0.0855 | 0.965 | 25.24 | 8.21 |
| `unet630` | 175 | 500 | 2.436 [2.150] | [2.131, 2.773] | 0.0826 | 0.947 | 25.91 | 41.72 |
| `linray` | 175 | 500 | 3.499 [1.587] | [3.388, 3.748] | 0.1024 | 0.858 | 24.79 | 7.00 |
| `selfsup` | 175 | 500 | 3.607 [5.400] | [3.161, 4.078] | 0.0960 | 0.850 | 20.00 | 13.79 |
| `lawn` | 175 | 500 | 7.094 [5.142] | [6.143, 8.070] | 0.0917 | 0.956 | 26.79 | 6.93 |
| `rw` | 175 | 500 | 21.294 [22.492] | [17.340, 24.927] | 0.1606 | 0.714 | 24.55 | 10.41 |

## 3. Paired Effect Sizes & Holm-Bonferroni Corrected Wilcoxon Tests (`A - B`, negative favors `A`)

| Family | Metric | A vs B | n_pairs (drop A/B) | Median Diff (A-B) | 95% CI | p_raw | p_holm |
|---|---|---|---:|---:|---|---:|---:|
| `showcase25_L40` | `E_truth` | `unet630` vs `lintsvec_full` | 175 (0/0) | -0.4573 | [-0.5658, -0.3417] | 6.724e-20 | 2.690e-19 |
| `showcase25_L40` | `E_truth` | `dit630` vs `lintsvec_full` | 175 (0/0) | -0.0991 | [-0.2123, +0.0199] | 1.805e-02 | 5.415e-02 |
| `showcase25_L40` | `E_truth` | `unet630` vs `smc` | 175 (0/0) | -0.8884 | [-1.0724, -0.8064] | 1.907e-29 | 9.534e-29 |
| `showcase25_L40` | `E_truth` | `unet630` vs `lintsvec` | 175 (0/0) | -2.3210 | [-2.5676, -2.1911] | 2.640e-30 | 1.584e-29 |
| `showcase25_L40` | `E_truth` | `unet630_isvgd` vs `unet630` | 175 (0/0) | -0.0199 | [-0.0768, +0.0029] | 1.245e-01 | 2.490e-01 |
| `showcase25_L40` | `E_truth` | `dit630_isvgd` vs `dit630` | 175 (0/0) | -0.0422 | [-0.0810, +0.0203] | 1.718e-01 | 2.490e-01 |
| `stress126_L40` | `E_truth` | `unet630` vs `lintsvec_full` | 252 (0/0) | -0.4820 | [-0.7701, -0.3727] | 4.365e-19 | 2.183e-18 |
| `stress126_L40` | `E_truth` | `dit630` vs `lintsvec_full` | 252 (0/0) | -0.1919 | [-0.2748, -0.0973] | 2.138e-06 | 8.552e-06 |
| `stress126_L40` | `E_truth` | `unet630` vs `smc` | 252 (0/0) | -0.0016 | [-0.1194, +0.0929] | 2.950e-01 | 4.848e-01 |
| `stress126_L40` | `E_truth` | `unet630` vs `linadam_full` | 252 (0/0) | -0.0784 | [-0.1472, -0.0157] | 1.121e-03 | 3.362e-03 |
| `stress126_L40` | `E_truth` | `unet630_isvgd` vs `unet630` | 252 (0/0) | +0.0253 | [-0.0026, +0.0573] | 2.424e-01 | 4.848e-01 |
| `screen_s13_L40` | `E_truth` | `unet630` vs `lintsvec` | 50 (0/0) | -0.1110 | [-1.3644, +0.6943] | 3.091e-01 | 9.272e-01 |
| `screen_s13_L40` | `E_truth` | `dit630` vs `lintsvec` | 50 (0/0) | +0.1236 | [-1.5163, +1.7046] | 9.390e-01 | 9.390e-01 |
| `screen_s13_L40` | `belief_rmse` | `unet630` vs `lintsvec` | 50 (0/0) | -0.0034 | [-0.0069, +0.0039] | 4.665e-01 | 9.329e-01 |
| `screen_s13_L40` | `belief_rmse` | `dit630` vs `lintsvec` | 50 (0/0) | -0.0038 | [-0.0144, +0.0042] | 1.976e-01 | 7.905e-01 |
| `screen_s13_L40` | `E_truth` | `unet630` vs `smc` | 50 (0/0) | -1.7949 | [-2.7647, -1.0747] | 4.789e-06 | 2.873e-05 |
| `screen_s13_L40` | `E_truth` | `dit630` vs `linadam` | 50 (0/0) | -2.1749 | [-3.8582, -0.9785] | 5.511e-04 | 2.755e-03 |
| `screen_s15_L40_it25` | `E_truth` | `unet630` vs `lintsvec` | 50 (0/0) | -0.0854 | [-1.2960, +0.3815] | 3.183e-01 | 3.183e-01 |
| `screen_s15_L40_it25` | `E_truth` | `dit630` vs `lintsvec` | 50 (0/0) | -0.4994 | [-1.1112, +0.3011] | 1.305e-01 | 2.609e-01 |
| `screen_s15_L40_it25` | `belief_rmse` | `unet630` vs `lintsvec` | 50 (0/0) | -0.0051 | [-0.0113, +0.0006] | 1.448e-02 | 5.792e-02 |
| `screen_s15_L40_it25` | `belief_rmse` | `dit630` vs `lintsvec` | 50 (0/0) | -0.0054 | [-0.0095, -0.0009] | 5.804e-02 | 1.741e-01 |
| `screen_s15_L40_it25` | `belief_rmse` | `dit630` vs `linadam` | 50 (0/0) | -0.0272 | [-0.0390, -0.0173] | 1.287e-10 | 6.436e-10 |
| `3d_obstacles_ak` | `belief_rmse` | `dit630` vs `lintsvec` | 175 (0/0) | -0.0052 | [-0.0070, -0.0041] | 1.409e-08 | 4.227e-08 |
| `3d_obstacles_ak` | `belief_rmse` | `unet630` vs `lintsvec` | 175 (0/0) | -0.0036 | [-0.0057, -0.0017] | 6.998e-06 | 6.998e-06 |
| `3d_obstacles_ak` | `E_truth` | `dit630` vs `lintsvec` | 175 (0/0) | +0.3322 | [+0.1525, +0.5278] | 4.642e-07 | 9.283e-07 |
| `3d_obstacles_ak` | `E_truth` | `unet630` vs `lintsvec` | 175 (0/0) | +0.4935 | [+0.3059, +0.6476] | 3.202e-12 | 1.281e-11 |

## 4. Existing 3D Curved-Surface SE(3) Results (`3D_ergodic_learning/results/`)

Note: `selfsup_3d` checkpoint is not synced locally; results below cover the local 3D CFM models (`lm630dit` = DiT-B lambda 630, `lm630unet` = U-Net D512 lambda 630) against the DB teacher and 3D linear rays.

### 4.1 3D Curved-Surface Holdout (`lm3d_compare/summary.md`)

| split | model | sinkhorn | fourier | standoff | pointing | cp_rmse | start_err | path_len |
|---|---|---|---|---|---|---|---|---|
| all | DB teacher | 0.004025 | 0.01172 | 0.08483 | 86.06 | 0 | 0 | 6.89 |
| all | DiT-B (lambda 630) | 0.00162 | 0.004082 | 0.07467 | 69.07 | 0.3681 | 0 | 6.57 |
| all | U-Net D512 (lambda 630) | 0.001805 | 0.003863 | 0.07008 | 66.16 | 0.376 | 0 | 6.52 |
| all | U-Net D384 nooffset200 (lambda 100) | 0.002801 | 0.004651 | 0.07514 | 72.29 | 0.3502 | 0 | 3.23 |
| val_form | DB teacher | 0.005191 | 0.0137 | 0.085 | 86.22 | 0 | 0 | 7.7 |
| val_form | DiT-B (lambda 630) | 0.00195 | 0.004587 | 0.07258 | 71.22 | 0.3971 | 0 | 7.41 |
| val_form | U-Net D512 (lambda 630) | 0.002099 | 0.003971 | 0.06848 | 68.11 | 0.4063 | 0 | 7.19 |
| val_form | U-Net D384 nooffset200 (lambda 100) | 0.003306 | 0.005171 | 0.07271 | 72.24 | 0.3773 | 0 | 3.5 |
| val_flaeche | DB teacher | 0.00325 | 0.01024 | 0.08621 | 86.17 | 0 | 0 | 6.29 |
| val_flaeche | DiT-B (lambda 630) | 0.001344 | 0.003454 | 0.07687 | 66.87 | 0.35 | 0 | 6.03 |
| val_flaeche | U-Net D512 (lambda 630) | 0.001541 | 0.003477 | 0.0716 | 63.67 | 0.3542 | 0 | 6.01 |
| val_flaeche | U-Net D384 nooffset200 (lambda 100) | 0.002382 | 0.004089 | 0.07735 | 72.03 | 0.3302 | 0 | 3 |
| val_beides | DB teacher | 0.003633 | 0.01122 | 0.08328 | 85.78 | 0 | 0 | 6.68 |
| val_beides | DiT-B (lambda 630) | 0.001566 | 0.004204 | 0.07458 | 69.14 | 0.3572 | 0 | 6.27 |
| val_beides | U-Net D512 (lambda 630) | 0.001776 | 0.004142 | 0.07015 | 66.7 | 0.3674 | 0 | 6.35 |
| val_beides | U-Net D384 nooffset200 (lambda 100) | 0.002716 | 0.004692 | 0.07536 | 72.59 | 0.3431 | 0 | 3.18 |

### 4.2 3D Curved-Surface Online Active Sensing (`active_sensing_3d/report.md`)

# 3D active sensing: start-conditioned planners vs linear rays

UCB target (kappa 1.0 -> 0.05), RBF-GP belief over the particles, 150 refinement iterations per round, <= 5 rounds, 30 candidates, sensing/coverage radius 0.06. E = Sinkhorn footprint error of the whole driven path against the TRUE density (lower is better); mean ± SEM over missions; Δ = paired difference to **linear rays** (95 % bootstrap CI).


## no prior samples

| method | n | E round 0 | E round 1 | E round 2 | E final | Δ final vs linear | swept final | path length | reached 99 % | rounds to 99 % |
|---|---|---|---|---|---|---|---|---|---|---|
| DiT-B 750 ep old DB | 27 | 3.92e-03 ± 7.6e-04 | 2.00e-03 ± 2.9e-04 | 1.89e-03 ± 2.9e-04 | 1.87e-03 ± 2.9e-04 | -3.50e-04 [-8.05e-04, +1.03e-04] | 0.995 | 11.3 | 93% | 2.74 |
| DiT-S old DB | 27 | 3.96e-03 ± 7.7e-04 | 1.94e-03 ± 2.9e-04 | 1.54e-03 ± 2.0e-04 | 1.49e-03 ± 1.8e-04 | -7.25e-04 [-1.20e-03, -2.86e-04] | 0.994 | 11.9 | 93% | 2.81 |
| DiT-S refined DB | 27 | 3.82e-03 ± 7.5e-04 | 2.33e-03 ± 4.6e-04 | 1.97e-03 ± 4.4e-04 | 1.94e-03 ± 4.4e-04 | -2.83e-04 [-9.54e-04, +6.00e-04] | 0.995 | 11.1 | 93% | 2.30 |
| U-Net D512 750 ep old DB | 27 | 3.96e-03 ± 7.6e-04 | 2.02e-03 ± 2.9e-04 | 1.60e-03 ± 2.0e-04 | 1.49e-03 ± 2.0e-04 | -7.26e-04 [-1.14e-03, -3.00e-04] | 0.996 | 11.6 | 96% | 2.81 |
| linear | 27 | 4.77e-03 ± 8.0e-04 | 3.40e-03 ± 4.1e-04 | 2.70e-03 ± 3.4e-04 | 2.22e-03 ± 2.6e-04 | – | 0.993 | 14.6 | 81% | 3.63 |

## ten known samples

| method | n | E round 0 | E round 1 | E round 2 | E final | Δ final vs linear | swept final | path length | reached 99 % | rounds to 99 % |
|---|---|---|---|---|---|---|---|---|---|---|
| DiT-B 750 ep old DB | 27 | 3.41e-03 ± 6.1e-04 | 2.26e-03 ± 3.7e-04 | 1.70e-03 ± 2.2e-04 | 1.59e-03 ± 2.1e-04 | -5.08e-04 [-9.42e-04, -7.70e-05] | 0.995 | 11.6 | 85% | 3.04 |
| DiT-S old DB | 27 | 3.39e-03 ± 6.1e-04 | 2.11e-03 ± 3.8e-04 | 1.43e-03 ± 2.2e-04 | 1.39e-03 ± 2.2e-04 | -7.05e-04 [-1.17e-03, -2.31e-04] | 0.995 | 11.9 | 96% | 2.85 |
| DiT-S refined DB | 27 | 3.23e-03 ± 6.0e-04 | 2.33e-03 ± 4.7e-04 | 2.09e-03 ± 4.4e-04 | 2.11e-03 ± 4.4e-04 | +7.73e-06 [-5.98e-04, +8.32e-04] | 0.997 | 11.5 | 100% | 2.30 |
| U-Net D512 750 ep old DB | 27 | 3.32e-03 ± 5.9e-04 | 1.74e-03 ± 2.4e-04 | 1.44e-03 ± 1.9e-04 | 1.48e-03 ± 2.0e-04 | -6.22e-04 [-1.02e-03, -2.43e-04] | 0.994 | 12.2 | 89% | 3.07 |
| linear | 27 | 4.34e-03 ± 6.9e-04 | 2.75e-03 ± 3.5e-04 | 2.22e-03 ± 2.5e-04 | 2.10e-03 ± 2.4e-04 | – | 0.993 | 13.7 | 78% | 3.44 |

