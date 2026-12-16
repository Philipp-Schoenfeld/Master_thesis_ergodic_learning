# Analysis of Unpacked Intermediate DBs (`transfer/15_12_26`)

## results/stress_test_groups_L40 (`plans.db`)
- Table `plans` (576 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| cgreedy | 72 | 3.1066 | 2.9506 | 0.0920 |
| dit630 | 72 | 1.4563 | 3.3900 | 2.7611 |
| linadam | 72 | 0.7313 | 2.8991 | 1.6391 |
| linray | 72 | 24.2861 | 3.9065 | 0.0132 |
| lintsvec | 72 | 1.3888 | 3.5811 | 1.8514 |
| smc | 72 | 0.9812 | 3.9358 | 0.0302 |
| tsp_fill | 72 | 1.3507 | 1.9044 | 0.1273 |
| unet630 | 72 | 1.1914 | 3.4044 | 3.2635 |

## results/stress_test_groups_L60 (`plans.db`)
- Table `plans` (576 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| cgreedy | 72 | 1.6930 | 3.3406 | 0.0999 |
| dit630 | 72 | 0.9660 | 3.5318 | 2.8056 |
| linadam | 72 | 0.9388 | 3.2213 | 1.6417 |
| linray | 72 | 26.9889 | 5.7785 | 0.0143 |
| lintsvec | 72 | 0.8395 | 3.9677 | 1.8557 |
| smc | 72 | 0.4492 | 5.8154 | 0.0415 |
| tsp_fill | 72 | 1.2720 | 2.0069 | 0.1253 |
| unet630 | 72 | 0.9312 | 3.5389 | 3.2487 |

## results/stress_test_L40 (`plans.db`)
- Table `plans` (2016 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| cgreedy | 252 | 9.4472 | 3.0092 | 0.1023 |
| dit630 | 252 | 5.4516 | 3.4278 | 2.9831 |
| linadam | 252 | 4.0750 | 2.9224 | 1.7455 |
| linray | 252 | 36.1088 | 3.9113 | 0.0156 |
| lintsvec | 252 | 8.1028 | 3.5554 | 1.9866 |
| smc | 252 | 3.4866 | 3.6436 | 0.0329 |
| tsp_fill | 252 | 13.3123 | 1.7630 | 0.1180 |
| unet630 | 252 | 4.6050 | 3.3268 | 3.6522 |

## results/stress_test_L40_isvgd (`plans.db`)
- **Meta:** `{'isvgd_t_start': '0.3', 'isvgd_n_svgd': '1', 'isvgd_tau': '0.1', 'isvgd_weight': '3.0', 'isvgd_mode': 'velocity'}`
- Table `meta` (5 rows): `['key', 'value']`
- Table `plans` (504 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| dit630_isvgd | 252 | 5.6668 | 3.4317 | 2.8628 |
| unet630_isvgd | 252 | 4.6980 | 3.3127 | 3.4186 |

## results/stress_test_L40_selfsup_v2_fix (`plans.db`)
- **Meta:** `{'tsvec_beta_cold': '100.0', 'adam_beta': '100.0', 'adam_lr': '0.002', 'adam_k': '10', 'tsvec_beta_mild': '10.0', 'tsvec_gn_kernel': 'none', 'selfsup_ckpt': '/home/stud_schonfeld/Master_thesis/thesis_architecture/checkpoints/selfsup_selfs'}`
- Table `meta` (7 rows): `['key', 'value']`
- Table `plans` (1260 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| selfsup | 252 | 5.9072 | 3.5115 | 1.8312 |
| selfsup_adam | 252 | 4.4984 | 2.9752 | 1.5964 |
| selfsup_b10 | 252 | 5.0787 | 3.2094 | 1.8185 |
| selfsup_b100 | 252 | 5.1417 | 3.1493 | 1.8170 |
| selfsup_gn | 252 | 5.1987 | 2.8640 | 1.7354 |

## results/stress_test_L40_selfsup_v2_unroll (`plans.db`)
- **Meta:** `{'tsvec_beta_cold': '100.0', 'adam_beta': '100.0', 'adam_lr': '0.002', 'adam_k': '10', 'tsvec_beta_mild': '10.0', 'tsvec_gn_kernel': 'none', 'selfsup_ckpt': '/home/stud_schonfeld/Master_thesis/thesis_architecture/checkpoints/selfsup_selfs'}`
- Table `meta` (7 rows): `['key', 'value']`
- Table `plans` (1260 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| selfsup | 252 | 6.2696 | 3.5222 | 1.8834 |
| selfsup_adam | 252 | 5.8597 | 3.0388 | 1.6657 |
| selfsup_b10 | 252 | 5.2101 | 3.1989 | 1.8785 |
| selfsup_b100 | 252 | 5.5088 | 3.1474 | 1.8830 |
| selfsup_gn | 252 | 6.4528 | 2.8629 | 1.8045 |

## results/stress_test_L40_solver (`plans.db`)
- **Meta:** `{'tsvec_beta_cold': '100.0', 'adam_beta': '100.0', 'adam_lr': '0.002', 'adam_k': '10'}`
- Table `meta` (4 rows): `['key', 'value']`
- Table `plans` (1260 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| dit630_adam | 252 | 3.8100 | 2.7880 | 2.5371 |
| dit630_b100 | 252 | 4.5753 | 2.9434 | 2.7317 |
| lintsvec_b100 | 252 | 6.4365 | 3.3550 | 1.8452 |
| unet630_adam | 252 | 3.6605 | 2.6508 | 3.0494 |
| unet630_b100 | 252 | 3.9478 | 2.8162 | 3.2308 |

## results/stress_test_L40_solver_gn (`plans.db`)
- **Meta:** `{'tsvec_beta_cold': '100.0', 'adam_beta': '100.0', 'adam_lr': '0.002', 'adam_k': '10', 'tsvec_beta_mild': '10.0', 'tsvec_gn_kernel': 'none', 'selfsup_ckpt': 'default'}`
- Table `meta` (7 rows): `['key', 'value']`
- Table `plans` (2772 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| dit630_b10 | 252 | 4.6311 | 3.0484 | 2.9697 |
| dit630_gn | 252 | 4.7712 | 2.6390 | 2.9264 |
| lintsvec_b10 | 252 | 6.8634 | 3.3748 | 2.0296 |
| lintsvec_gn | 252 | 4.6077 | 2.7261 | 1.9455 |
| selfsup | 252 | 5.8149 | 3.5676 | 2.0219 |
| selfsup_adam | 252 | 4.7871 | 2.8559 | 1.7982 |
| selfsup_b10 | 252 | 4.4058 | 3.1333 | 2.0193 |
| selfsup_b100 | 252 | 4.6318 | 2.9899 | 2.0335 |
| selfsup_gn | 252 | 5.2589 | 2.8189 | 1.8611 |
| unet630_b10 | 252 | 3.7684 | 2.8815 | 3.3957 |
| unet630_gn | 252 | 4.3353 | 2.5172 | 3.3084 |

## results/stress_test_L40_unroll630 (`plans.db`)
- **Meta:** `{'tsvec_beta_cold': '100.0', 'adam_beta': '100.0', 'adam_lr': '0.002', 'adam_k': '10', 'tsvec_beta_mild': '10.0', 'tsvec_gn_kernel': 'none', 'selfsup_ckpt': 'default', 'unroll630_ckpt': 'cond_particles_crossattn_flow_matching_particle_ergodic_date_12_10_15h42min_nxi2'}`
- Table `meta` (8 rows): `['key', 'value']`
- Table `plans` (1260 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| unroll630 | 252 | 4.7077 | 3.2806 | 3.1748 |
| unroll630_adam | 252 | 3.8994 | 2.6463 | 2.9647 |
| unroll630_b10 | 252 | 4.1008 | 2.8850 | 3.1654 |
| unroll630_b100 | 252 | 4.0039 | 2.8041 | 3.1684 |
| unroll630_gn | 252 | 4.6053 | 2.5309 | 3.0943 |

## results/stress_test_L60 (`plans.db`)
- Table `plans` (2016 rows): `['shape', 'method', 'variant', 'seed', 'n_init', 'n_iters', 'walk_len', 'E_truth', 'E_init_best', 'E_ref_best', 'path_len', 'seconds', 'iters', 'conv', 'conv_exec', 'segment']`

| method | N | E_truth | path_len | seconds |
|---|---|---|---|---|
| cgreedy | 252 | 7.5278 | 3.7818 | 0.1102 |
| dit630 | 252 | 4.2107 | 3.6772 | 2.7989 |
| linadam | 252 | 4.0046 | 3.2524 | 1.6437 |
| linray | 252 | 39.7227 | 5.8071 | 0.0146 |
| lintsvec | 252 | 5.9167 | 4.2299 | 1.8612 |
| smc | 252 | 2.6869 | 5.2430 | 0.0397 |
| tsp_fill | 252 | 13.3123 | 1.7630 | 0.1052 |
| unet630 | 252 | 3.9154 | 3.4990 | 3.2400 |

## plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08 (`exploration_comparison.db`)
- **Meta:** `{'n_variants': '7', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '5.2', 'cutoff': '0.2', 'K': '10', 'w_plane': '1000.0'}`
- **Runs:** 4200, **Shapes:** 25, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `ak` | `lintsvec` | 175 | 2.133 | 0.0879 | 0.943 | 26.15 | 16.0 |
| `ak` | `nooffset200` | 175 | 2.224 | 0.0852 | 0.929 | 21.49 | 30.0 |
| `ak` | `dits_old` | 175 | 2.443 | 0.0826 | 0.945 | 25.38 | 27.4 |
| `ak` | `dit630` | 175 | 2.569 | 0.0828 | 0.938 | 25.14 | 36.0 |
| `ak` | `gpgoal` | 175 | 2.590 | 0.1181 | 0.905 | 25.35 | 7.0 |
| `ak` | `linadam` | 175 | 2.593 | 0.0860 | 0.951 | 25.82 | 11.8 |
| `ak` | `unet630` | 175 | 2.741 | 0.0836 | 0.944 | 25.99 | 41.8 |
| `ak` | `tsp_fill` | 175 | 3.531 | 0.0859 | 0.957 | 25.24 | 8.3 |
| `ak` | `linray` | 175 | 4.549 | 0.1105 | 0.868 | 24.78 | 7.0 |
| `ak` | `selfsup` | 175 | 4.829 | 0.0993 | 0.852 | 20.02 | 14.1 |
| `ak` | `lawn` | 175 | 7.818 | 0.0934 | 0.957 | 26.79 | 7.0 |
| `ak` | `rw` | 175 | 25.641 | 0.1649 | 0.691 | 24.54 | 10.4 |
| `rbf` | `lintsvec` | 175 | 3.562 | 0.1438 | 0.946 | 27.24 | 7.9 |
| `rbf` | `nooffset200` | 175 | 3.906 | 0.1401 | 0.935 | 23.31 | 24.3 |
| `rbf` | `gpgoal` | 175 | 4.019 | 0.2138 | 0.865 | 25.34 | 0.4 |
| `rbf` | `linadam` | 175 | 4.037 | 0.1347 | 0.954 | 26.58 | 5.3 |
| `rbf` | `dits_old` | 175 | 4.212 | 0.1335 | 0.948 | 27.28 | 21.5 |
| `rbf` | `dit630` | 175 | 4.508 | 0.1374 | 0.937 | 26.88 | 29.6 |
| `rbf` | `unet630` | 175 | 4.554 | 0.1369 | 0.948 | 28.00 | 35.5 |
| `rbf` | `tsp_fill` | 175 | 4.986 | 0.1484 | 0.953 | 25.34 | 1.5 |
| `rbf` | `linray` | 175 | 5.424 | 0.2053 | 0.835 | 24.79 | 0.4 |
| `rbf` | `selfsup` | 175 | 5.937 | 0.1801 | 0.853 | 20.98 | 6.8 |
| `rbf` | `lawn` | 175 | 7.818 | 0.1442 | 0.957 | 26.79 | 0.4 |
| `rbf` | `rw` | 175 | 25.641 | 0.2279 | 0.691 | 24.54 | 3.7 |

## plots/exploration_comparison_showcase25_L40_with_isvgd (`exploration_comparison_showcase25_L40_with_isvgd.db`)
- **Meta:** `{'n_variants': '7', 'n_rounds': '5', 'n_init': '2', 'n_iters': '25', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '4.0', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 2625, **Shapes:** 25, **n_iters:** `[25, 500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `unet630_isvgd` | 175 | 1.301 | 0.0115 | 0.994 | 12.61 | 4.3 |
| `rbf` | `unet630` | 175 | 1.355 | 0.0115 | 0.994 | 12.50 | 3.4 |
| `rbf` | `dit630_isvgd` | 175 | 2.221 | 0.0115 | 0.995 | 14.25 | 5.7 |
| `rbf` | `dit630` | 175 | 2.294 | 0.0115 | 0.995 | 14.21 | 5.3 |
| `rbf` | `lintsvec_full` | 175 | 2.580 | 0.0115 | 0.998 | 18.00 | 4.7 |
| `rbf` | `linadam_full` | 175 | 2.704 | 0.0115 | 0.995 | 15.02 | 4.1 |
| `rbf` | `smc` | 175 | 2.742 | 0.0115 | 0.997 | 18.50 | 0.4 |
| `rbf` | `cgreedy` | 175 | 4.095 | 0.0115 | 1.000 | 14.66 | 1.0 |
| `rbf` | `lintsvec` | 175 | 4.325 | 0.0115 | 0.997 | 18.39 | 0.4 |
| `rbf` | `tsp_fill` | 175 | 5.598 | 0.0115 | 0.975 | 8.33 | 0.6 |
| `rbf` | `tsp` | 175 | 6.109 | 0.0115 | 0.942 | 5.85 | 0.6 |
| `rbf` | `gpgoal` | 175 | 8.223 | 0.0115 | 0.987 | 19.43 | 0.2 |
| `rbf` | `lawn` | 175 | 40.672 | 0.0115 | 0.992 | 19.84 | 0.2 |
| `rbf` | `linray` | 175 | 49.525 | 0.0115 | 0.183 | 19.46 | 0.2 |
| `rbf` | `rw` | 175 | 65.846 | 0.0115 | 0.731 | 18.98 | 1.4 |

## plots/exploration_comparison_stress_L40_with_isvgd (`exploration_comparison_stress_L40_with_isvgd.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '2', 'n_iters': '25', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '4.0', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 3780, **Shapes:** 126, **n_iters:** `[25, 500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `unet630` | 252 | 2.096 | 0.0127 | 0.995 | 13.44 | 3.3 |
| `rbf` | `unet630_isvgd` | 252 | 2.099 | 0.0127 | 0.995 | 13.55 | 4.3 |
| `rbf` | `smc` | 252 | 2.389 | 0.0127 | 0.995 | 18.78 | 0.2 |
| `rbf` | `linadam_full` | 252 | 2.725 | 0.0127 | 0.995 | 14.69 | 4.1 |
| `rbf` | `dit630_isvgd` | 252 | 2.843 | 0.0127 | 0.996 | 14.54 | 5.8 |
| `rbf` | `dit630` | 252 | 2.917 | 0.0127 | 0.996 | 14.60 | 5.3 |
| `rbf` | `lintsvec_full` | 252 | 3.987 | 0.0127 | 0.999 | 17.48 | 4.5 |
| `rbf` | `cgreedy` | 252 | 4.950 | 0.0127 | 0.998 | 14.83 | 0.5 |
| `rbf` | `tsp_fill` | 252 | 6.533 | 0.0127 | 0.979 | 8.37 | 0.6 |
| `rbf` | `gpgoal` | 252 | 7.220 | 0.0127 | 0.985 | 19.24 | 0.1 |
| `rbf` | `lintsvec` | 252 | 7.342 | 0.0127 | 0.996 | 17.95 | 0.3 |
| `rbf` | `tsp` | 252 | 7.407 | 0.0127 | 0.958 | 6.54 | 0.6 |
| `rbf` | `lawn` | 252 | 50.776 | 0.0127 | 0.992 | 19.84 | 0.1 |
| `rbf` | `linray` | 252 | 60.019 | 0.0127 | 0.174 | 19.46 | 0.1 |
| `rbf` | `rw` | 252 | 74.899 | 0.0127 | 0.722 | 18.98 | 1.4 |

## plots/exploration_comparison_stress_active (`complete_ak.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 3780, **Shapes:** 126, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `ak` | `gpgoal` | 252 | 29.751 | 0.0939 | 0.940 | 29.80 | 4.4 |
| `ak` | `lintsvec` | 252 | 31.880 | 0.0561 | 0.999 | 33.82 | 9.2 |
| `ak` | `selfsup` | 252 | 32.228 | 0.0553 | 0.998 | 29.45 | 9.3 |
| `ak` | `tsp` | 252 | 32.459 | 0.0843 | 0.876 | 10.65 | 5.3 |
| `ak` | `unet630` | 252 | 32.611 | 0.0557 | 0.998 | 30.80 | 18.1 |
| `ak` | `old500` | 252 | 32.896 | 0.0561 | 0.998 | 30.69 | 18.0 |
| `ak` | `dit630` | 252 | 33.209 | 0.0558 | 0.999 | 30.13 | 14.5 |
| `ak` | `smc` | 252 | 34.125 | 0.0577 | 0.997 | 29.58 | 4.6 |
| `ak` | `linadam` | 252 | 35.051 | 0.0570 | 0.997 | 27.20 | 8.6 |
| `ak` | `tsp_fill` | 252 | 36.121 | 0.0609 | 0.978 | 23.00 | 5.3 |
| `ak` | `linray` | 252 | 41.005 | 0.0793 | 0.781 | 29.87 | 4.4 |
| `ak` | `cgreedy` | 252 | 43.428 | 0.0587 | 0.999 | 28.68 | 5.2 |
| `ak` | `igreedy` | 252 | 44.935 | 0.0611 | 0.997 | 28.66 | 5.2 |
| `ak` | `lawn` | 252 | 46.986 | 0.0676 | 0.999 | 30.15 | 4.4 |
| `ak` | `rw` | 252 | 68.513 | 0.1044 | 0.834 | 28.94 | 5.7 |

## plots/exploration_comparison_stress_active (`exploration_comparison_stress_active.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 7560, **Shapes:** 126, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `ak` | `gpgoal` | 252 | 29.751 | 0.0939 | 0.940 | 29.80 | 4.4 |
| `ak` | `lintsvec` | 252 | 31.880 | 0.0561 | 0.999 | 33.82 | 9.2 |
| `ak` | `selfsup` | 252 | 32.228 | 0.0553 | 0.998 | 29.45 | 9.3 |
| `ak` | `tsp` | 252 | 32.459 | 0.0843 | 0.876 | 10.65 | 5.3 |
| `ak` | `unet630` | 252 | 32.611 | 0.0557 | 0.998 | 30.80 | 18.1 |
| `ak` | `old500` | 252 | 32.896 | 0.0561 | 0.998 | 30.69 | 18.0 |
| `ak` | `dit630` | 252 | 33.209 | 0.0558 | 0.999 | 30.13 | 14.5 |
| `ak` | `smc` | 252 | 34.125 | 0.0577 | 0.997 | 29.58 | 4.6 |
| `ak` | `linadam` | 252 | 35.051 | 0.0570 | 0.997 | 27.20 | 8.6 |
| `ak` | `tsp_fill` | 252 | 36.121 | 0.0609 | 0.978 | 23.00 | 5.3 |
| `ak` | `linray` | 252 | 41.005 | 0.0793 | 0.781 | 29.87 | 4.4 |
| `ak` | `cgreedy` | 252 | 43.428 | 0.0587 | 0.999 | 28.68 | 5.2 |
| `ak` | `igreedy` | 252 | 44.935 | 0.0611 | 0.997 | 28.66 | 5.2 |
| `ak` | `lawn` | 252 | 46.986 | 0.0676 | 0.999 | 30.15 | 4.4 |
| `ak` | `rw` | 252 | 68.513 | 0.1044 | 0.834 | 28.94 | 5.7 |
| `rbf` | `gpgoal` | 252 | 33.914 | 0.1620 | 0.928 | 29.83 | 0.1 |
| `rbf` | `tsp` | 252 | 37.841 | 0.1422 | 0.898 | 11.91 | 1.0 |
| `rbf` | `lintsvec` | 252 | 38.732 | 0.1026 | 1.000 | 35.76 | 4.9 |
| `rbf` | `old500` | 252 | 39.823 | 0.0989 | 0.999 | 30.84 | 13.4 |
| `rbf` | `unet630` | 252 | 39.938 | 0.0977 | 0.999 | 31.18 | 13.4 |
| `rbf` | `selfsup` | 252 | 40.361 | 0.0967 | 0.999 | 30.29 | 4.9 |
| `rbf` | `dit630` | 252 | 40.494 | 0.0964 | 0.998 | 30.43 | 9.9 |
| `rbf` | `linadam` | 252 | 42.099 | 0.0990 | 0.998 | 28.49 | 4.3 |
| `rbf` | `smc` | 252 | 42.119 | 0.0990 | 0.997 | 30.01 | 0.3 |
| `rbf` | `linray` | 252 | 42.965 | 0.1477 | 0.708 | 29.90 | 0.1 |
| `rbf` | `tsp_fill` | 252 | 44.581 | 0.1120 | 0.992 | 27.58 | 1.1 |
| `rbf` | `cgreedy` | 252 | 46.712 | 0.0997 | 0.999 | 28.62 | 1.0 |
| `rbf` | `lawn` | 252 | 46.986 | 0.1211 | 0.999 | 30.15 | 0.1 |
| `rbf` | `igreedy` | 252 | 50.014 | 0.0942 | 0.998 | 28.59 | 1.0 |
| `rbf` | `rw` | 252 | 68.513 | 0.1397 | 0.834 | 28.94 | 1.4 |

## plots/exploration_comparison_groups_active_rbf_all (`exploration_comparison_groups_active_rbf_all.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 1080, **Shapes:** 36, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `gpgoal` | 72 | 14.439 | 0.1804 | 0.971 | 29.79 | 0.1 |
| `rbf` | `tsp` | 72 | 17.611 | 0.1764 | 0.931 | 11.21 | 0.9 |
| `rbf` | `lintsvec` | 72 | 24.379 | 0.1126 | 1.000 | 35.27 | 4.5 |
| `rbf` | `unet630` | 72 | 25.988 | 0.1109 | 1.000 | 31.25 | 11.4 |
| `rbf` | `old500` | 72 | 26.268 | 0.1128 | 0.999 | 30.69 | 11.4 |
| `rbf` | `dit630` | 72 | 27.137 | 0.1115 | 1.000 | 30.29 | 9.0 |
| `rbf` | `selfsup` | 72 | 27.400 | 0.1121 | 0.999 | 30.06 | 4.5 |
| `rbf` | `linadam` | 72 | 28.106 | 0.1151 | 0.996 | 27.54 | 3.9 |
| `rbf` | `smc` | 72 | 28.128 | 0.1130 | 0.997 | 30.07 | 0.3 |
| `rbf` | `linray` | 72 | 28.626 | 0.1717 | 0.663 | 29.90 | 0.1 |
| `rbf` | `tsp_fill` | 72 | 31.640 | 0.1299 | 0.988 | 27.67 | 1.0 |
| `rbf` | `lawn` | 72 | 31.834 | 0.1380 | 1.000 | 30.15 | 0.1 |
| `rbf` | `cgreedy` | 72 | 34.639 | 0.1183 | 0.998 | 28.61 | 1.1 |
| `rbf` | `igreedy` | 72 | 37.534 | 0.1127 | 0.997 | 28.58 | 1.0 |
| `rbf` | `rw` | 72 | 54.738 | 0.1655 | 0.876 | 28.95 | 1.4 |

## plots/exploration_comparison_groups_active_ak_all (`exploration_comparison_groups_active_ak_all.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 1080, **Shapes:** 36, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `ak` | `gpgoal` | 72 | 12.245 | 0.1030 | 0.980 | 29.74 | 3.4 |
| `ak` | `tsp` | 72 | 18.106 | 0.1042 | 0.868 | 9.99 | 4.0 |
| `ak` | `lintsvec` | 72 | 19.182 | 0.0695 | 1.000 | 33.12 | 6.6 |
| `ak` | `old500` | 72 | 19.960 | 0.0690 | 0.999 | 30.28 | 13.9 |
| `ak` | `unet630` | 72 | 20.087 | 0.0688 | 0.999 | 30.32 | 14.0 |
| `ak` | `smc` | 72 | 20.275 | 0.0695 | 0.998 | 29.92 | 3.5 |
| `ak` | `selfsup` | 72 | 20.605 | 0.0680 | 0.999 | 29.62 | 6.7 |
| `ak` | `dit630` | 72 | 20.812 | 0.0689 | 1.000 | 29.64 | 10.0 |
| `ak` | `linadam` | 72 | 21.648 | 0.0708 | 0.997 | 25.95 | 6.1 |
| `ak` | `tsp_fill` | 72 | 24.827 | 0.0714 | 0.992 | 24.62 | 4.0 |
| `ak` | `linray` | 72 | 26.940 | 0.0947 | 0.731 | 29.89 | 3.4 |
| `ak` | `igreedy` | 72 | 29.683 | 0.0743 | 0.999 | 28.65 | 3.9 |
| `ak` | `cgreedy` | 72 | 30.287 | 0.0735 | 1.000 | 28.70 | 3.9 |
| `ak` | `lawn` | 72 | 31.834 | 0.0828 | 1.000 | 30.15 | 3.4 |
| `ak` | `rw` | 72 | 54.738 | 0.1168 | 0.876 | 28.95 | 4.3 |

## plots/exploration_comparison_screen_s0_ref (`exploration_comparison_screen_s0_ref.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `gpgoal` | 50 | 6.663 | 0.2243 | 0.909 | 29.80 | 0.2 |
| `rbf` | `lintsvec` | 50 | 8.340 | 0.1323 | 0.997 | 34.34 | 4.6 |
| `rbf` | `old500` | 50 | 8.873 | 0.1268 | 0.997 | 30.35 | 12.0 |
| `rbf` | `unet630` | 50 | 9.123 | 0.1235 | 0.997 | 30.17 | 12.0 |
| `rbf` | `linadam` | 50 | 9.680 | 0.1276 | 0.994 | 26.94 | 4.0 |
| `rbf` | `dit630` | 50 | 9.825 | 0.1252 | 0.997 | 29.90 | 9.4 |
| `rbf` | `tsp_fill` | 50 | 10.996 | 0.1401 | 0.991 | 28.18 | 1.1 |
| `rbf` | `linray` | 50 | 12.322 | 0.1878 | 0.696 | 29.89 | 0.2 |

## plots/exploration_comparison_screen_s10_gt_L35 (`exploration_comparison_screen_s10_gt_L35.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '2', 'n_iters': '25', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '3.5', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[25, 500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `smc` | 50 | 0.757 | 0.0188 | 0.961 | 17.38 | 0.2 |
| `rbf` | `linadam_full` | 50 | 0.833 | 0.0188 | 0.975 | 16.56 | 2.9 |
| `rbf` | `dit630` | 50 | 0.860 | 0.0188 | 0.973 | 16.81 | 3.8 |
| `rbf` | `unet630` | 50 | 0.970 | 0.0188 | 0.972 | 16.66 | 3.2 |
| `rbf` | `tsp_fill` | 50 | 0.971 | 0.0188 | 0.950 | 15.36 | 0.8 |
| `rbf` | `lintsvec_full` | 50 | 1.422 | 0.0188 | 0.976 | 17.36 | 3.4 |
| `rbf` | `lintsvec` | 50 | 1.545 | 0.0188 | 0.961 | 17.16 | 0.3 |
| `rbf` | `cgreedy` | 50 | 3.501 | 0.0188 | 0.974 | 16.76 | 0.4 |

## plots/exploration_comparison_screen_s11_gt_L40 (`exploration_comparison_screen_s11_gt_L40.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '2', 'n_iters': '25', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '4.0', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[25, 500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `dit630` | 50 | 0.610 | 0.0188 | 0.977 | 18.21 | 3.8 |
| `rbf` | `linadam_full` | 50 | 0.636 | 0.0188 | 0.976 | 18.01 | 2.9 |
| `rbf` | `unet630` | 50 | 0.638 | 0.0188 | 0.978 | 17.96 | 3.2 |
| `rbf` | `smc` | 50 | 0.869 | 0.0188 | 0.973 | 19.84 | 0.2 |
| `rbf` | `lintsvec_full` | 50 | 0.876 | 0.0188 | 0.984 | 19.57 | 3.4 |
| `rbf` | `tsp_fill` | 50 | 1.061 | 0.0188 | 0.960 | 16.54 | 0.8 |
| `rbf` | `lintsvec` | 50 | 1.408 | 0.0188 | 0.968 | 19.32 | 0.3 |
| `rbf` | `cgreedy` | 50 | 2.824 | 0.0188 | 0.980 | 18.97 | 0.5 |

## plots/exploration_comparison_screen_s12_gt_L50 (`exploration_comparison_screen_s12_gt_L50.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '2', 'n_iters': '25', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '5.0', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[25, 500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `dit630` | 50 | 0.488 | 0.0188 | 0.981 | 19.45 | 3.8 |
| `rbf` | `unet630` | 50 | 0.498 | 0.0188 | 0.981 | 19.21 | 3.2 |
| `rbf` | `lintsvec_full` | 50 | 0.528 | 0.0188 | 0.987 | 23.23 | 3.4 |
| `rbf` | `smc` | 50 | 0.611 | 0.0188 | 0.984 | 24.73 | 0.2 |
| `rbf` | `linadam_full` | 50 | 0.648 | 0.0188 | 0.981 | 20.02 | 3.0 |
| `rbf` | `tsp_fill` | 50 | 0.964 | 0.0188 | 0.972 | 18.31 | 0.8 |
| `rbf` | `lintsvec` | 50 | 1.719 | 0.0188 | 0.974 | 22.80 | 0.3 |
| `rbf` | `cgreedy` | 50 | 2.767 | 0.0188 | 0.988 | 23.39 | 0.6 |

## plots/exploration_comparison_screen_s13_as_L40 (`exploration_comparison_screen_s13_as_L40.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '4.0', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `tsp_fill` | 50 | 7.366 | 0.1675 | 0.956 | 19.15 | 1.1 |
| `rbf` | `unet630` | 50 | 7.844 | 0.1397 | 0.988 | 19.94 | 13.2 |
| `rbf` | `dit630` | 50 | 8.418 | 0.1359 | 0.984 | 19.94 | 9.9 |
| `rbf` | `lintsvec` | 50 | 9.097 | 0.1433 | 0.976 | 19.93 | 4.8 |
| `rbf` | `smc` | 50 | 9.820 | 0.1428 | 0.962 | 19.91 | 0.2 |
| `rbf` | `linadam` | 50 | 10.919 | 0.1340 | 0.977 | 19.88 | 4.3 |
| `rbf` | `gpgoal` | 50 | 11.027 | 0.2454 | 0.843 | 19.59 | 0.1 |
| `rbf` | `cgreedy` | 50 | 14.052 | 0.1431 | 0.983 | 19.11 | 0.6 |

## plots/exploration_comparison_screen_s14_as_L50 (`exploration_comparison_screen_s14_as_L50.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '5.0', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `lintsvec` | 50 | 7.511 | 0.1349 | 0.990 | 24.90 | 4.8 |
| `rbf` | `dit630` | 50 | 8.539 | 0.1287 | 0.994 | 24.92 | 9.9 |
| `rbf` | `unet630` | 50 | 8.591 | 0.1279 | 0.995 | 24.90 | 13.2 |
| `rbf` | `tsp_fill` | 50 | 8.904 | 0.1525 | 0.982 | 23.70 | 1.1 |
| `rbf` | `gpgoal` | 50 | 9.288 | 0.2221 | 0.877 | 24.46 | 0.1 |
| `rbf` | `linadam` | 50 | 9.813 | 0.1241 | 0.991 | 24.03 | 4.3 |
| `rbf` | `smc` | 50 | 9.972 | 0.1330 | 0.989 | 24.81 | 0.2 |
| `rbf` | `cgreedy` | 50 | 14.997 | 0.1358 | 0.996 | 23.67 | 0.8 |

## plots/exploration_comparison_screen_s15_as_L40_it25 (`exploration_comparison_screen_s15_as_L40_it25.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '25', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '4.0', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[25]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `tsp_fill` | 50 | 7.366 | 0.1675 | 0.956 | 19.15 | 1.1 |
| `rbf` | `linadam` | 50 | 8.460 | 0.1693 | 0.851 | 18.06 | 0.3 |
| `rbf` | `dit630` | 50 | 8.592 | 0.1351 | 0.987 | 19.96 | 5.6 |
| `rbf` | `unet630` | 50 | 8.647 | 0.1322 | 0.984 | 19.95 | 8.9 |
| `rbf` | `lintsvec` | 50 | 9.134 | 0.1423 | 0.980 | 19.84 | 0.4 |
| `rbf` | `smc` | 50 | 9.820 | 0.1428 | 0.962 | 19.91 | 0.2 |
| `rbf` | `gpgoal` | 50 | 11.027 | 0.2454 | 0.843 | 19.59 | 0.1 |
| `rbf` | `cgreedy` | 50 | 14.052 | 0.1431 | 0.983 | 19.11 | 0.6 |

## plots/exploration_comparison_screen_s1_bud (`exploration_comparison_screen_s1_bud.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `gpgoal` | 50 | 6.663 | 0.2243 | 0.909 | 29.80 | 0.3 |
| `rbf` | `lintsvec` | 50 | 8.015 | 0.1318 | 0.995 | 30.23 | 4.6 |
| `rbf` | `old500` | 50 | 8.948 | 0.1262 | 0.996 | 29.14 | 12.1 |
| `rbf` | `unet630` | 50 | 9.004 | 0.1252 | 0.996 | 29.05 | 12.0 |
| `rbf` | `dit630` | 50 | 9.496 | 0.1252 | 0.997 | 29.07 | 9.4 |
| `rbf` | `linadam` | 50 | 9.700 | 0.1273 | 0.994 | 26.96 | 4.0 |
| `rbf` | `tsp_fill` | 50 | 10.996 | 0.1401 | 0.991 | 28.18 | 1.2 |
| `rbf` | `linray` | 50 | 12.322 | 0.1878 | 0.696 | 29.89 | 0.2 |

## plots/exploration_comparison_screen_s2_bud_it25 (`exploration_comparison_screen_s2_bud_it25.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '25', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[25]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `gpgoal` | 50 | 6.663 | 0.2243 | 0.909 | 29.80 | 0.3 |
| `rbf` | `lintsvec` | 50 | 7.897 | 0.1309 | 0.994 | 28.39 | 0.4 |
| `rbf` | `old500` | 50 | 9.593 | 0.1310 | 0.993 | 25.85 | 8.4 |
| `rbf` | `unet630` | 50 | 9.676 | 0.1255 | 0.995 | 26.83 | 8.4 |
| `rbf` | `linadam` | 50 | 9.945 | 0.2040 | 0.796 | 25.79 | 0.4 |
| `rbf` | `dit630` | 50 | 10.283 | 0.1253 | 0.993 | 26.81 | 5.2 |
| `rbf` | `tsp_fill` | 50 | 10.996 | 0.1401 | 0.991 | 28.18 | 1.2 |
| `rbf` | `linray` | 50 | 12.322 | 0.1878 | 0.696 | 29.89 | 0.2 |

## plots/exploration_comparison_screen_s3_ten_bud (`exploration_comparison_screen_s3_ten_bud.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `lintsvec` | 50 | 7.763 | 0.1282 | 0.995 | 30.22 | 4.4 |
| `rbf` | `unet630` | 50 | 8.827 | 0.1241 | 0.996 | 29.12 | 11.9 |
| `rbf` | `old500` | 50 | 8.898 | 0.1246 | 0.996 | 28.77 | 11.9 |
| `rbf` | `dit630` | 50 | 9.160 | 0.1189 | 0.996 | 28.99 | 9.0 |
| `rbf` | `tsp_fill` | 50 | 9.417 | 0.1539 | 0.976 | 24.65 | 1.0 |
| `rbf` | `linadam` | 50 | 9.625 | 0.1254 | 0.994 | 26.95 | 3.9 |
| `rbf` | `gpgoal` | 50 | 10.854 | 0.2246 | 0.868 | 29.69 | 0.2 |
| `rbf` | `linray` | 50 | 12.261 | 0.1753 | 0.707 | 29.90 | 0.2 |

## plots/exploration_comparison_screen_s4_half_bud (`exploration_comparison_screen_s4_half_bud.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `lintsvec` | 50 | 9.213 | 0.0812 | 0.991 | 29.54 | 4.4 |
| `rbf` | `old500` | 50 | 9.782 | 0.0787 | 0.993 | 26.32 | 11.9 |
| `rbf` | `unet630` | 50 | 9.816 | 0.0768 | 0.994 | 27.29 | 11.9 |
| `rbf` | `linadam` | 50 | 10.010 | 0.0785 | 0.989 | 24.46 | 3.8 |
| `rbf` | `dit630` | 50 | 10.024 | 0.0763 | 0.993 | 26.78 | 8.9 |
| `rbf` | `gpgoal` | 50 | 11.385 | 0.0974 | 0.965 | 29.87 | 0.2 |
| `rbf` | `linray` | 50 | 12.714 | 0.1361 | 0.712 | 29.83 | 0.2 |
| `rbf` | `tsp_fill` | 50 | 20.590 | 0.0715 | 0.989 | 27.52 | 1.1 |

## plots/exploration_comparison_screen_s5_gt_bud (`exploration_comparison_screen_s5_gt_bud.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `unet630` | 50 | 0.524 | 0.0188 | 0.991 | 23.60 | 11.6 |
| `rbf` | `old500` | 50 | 0.558 | 0.0188 | 0.990 | 23.35 | 11.7 |
| `rbf` | `linadam` | 50 | 0.569 | 0.0188 | 0.987 | 22.56 | 3.9 |
| `rbf` | `dit630` | 50 | 0.596 | 0.0188 | 0.991 | 24.09 | 9.3 |
| `rbf` | `lintsvec` | 50 | 0.613 | 0.0188 | 0.991 | 26.35 | 4.5 |
| `rbf` | `tsp_fill` | 50 | 1.000 | 0.0188 | 0.981 | 19.58 | 1.0 |
| `rbf` | `gpgoal` | 50 | 3.459 | 0.0188 | 0.962 | 29.73 | 0.2 |
| `rbf` | `linray` | 50 | 8.082 | 0.0188 | 0.596 | 29.81 | 0.2 |

## plots/exploration_comparison_screen_s6_gt_bud_it25 (`exploration_comparison_screen_s6_gt_bud_it25.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '25', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[25]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `unet630` | 50 | 0.512 | 0.0188 | 0.985 | 19.84 | 7.7 |
| `rbf` | `dit630` | 50 | 0.513 | 0.0188 | 0.984 | 19.79 | 5.1 |
| `rbf` | `old500` | 50 | 0.615 | 0.0188 | 0.979 | 18.33 | 7.7 |
| `rbf` | `tsp_fill` | 50 | 1.000 | 0.0188 | 0.981 | 19.58 | 1.0 |
| `rbf` | `lintsvec` | 50 | 1.373 | 0.0188 | 0.987 | 25.55 | 0.4 |
| `rbf` | `linadam` | 50 | 3.340 | 0.0188 | 0.805 | 23.70 | 0.3 |
| `rbf` | `gpgoal` | 50 | 3.459 | 0.0188 | 0.962 | 29.73 | 0.2 |
| `rbf` | `linray` | 50 | 8.082 | 0.0188 | 0.596 | 29.81 | 0.2 |

## plots/exploration_comparison_screen_s7_gt_bud_it0 (`exploration_comparison_screen_s7_gt_bud_it0.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '0', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[0]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `unet630` | 50 | 0.517 | 0.0188 | 0.972 | 18.86 | 8.3 |
| `rbf` | `dit630` | 50 | 0.545 | 0.0188 | 0.975 | 19.02 | 5.0 |
| `rbf` | `tsp_fill` | 50 | 1.000 | 0.0188 | 0.981 | 19.58 | 1.2 |
| `rbf` | `old500` | 50 | 1.297 | 0.0188 | 0.942 | 15.98 | 8.3 |
| `rbf` | `gpgoal` | 50 | 3.459 | 0.0188 | 0.962 | 29.73 | 0.2 |
| `rbf` | `linadam` | 50 | 7.944 | 0.0188 | 0.593 | 28.12 | 0.2 |
| `rbf` | `lintsvec` | 50 | 7.944 | 0.0188 | 0.593 | 28.12 | 0.2 |
| `rbf` | `linray` | 50 | 8.082 | 0.0188 | 0.596 | 29.81 | 0.3 |

## plots/exploration_comparison_screen_s8_gt_bud_it25_c2 (`exploration_comparison_screen_s8_gt_bud_it25_c2.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '2', 'n_iters': '25', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 600, **Shapes:** 25, **n_iters:** `[25, 500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `dit630` | 50 | 0.485 | 0.0188 | 0.981 | 19.50 | 5.0 |
| `rbf` | `unet630` | 50 | 0.489 | 0.0188 | 0.982 | 19.34 | 3.5 |
| `rbf` | `smc` | 50 | 0.499 | 0.0188 | 0.991 | 29.99 | 0.3 |
| `rbf` | `linadam_full` | 50 | 0.569 | 0.0188 | 0.987 | 22.56 | 3.0 |
| `rbf` | `old500` | 50 | 0.594 | 0.0188 | 0.980 | 18.27 | 3.5 |
| `rbf` | `lintsvec_full` | 50 | 0.613 | 0.0188 | 0.991 | 26.35 | 3.3 |
| `rbf` | `tsp_fill` | 50 | 1.000 | 0.0188 | 0.981 | 19.58 | 1.0 |
| `rbf` | `lintsvec` | 50 | 1.360 | 0.0188 | 0.981 | 24.42 | 0.4 |
| `rbf` | `cgreedy` | 50 | 2.996 | 0.0188 | 0.994 | 27.82 | 0.7 |
| `rbf` | `gpgoal` | 50 | 3.459 | 0.0188 | 0.962 | 29.73 | 0.2 |
| `rbf` | `linadam` | 50 | 22.165 | 0.0188 | 0.325 | 20.64 | 0.3 |
| `rbf` | `linray` | 50 | 28.673 | 0.0188 | 0.192 | 29.35 | 0.2 |

## plots/exploration_comparison_screen_s9_gt (`exploration_comparison_screen_s9_gt.db`)
- **Meta:** `{'n_variants': '2', 'n_rounds': '5', 'n_init': '8', 'n_iters': '500', 'kappa0': '1.0', 'kappa1': '0.05', 'walk_len': '6.1', 'cutoff': '0.2', 'gt_support': '0.05', 'hi_levels': '[0.5, 0.75]'}`
- **Runs:** 400, **Shapes:** 25, **n_iters:** `[500]`

| Kernel | Method | N | E_truth | belief_rmse | swept06 | path_len | sec |
|---|---|---:|---:|---:|---:|---:|---:|
| `rbf` | `unet630` | 50 | 0.520 | 0.0188 | 0.991 | 23.67 | 11.6 |
| `rbf` | `lintsvec` | 50 | 0.554 | 0.0188 | 0.992 | 27.02 | 4.5 |
| `rbf` | `old500` | 50 | 0.563 | 0.0188 | 0.990 | 23.37 | 11.6 |
| `rbf` | `linadam` | 50 | 0.569 | 0.0188 | 0.987 | 22.56 | 3.9 |
| `rbf` | `dit630` | 50 | 0.593 | 0.0188 | 0.991 | 24.16 | 9.1 |
| `rbf` | `tsp_fill` | 50 | 1.000 | 0.0188 | 0.981 | 19.58 | 1.0 |
| `rbf` | `gpgoal` | 50 | 3.459 | 0.0188 | 0.962 | 29.73 | 0.2 |
| `rbf` | `linray` | 50 | 8.082 | 0.0188 | 0.596 | 29.81 | 0.2 |

