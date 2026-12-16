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
