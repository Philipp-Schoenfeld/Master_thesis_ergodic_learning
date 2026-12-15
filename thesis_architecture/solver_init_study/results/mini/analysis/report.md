# Solver initialisation study — analysis `mini`

260 result rows, 1260 trace rows, experiments: ['W1', 'W2', 'W7', 'W8'].

## W1 — Initialisation dependence

1 targets × 4 inits × 6 optimisers × 3 seeds = 63 runs (swarm solvers: best particle).

Median over targets: eta2 = share of variance between inits (within solver x target), worst/best = worst / best init (medians over seeds), Spearman = rank correlation initial -> final Hellinger, fail = share of runs with Hellinger > i.i.d. floor + 0.1.

| solver     |   eta2_hel |   eta2_logerg |   worst_best_hel |   worst_best_erg |   spearman |   fail_rate |
|:-----------|-----------:|--------------:|-----------------:|-----------------:|-----------:|------------:|
| fourier_gd |      0.998 |         0.998 |            2.392 |          329.387 |      0.972 |       1     |
| fourier_gn |      0.517 |         0.413 |            1.096 |            1.306 |     -0.35  |       0     |
| kernel_erg |      0.999 |         0.996 |            2.961 |          102.453 |      0.917 |       1     |
| ce         |      0.938 |         0.98  |            1.647 |           66.376 |      0.685 |       1     |
| tsvec      |      0.151 |         0.903 |            1.049 |            1.648 |     -0.283 |       0     |
| sun_stein  |      0.997 |         0.999 |            1.982 |           26.055 |      0.933 |       0.667 |

Fail rate by init group:

| solver     |   literature |   generic |   informed |   extreme |
|:-----------|-------------:|----------:|-----------:|----------:|
| ce         |            1 |       nan |          1 |         1 |
| fourier_gd |            1 |       nan |          1 |         1 |
| fourier_gn |            0 |       nan |          0 |         0 |
| kernel_erg |            1 |       nan |          1 |         1 |
| sun_stein  |            1 |       nan |          0 |         1 |
| tsvec      |            0 |       nan |          0 |         0 |

Share of missed modes / sectors (< 50 % of their time) on the multimodal W1 targets (quad4, gmm6, sun_gmm3, blobs, ring), by init group:

| solver     |   literature |   generic |   informed |   extreme |
|:-----------|-------------:|----------:|-----------:|----------:|
| fourier_gd |            0 |       nan |          0 |     0.667 |
| fourier_gn |            0 |       nan |          0 |     0     |
| kernel_erg |            0 |       nan |          0 |     1     |
| ce         |            0 |       nan |          0 |     0.333 |
| tsvec      |            0 |       nan |          0 |     0     |
| sun_stein  |            0 |       nan |          0 |     0.556 |

## W2 — Missed modes

Share of runs in which the far mode gets < 50 % of its time (init `near_line`, columns = distance of the far mode from the init):

| solver     |   0.15 |   0.6 |
|:-----------|-------:|------:|
| fourier_gn |      0 |     0 |

## W3 — Convergence cost

epsilon criterion: Hellinger <= i.i.d. floor + 0.1. Share reached / median iterations / median time [s] to epsilon (runs that reach it), by init group:

| solver     |   ('reached', 'extreme') |   ('reached', 'informed') |   ('reached', 'literature') |   ('it_median', 'extreme') |   ('it_median', 'informed') |   ('it_median', 'literature') |   ('time_median', 'extreme') |   ('time_median', 'informed') |   ('time_median', 'literature') |
|:-----------|-------------------------:|--------------------------:|----------------------------:|---------------------------:|----------------------------:|------------------------------:|-----------------------------:|------------------------------:|--------------------------------:|
| fourier_gd |                        0 |                         0 |                           0 |                        nan |                         nan |                           nan |                       nan    |                        nan    |                          nan    |
| fourier_gn |                        1 |                         1 |                           1 |                         10 |                           5 |                             5 |                         0.1  |                          0.06 |                            0.06 |
| kernel_erg |                        0 |                         0 |                           0 |                        nan |                         nan |                           nan |                       nan    |                        nan    |                          nan    |
| ce         |                        0 |                         0 |                           0 |                        nan |                         nan |                           nan |                       nan    |                        nan    |                          nan    |
| tsvec      |                        1 |                         1 |                           1 |                         50 |                          35 |                            35 |                         0.57 |                          0.47 |                            0.44 |
| sun_stein  |                        0 |                         1 |                           0 |                        nan |                         100 |                           nan |                       nan    |                          0.63 |                          nan    |

## W7 — Symmetry and start position (SMC, HEDAC)

Path budget 8; `stall` = share of time steps without motion, `missed` = share of missed modes / arms / sectors, `axis_dev` = largest deviation from the mirror axis x = 0.5, `moved` = largest distance from the start:

| solver   | target   | init     |   delta |   stall |   missed |   hel |   axis_dev |   moved |
|:---------|:---------|:---------|--------:|--------:|---------:|------:|-----------:|--------:|
| smc      | quad4    | axis     |   0     |       0 |        0 | 0.418 |      0.4   |   0.81  |
| smc      | quad4    | axis     |   0     |       0 |        0 | 0.356 |      0.401 |   0.785 |
| smc      | quad4    | axis     |   0.001 |       0 |        0 | 0.345 |      0.404 |   0.76  |
| smc      | quad4    | axis     |   0.01  |       0 |        0 | 0.346 |      0.394 |   0.79  |
| smc      | quad4    | centre   |   0     |       1 |        1 | 0.984 |      0     |   0     |
| smc      | quad4    | centre   |   0     |       0 |        0 | 0.316 |      0.361 |   0.453 |
| smc      | quad4    | centre   |   0.001 |       0 |        0 | 0.322 |      0.402 |   0.457 |
| smc      | quad4    | centre   |   0.01  |       0 |        0 | 0.324 |      0.4   |   0.451 |
| smc      | quad4    | diagonal |   0     |       0 |        0 | 0.365 |      0.357 |   0.9   |
| smc      | quad4    | diagonal |   0     |       0 |        0 | 0.367 |      0.392 |   0.9   |
| smc      | quad4    | diagonal |   0.001 |       0 |        0 | 0.31  |      0.357 |   0.9   |
| smc      | quad4    | diagonal |   0.01  |       0 |        0 | 0.298 |      0.36  |   0.904 |
| smc      | quad4    | generic  |   0     |       0 |        0 | 0.308 |      0.397 |   0.824 |
| smc      | quad4    | generic  |   0     |       0 |        0 | 0.308 |      0.397 |   0.824 |
| smc      | quad4    | generic  |   0.001 |       0 |        0 | 0.309 |      0.397 |   0.825 |
| smc      | quad4    | generic  |   0.01  |       0 |        0 | 0.311 |      0.397 |   0.835 |

## W8 — Finite-horizon quality

Optimised trajectories vs. feedback controllers at equal path length (median over targets, inits, weights):

|                       |   hel_ratio |   opt_hel |   erg_ratio |   opt_erg |   jerk_fb |   jerk_opt |
|:----------------------|------------:|----------:|------------:|----------:|----------:|-----------:|
| ('smc', 'fourier_gn') |       0.496 |     0.265 |       3.485 |       0.1 |   5761.19 |       4564 |
