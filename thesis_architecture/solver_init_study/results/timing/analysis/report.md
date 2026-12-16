# Solver initialisation study — analysis `timing`

220 result rows, 3960 trace rows, experiments: ['W1'].

## W1 — Initialisation dependence

1 targets × 2 inits × 9 optimisers × 10 seeds = 180 runs (swarm solvers: best particle).

Median over targets: eta2 = share of variance between inits (within solver x target), worst/best = worst / best init (medians over seeds), Spearman = rank correlation initial -> final Hellinger, fail = share of runs with Hellinger > i.i.d. floor + 0.1.

| solver       |   eta2_hel |   eta2_logerg |   worst_best_hel |   worst_best_erg |   spearman |   fail_rate |
|:-------------|-----------:|--------------:|-----------------:|-----------------:|-----------:|------------:|
| fourier_gd   |      0.82  |         0.954 |            1.386 |            5.325 |      0.761 |        0.45 |
| fourier_gn   |      0.175 |         0.001 |            1.076 |            1.029 |      0.295 |        0    |
| kernel_erg   |      0.98  |         0.96  |            2.638 |           93.216 |      0.827 |        0.7  |
| mmd          |      0.961 |         0.994 |            2.254 |           77.157 |      0.783 |        0.5  |
| ce           |      0.43  |         0.712 |            1.146 |            2.985 |      0.408 |        0.1  |
| svgd         |      0.663 |         0.938 |            1.187 |            3.281 |      0.632 |        0.2  |
| tsvec        |      0.029 |         0.58  |            1.033 |            1.428 |      0.138 |        0    |
| sun_stein    |      0.232 |         0.786 |            1.037 |            4.524 |      0.268 |        0    |
| sun_sinkhorn |      0.227 |         0.227 |            1.026 |            1.169 |     -0.418 |        0    |

Fail rate by init group:

| solver       |   literature |   generic |   informed |   extreme |
|:-------------|-------------:|----------:|-----------:|----------:|
| ce           |          0   |       nan |        nan |       0.2 |
| fourier_gd   |          0   |       nan |        nan |       0.9 |
| fourier_gn   |          0   |       nan |        nan |       0   |
| kernel_erg   |          0.4 |       nan |        nan |       1   |
| mmd          |          0   |       nan |        nan |       1   |
| sun_sinkhorn |          0   |       nan |        nan |       0   |
| sun_stein    |          0   |       nan |        nan |       0   |
| svgd         |          0   |       nan |        nan |       0.4 |
| tsvec        |          0   |       nan |        nan |       0   |

Share of missed modes / sectors (< 50 % of their time) on the multimodal W1 targets (quad4, gmm6, sun_gmm3, blobs, ring), by init group:

| solver       |   literature |   generic |   informed |   extreme |
|:-------------|-------------:|----------:|-----------:|----------:|
| fourier_gd   |            0 |       nan |        nan |     0     |
| fourier_gn   |            0 |       nan |        nan |     0     |
| kernel_erg   |            0 |       nan |        nan |     0.667 |
| mmd          |            0 |       nan |        nan |     0.333 |
| ce           |            0 |       nan |        nan |     0     |
| svgd         |            0 |       nan |        nan |     0     |
| tsvec        |            0 |       nan |        nan |     0     |
| sun_stein    |            0 |       nan |        nan |     0     |
| sun_sinkhorn |            0 |       nan |        nan |     0     |

## W3 — Convergence cost

epsilon criterion: Hellinger <= i.i.d. floor + 0.1. Share reached / median iterations / median time [s] to epsilon (runs that reach it), by init group:

| solver       |   ('reached', 'extreme') |   ('reached', 'literature') |   ('it_median', 'extreme') |   ('it_median', 'literature') |   ('time_median', 'extreme') |   ('time_median', 'literature') |
|:-------------|-------------------------:|----------------------------:|---------------------------:|------------------------------:|-----------------------------:|--------------------------------:|
| fourier_gd   |                      0.1 |                         1   |                       1000 |                           300 |                         1.22 |                            0.67 |
| fourier_gn   |                      1   |                         1   |                         10 |                             5 |                         0.02 |                            0.13 |
| kernel_erg   |                      0   |                         0.6 |                        nan |                           650 |                       nan    |                            1.78 |
| mmd          |                      0   |                         1   |                        nan |                           650 |                       nan    |                            2.11 |
| ce           |                      0.8 |                         1   |                       1000 |                           250 |                         0.74 |                            0.24 |
| svgd         |                      0.6 |                         1   |                        725 |                           300 |                         1.17 |                            0.46 |
| tsvec        |                      1   |                         1   |                         50 |                            35 |                         0.09 |                            0.06 |
| sun_stein    |                      1   |                         1   |                        650 |                           200 |                         4.21 |                            1.56 |
| sun_sinkhorn |                      1   |                         1   |                        150 |                           100 |                         2.75 |                            1.86 |
