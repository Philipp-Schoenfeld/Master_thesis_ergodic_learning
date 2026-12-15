# Solver initialisation study — analysis `main`

23556 result rows, 379224 trace rows, experiments: ['W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'W8'].

## W1 — Initialisation dependence

8 targets × 11 inits × 9 optimisers × 10 seeds = 7920 runs (swarm solvers: best particle).

Median over targets: eta2 = share of variance between inits (within solver x target), worst/best = worst / best init (medians over seeds), Spearman = rank correlation initial -> final Hellinger, fail = share of runs with Hellinger > i.i.d. floor + 0.1.

| solver       |   eta2_hel |   eta2_logerg |   worst_best_hel |   worst_best_erg |   spearman |   fail_rate |
|:-------------|-----------:|--------------:|-----------------:|-----------------:|-----------:|------------:|
| fourier_gd   |      0.904 |         0.897 |            1.599 |            8.719 |      0.745 |       0.16  |
| fourier_gn   |      0.472 |         0.283 |            1.19  |            1.602 |     -0.219 |       0     |
| kernel_erg   |      0.941 |         0.919 |            3.363 |          169.487 |      0.833 |       0.653 |
| mmd          |      0.954 |         0.923 |            2.989 |          234.784 |      0.676 |       0.286 |
| ce           |      0.733 |         0.845 |            1.863 |           23.011 |      0.66  |       0.164 |
| svgd         |      0.832 |         0.858 |            1.507 |            5.935 |      0.676 |       0.085 |
| tsvec        |      0.599 |         0.498 |            1.169 |            1.721 |     -0.173 |       0     |
| sun_stein    |      0.804 |         0.81  |            1.906 |           13.447 |      0.585 |       0.347 |
| sun_sinkhorn |      0.376 |         0.468 |            1.125 |            1.666 |      0.22  |       0.001 |

Fail rate by init group:

| solver       |   literature |   generic |   informed |   extreme |
|:-------------|-------------:|----------:|-----------:|----------:|
| ce           |        0.006 |     0.03  |      0     |     0.546 |
| fourier_gd   |        0.019 |     0.022 |      0     |     0.538 |
| fourier_gn   |        0     |     0     |      0     |     0     |
| kernel_erg   |        0.719 |     0.502 |      0.238 |     1     |
| mmd          |        0.144 |     0.05  |      0     |     0.871 |
| sun_sinkhorn |        0     |     0.002 |      0     |     0     |
| sun_stein    |        0.475 |     0.21  |      0.125 |     0.562 |
| svgd         |        0     |     0.01  |      0     |     0.296 |
| tsvec        |        0     |     0     |      0     |     0     |

Share of missed modes / sectors (< 50 % of their time) on the multimodal W1 targets (quad4, gmm6, sun_gmm3, blobs, ring), by init group:

| solver       |   literature |   generic |   informed |   extreme |
|:-------------|-------------:|----------:|-----------:|----------:|
| fourier_gd   |        0     |     0     |      0     |     0.008 |
| fourier_gn   |        0     |     0     |      0     |     0     |
| kernel_erg   |        0.119 |     0.063 |      0.017 |     0.515 |
| mmd          |        0.043 |     0.019 |      0     |     0.322 |
| ce           |        0     |     0.001 |      0     |     0.015 |
| svgd         |        0     |     0     |      0     |     0     |
| tsvec        |        0     |     0     |      0     |     0     |
| sun_stein    |        0.178 |     0.07  |      0     |     0.289 |
| sun_sinkhorn |        0     |     0     |      0     |     0     |

## W2 — Missed modes

Share of runs in which the far mode gets < 50 % of its time (init `near_line`, columns = distance of the far mode from the init):

| solver       |   0.15 |   0.3 |   0.45 |   0.6 |   0.7 |
|:-------------|-------:|------:|-------:|------:|------:|
| fourier_gd   |    0   |   0   |    0   |     0 |   0   |
| fourier_gn   |    0   |   0   |    0   |     0 |   0   |
| kernel_erg   |    0.4 |   0.7 |    0.8 |     1 |   1   |
| mmd          |    0   |   0.7 |    1   |     1 |   0.9 |
| ce           |    0   |   0   |    0   |     0 |   0   |
| svgd         |    0   |   0   |    0   |     0 |   0   |
| tsvec        |    0   |   0   |    0   |     0 |   0   |
| sun_stein    |    0   |   1   |    1   |     1 |   1   |
| sun_sinkhorn |    0   |   0   |    0   |     0 |   0   |

## W3 — Convergence cost

epsilon criterion: Hellinger <= i.i.d. floor + 0.1. Share reached / median iterations / median time [s] to epsilon (runs that reach it), by init group:

| solver       |   ('reached', 'extreme') |   ('reached', 'generic') |   ('reached', 'informed') |   ('reached', 'literature') |   ('it_median', 'extreme') |   ('it_median', 'generic') |   ('it_median', 'informed') |   ('it_median', 'literature') |   ('time_median', 'extreme') |   ('time_median', 'generic') |   ('time_median', 'informed') |   ('time_median', 'literature') |
|:-------------|-------------------------:|-------------------------:|--------------------------:|----------------------------:|---------------------------:|---------------------------:|----------------------------:|------------------------------:|-----------------------------:|-----------------------------:|------------------------------:|--------------------------------:|
| fourier_gd   |                     0.46 |                     0.98 |                      1    |                        0.98 |                        800 |                        200 |                         150 |                           400 |                         0.99 |                         0.26 |                          0.19 |                            0.49 |
| fourier_gn   |                     1    |                     1    |                      1    |                        1    |                         15 |                         10 |                           5 |                            10 |                         0.03 |                         0.02 |                          0.01 |                            0.02 |
| kernel_erg   |                     0    |                     0.5  |                      0.78 |                        0.28 |                        nan |                        300 |                         150 |                           650 |                       nan    |                         0.63 |                          0.33 |                            1.54 |
| mmd          |                     0.13 |                     0.95 |                      1    |                        0.86 |                        800 |                        200 |                         100 |                           500 |                         1.77 |                         0.43 |                          0.22 |                            1.13 |
| ce           |                     0.45 |                     0.97 |                      1    |                        0.99 |                       1000 |                        150 |                          75 |                           300 |                         0.68 |                         0.11 |                          0.05 |                            0.22 |
| svgd         |                     0.7  |                     0.99 |                      1    |                        1    |                        650 |                        200 |                         150 |                           300 |                         1    |                         0.31 |                          0.23 |                            0.46 |
| tsvec        |                     1    |                     1    |                      1    |                        1    |                         50 |                         35 |                          20 |                            35 |                         0.09 |                         0.06 |                          0.04 |                            0.06 |
| sun_stein    |                     0.44 |                     0.79 |                      0.88 |                        0.52 |                        650 |                        150 |                          75 |                           300 |                         3.7  |                         1.08 |                          0.49 |                            1.56 |
| sun_sinkhorn |                     1    |                     1    |                      1    |                        1    |                        150 |                        100 |                         100 |                           150 |                         2.51 |                         1.37 |                          1.31 |                            2.12 |

Scaling (time per iteration in ms, median; sun_gmm3 + A):

| param     | solver     |   value |   t_per_it_ms |   hel |   erg |   n |
|:----------|:-----------|--------:|--------------:|------:|------:|----:|
| K         | ce         |       5 |         0.685 | 0.372 | 0.579 |  12 |
| K         | ce         |      10 |         0.699 | 0.258 | 0.078 | 220 |
| K         | ce         |      16 |         0.679 | 0.228 | 0.068 |  12 |
| K         | ce         |      24 |         0.96  | 0.223 | 0.065 |  12 |
| K         | fourier_gd |       5 |         1.195 | 0.378 | 0.552 |  12 |
| K         | fourier_gd |      10 |         1.231 | 0.261 | 0.086 | 220 |
| K         | fourier_gd |      16 |         1.198 | 0.229 | 0.073 |  12 |
| K         | fourier_gd |      24 |         1.201 | 0.224 | 0.072 |  12 |
| K         | fourier_gn |       5 |         1.454 | 0.372 | 0.514 |  12 |
| K         | fourier_gn |      10 |         1.497 | 0.226 | 0.039 | 220 |
| K         | fourier_gn |      16 |         1.48  | 0.206 | 0.055 |  12 |
| K         | fourier_gn |      24 |         1.521 | 0.206 | 0.046 |  12 |
| K         | svgd       |       5 |         1.49  | 0.333 | 0.37  |  12 |
| K         | svgd       |      10 |         1.532 | 0.256 | 0.076 | 220 |
| K         | svgd       |      16 |         1.487 | 0.221 | 0.064 |  12 |
| K         | svgd       |      24 |         1.486 | 0.226 | 0.066 |  12 |
| K         | tsvec      |       5 |         1.709 | 0.358 | 0.456 |  12 |
| K         | tsvec      |      10 |         1.751 | 0.235 | 0.048 | 220 |
| K         | tsvec      |      16 |         1.688 | 0.208 | 0.055 |  12 |
| K         | tsvec      |      24 |         1.689 | 0.22  | 0.064 |  12 |
| nxi       | fourier_gn |      12 |         1.372 | 0.326 | 0.416 |  12 |
| nxi       | fourier_gn |      25 |         1.497 | 0.226 | 0.039 | 220 |
| nxi       | fourier_gn |      50 |         1.629 | 0.215 | 0.035 |  12 |
| nxi       | kernel_erg |      12 |         1.908 | 0.431 | 5.166 |  12 |
| nxi       | kernel_erg |      25 |         1.953 | 0.359 | 6.365 | 220 |
| nxi       | kernel_erg |      50 |         1.906 | 0.259 | 1.545 |  12 |
| nxi       | tsvec      |      12 |         1.615 | 0.343 | 0.404 |  12 |
| nxi       | tsvec      |      25 |         1.751 | 0.235 | 0.048 | 220 |
| nxi       | tsvec      |      50 |         1.853 | 0.225 | 0.038 |  12 |
| particles | svgd       |       4 |         1.491 | 0.254 | 0.067 |  30 |
| particles | svgd       |      16 |         1.532 | 0.256 | 0.076 | 220 |
| particles | svgd       |      64 |         1.566 | 0.247 | 0.062 |  30 |
| particles | tsvec      |       4 |         1.71  | 0.236 | 0.05  |  30 |
| particles | tsvec      |      16 |         1.751 | 0.235 | 0.048 | 220 |
| particles | tsvec      |      64 |         1.985 | 0.231 | 0.044 |  30 |

## W4 — Replanning

Median Hellinger vs. iteration budget in phase 2; `warm` = previous plan, `line_sun` = cold start, `tsp` = informed init:

|                                         |     0 |    10 |    50 |   100 |   300 |   1000 |
|:----------------------------------------|------:|------:|------:|------:|------:|-------:|
| ('ce', 'newmode', 'line_sun')           | 0.793 | 0.7   | 0.431 | 0.398 | 0.326 |  0.244 |
| ('ce', 'newmode', 'tsp')                | 0.501 | 0.415 | 0.336 | 0.323 | 0.288 |  0.261 |
| ('ce', 'newmode', 'warm')               | 0.45  | 0.464 | 0.323 | 0.303 | 0.27  |  0.239 |
| ('ce', 'shift', 'line_sun')             | 0.74  | 0.58  | 0.364 | 0.33  | 0.27  |  0.222 |
| ('ce', 'shift', 'tsp')                  | 0.46  | 0.383 | 0.311 | 0.3   | 0.269 |  0.243 |
| ('ce', 'shift', 'warm')                 | 0.4   | 0.261 | 0.228 | 0.223 | 0.22  |  0.22  |
| ('fourier_gd', 'newmode', 'line_sun')   | 0.793 | 0.793 | 0.735 | 0.539 | 0.317 |  0.259 |
| ('fourier_gd', 'newmode', 'tsp')        | 0.501 | 0.486 | 0.432 | 0.37  | 0.285 |  0.257 |
| ('fourier_gd', 'newmode', 'warm')       | 0.455 | 0.462 | 0.487 | 0.381 | 0.272 |  0.245 |
| ('fourier_gd', 'shift', 'line_sun')     | 0.74  | 0.709 | 0.598 | 0.476 | 0.31  |  0.239 |
| ('fourier_gd', 'shift', 'tsp')          | 0.46  | 0.451 | 0.387 | 0.34  | 0.287 |  0.245 |
| ('fourier_gd', 'shift', 'warm')         | 0.406 | 0.35  | 0.25  | 0.239 | 0.234 |  0.221 |
| ('fourier_gn', 'newmode', 'line_sun')   | 0.793 | 0.304 | 0.238 | 0.239 | 0.23  |  0.226 |
| ('fourier_gn', 'newmode', 'tsp')        | 0.501 | 0.248 | 0.241 | 0.241 | 0.238 |  0.239 |
| ('fourier_gn', 'newmode', 'warm')       | 0.438 | 0.267 | 0.223 | 0.221 | 0.222 |  0.221 |
| ('fourier_gn', 'shift', 'line_sun')     | 0.74  | 0.241 | 0.199 | 0.202 | 0.201 |  0.2   |
| ('fourier_gn', 'shift', 'tsp')          | 0.46  | 0.232 | 0.226 | 0.227 | 0.226 |  0.23  |
| ('fourier_gn', 'shift', 'warm')         | 0.375 | 0.202 | 0.198 | 0.199 | 0.196 |  0.201 |
| ('kernel_erg', 'newmode', 'line_sun')   | 0.793 | 0.779 | 0.69  | 0.628 | 0.447 |  0.35  |
| ('kernel_erg', 'newmode', 'tsp')        | 0.501 | 0.458 | 0.386 | 0.334 | 0.291 |  0.275 |
| ('kernel_erg', 'newmode', 'warm')       | 0.474 | 0.466 | 0.456 | 0.428 | 0.368 |  0.311 |
| ('kernel_erg', 'shift', 'line_sun')     | 0.74  | 0.718 | 0.608 | 0.527 | 0.418 |  0.319 |
| ('kernel_erg', 'shift', 'tsp')          | 0.46  | 0.429 | 0.377 | 0.346 | 0.3   |  0.267 |
| ('kernel_erg', 'shift', 'warm')         | 0.473 | 0.428 | 0.337 | 0.309 | 0.295 |  0.279 |
| ('mmd', 'newmode', 'line_sun')          | 0.793 | 0.772 | 0.675 | 0.566 | 0.391 |  0.272 |
| ('mmd', 'newmode', 'tsp')               | 0.501 | 0.46  | 0.361 | 0.305 | 0.268 |  0.258 |
| ('mmd', 'newmode', 'warm')              | 0.459 | 0.455 | 0.449 | 0.445 | 0.438 |  0.277 |
| ('mmd', 'shift', 'line_sun')            | 0.74  | 0.709 | 0.574 | 0.467 | 0.349 |  0.236 |
| ('mmd', 'shift', 'tsp')                 | 0.46  | 0.428 | 0.352 | 0.285 | 0.244 |  0.232 |
| ('mmd', 'shift', 'warm')                | 0.408 | 0.361 | 0.255 | 0.244 | 0.228 |  0.216 |
| ('sun_sinkhorn', 'newmode', 'line_sun') | 0.793 | 0.624 | 0.556 | 0.285 | 0.193 |  0.163 |
| ('sun_sinkhorn', 'newmode', 'tsp')      | 0.501 | 0.425 | 0.257 | 0.222 | 0.183 |  0.158 |
| ('sun_sinkhorn', 'newmode', 'warm')     | 0.438 | 0.519 | 0.461 | 0.214 | 0.174 |  0.151 |
| ('sun_sinkhorn', 'shift', 'line_sun')   | 0.74  | 0.614 | 0.595 | 0.343 | 0.163 |  0.143 |
| ('sun_sinkhorn', 'shift', 'tsp')        | 0.46  | 0.457 | 0.52  | 0.245 | 0.162 |  0.147 |
| ('sun_sinkhorn', 'shift', 'warm')       | 0.384 | 0.46  | 0.527 | 0.179 | 0.148 |  0.136 |
| ('sun_stein', 'newmode', 'line_sun')    | 0.793 | 0.64  | 0.524 | 0.514 | 0.476 |  0.447 |
| ('sun_stein', 'newmode', 'tsp')         | 0.501 | 0.429 | 0.358 | 0.342 | 0.313 |  0.266 |
| ('sun_stein', 'newmode', 'warm')        | 0.462 | 0.457 | 0.457 | 0.455 | 0.451 |  0.441 |
| ('sun_stein', 'shift', 'line_sun')      | 0.74  | 0.581 | 0.405 | 0.372 | 0.309 |  0.228 |
| ('sun_stein', 'shift', 'tsp')           | 0.46  | 0.424 | 0.362 | 0.338 | 0.282 |  0.235 |
| ('sun_stein', 'shift', 'warm')          | 0.421 | 0.412 | 0.39  | 0.366 | 0.289 |  0.224 |
| ('svgd', 'newmode', 'line_sun')         | 0.794 | 0.788 | 0.724 | 0.492 | 0.297 |  0.254 |
| ('svgd', 'newmode', 'tsp')              | 0.494 | 0.481 | 0.424 | 0.362 | 0.277 |  0.253 |
| ('svgd', 'newmode', 'warm')             | 0.451 | 0.458 | 0.476 | 0.374 | 0.263 |  0.243 |
| ('svgd', 'shift', 'line_sun')           | 0.731 | 0.707 | 0.584 | 0.453 | 0.271 |  0.231 |
| ('svgd', 'shift', 'tsp')                | 0.458 | 0.448 | 0.38  | 0.335 | 0.275 |  0.236 |
| ('svgd', 'shift', 'warm')               | 0.398 | 0.344 | 0.245 | 0.228 | 0.226 |  0.217 |
| ('tsvec', 'newmode', 'line_sun')        | 0.794 | 0.562 | 0.272 | 0.24  | 0.231 |  0.229 |
| ('tsvec', 'newmode', 'tsp')             | 0.494 | 0.379 | 0.282 | 0.268 | 0.264 |  0.261 |
| ('tsvec', 'newmode', 'warm')            | 0.442 | 0.305 | 0.242 | 0.226 | 0.226 |  0.22  |
| ('tsvec', 'shift', 'line_sun')          | 0.731 | 0.511 | 0.247 | 0.223 | 0.214 |  0.203 |
| ('tsvec', 'shift', 'tsp')               | 0.458 | 0.369 | 0.27  | 0.251 | 0.24  |  0.239 |
| ('tsvec', 'shift', 'warm')              | 0.375 | 0.232 | 0.2   | 0.2   | 0.199 |  0.2   |

Abrupt change (new mode with 30 % of the mass): time / mass of the new mode (median) and share of runs that miss it (< 0.5):

| solver       |   ('median', 'line_sun') |   ('median', 'tsp') |   ('median', 'warm') |   ('missed', 'line_sun') |   ('missed', 'tsp') |   ('missed', 'warm') |
|:-------------|-------------------------:|--------------------:|---------------------:|-------------------------:|--------------------:|---------------------:|
| fourier_gd   |                    0.963 |               0.97  |                0.929 |                    0     |                   0 |                0     |
| fourier_gn   |                    0.929 |               0.963 |                0.929 |                    0     |                   0 |                0     |
| kernel_erg   |                    0.677 |               0.963 |                0.528 |                    0.333 |                   0 |                0.467 |
| mmd          |                    0.955 |               1.035 |                0.903 |                    0.133 |                   0 |                0.4   |
| ce           |                    0.97  |               0.963 |                0.929 |                    0     |                   0 |                0     |
| svgd         |                    0.982 |               0.97  |                0.955 |                    0     |                   0 |                0     |
| tsvec        |                    0.955 |               0.982 |                0.955 |                    0     |                   0 |                0     |
| sun_stein    |                    0     |               0.77  |                0     |                    0.967 |                   0 |                1     |
| sun_sinkhorn |                    0.982 |               0.982 |                0.982 |                    0     |                   0 |                0     |

## W5 — Smoothness vs. ergodicity

Per weight: median Hellinger, median jerk RMS and init dependence (worst / best init, median over targets):

| solver     |   order |       w |   worst_best |   hel |     jerk |
|:-----------|--------:|--------:|-------------:|------:|---------:|
| fourier_gn |       2 |   0     |        1.093 | 0.217 | 30161.7  |
| fourier_gn |       2 |   1.5   |        1.129 | 0.216 | 11418.4  |
| fourier_gn |       2 |   5     |        1.167 | 0.23  |  7894.7  |
| fourier_gn |       2 |  15     |        1.1   | 0.236 |  4855.39 |
| fourier_gn |       2 |  50     |        1.119 | 0.253 |  3289.95 |
| fourier_gn |       2 | 150     |        1.202 | 0.277 |  2239.02 |
| fourier_gn |       2 | 500     |        1.137 | 0.308 |  1166.46 |
| fourier_gn |       3 |   0.003 |        1.141 | 0.234 |  6339.29 |
| fourier_gn |       3 |   0.01  |        1.231 | 0.236 |  4781.08 |
| fourier_gn |       3 |   0.03  |        1.179 | 0.255 |  3491.01 |
| fourier_gn |       3 |   0.1   |        1.255 | 0.272 |  2292.61 |
| fourier_gn |       3 |   0.3   |        1.209 | 0.298 |  1354.21 |
| kernel_erg |       2 |   0     |        1.448 | 0.327 | 25522.1  |
| kernel_erg |       2 |   1.5   |        1.435 | 0.322 | 14697.6  |
| kernel_erg |       2 |   5     |        1.471 | 0.32  |  9864.16 |
| kernel_erg |       2 |  15     |        1.379 | 0.319 |  6871.8  |
| kernel_erg |       2 |  50     |        1.313 | 0.318 |  5064.36 |
| kernel_erg |       2 | 150     |        1.294 | 0.356 |  3218.91 |
| kernel_erg |       2 | 500     |        1.213 | 0.337 |  1707.85 |
| kernel_erg |       3 |   0.003 |        1.431 | 0.336 |  6860    |
| kernel_erg |       3 |   0.01  |        1.309 | 0.341 |  5344.15 |
| kernel_erg |       3 |   0.03  |        1.319 | 0.337 |  3941.45 |
| kernel_erg |       3 |   0.1   |        1.305 | 0.33  |  2706.38 |
| kernel_erg |       3 |   0.3   |        1.065 | 0.35  |  1749.65 |
| svgd       |       2 |   0     |        1.058 | 0.253 | 23650.8  |
| svgd       |       2 |   1.5   |        1.083 | 0.249 | 11273.9  |
| svgd       |       2 |   5     |        1.081 | 0.253 |  7804.99 |
| svgd       |       2 |  15     |        1.044 | 0.254 |  5520.09 |
| svgd       |       2 |  50     |        1.077 | 0.261 |  3674.02 |
| svgd       |       2 | 150     |        1.204 | 0.28  |  2555.75 |
| svgd       |       2 | 500     |        1.217 | 0.309 |  1263.81 |
| svgd       |       3 |   0.003 |        1.058 | 0.252 |  5163.79 |
| svgd       |       3 |   0.01  |        1.096 | 0.252 |  3936.41 |
| svgd       |       3 |   0.03  |        1.117 | 0.257 |  3147.61 |
| svgd       |       3 |   0.1   |        1.195 | 0.272 |  2165.38 |
| svgd       |       3 |   0.3   |        1.167 | 0.294 |  1408.02 |
| tsvec      |       2 |   0     |        1.227 | 0.217 | 22799.9  |
| tsvec      |       2 |   1.5   |        1.232 | 0.219 |  9216.36 |
| tsvec      |       2 |   5     |        1.217 | 0.226 |  6359.22 |
| tsvec      |       2 |  15     |        1.209 | 0.245 |  4637.2  |
| tsvec      |       2 |  50     |        1.158 | 0.261 |  4031.95 |
| tsvec      |       2 | 150     |        1.241 | 0.281 |  3634.73 |
| tsvec      |       2 | 500     |        1.128 | 0.302 |  3426.97 |
| tsvec      |       3 |   0.003 |        1.175 | 0.234 |  5621.83 |
| tsvec      |       3 |   0.01  |        1.169 | 0.235 |  4499.43 |
| tsvec      |       3 |   0.03  |        1.203 | 0.249 |  3706.86 |
| tsvec      |       3 |   0.1   |        1.27  | 0.283 |  3042.88 |
| tsvec      |       3 |   0.3   |        1.257 | 0.299 |  2312.33 |

## W6 — Hyper-parameter sensitivity

Median Hellinger per setting (targets sun_gmm3, A, ring; 5 seeds), columns = init:

|                                        |   line_sun |   point |   tsp |
|:---------------------------------------|-----------:|--------:|------:|
| ('ce', 'default', 'default')           |      0.237 |   0.291 | 0.256 |
| ('ce', 'pop', '16')                    |      0.313 |   0.633 | 0.275 |
| ('ce', 'pop', '256')                   |      0.227 |   0.222 | 0.254 |
| ('ce', 'sigma0', '0.01')               |      0.272 |   0.68  | 0.257 |
| ('ce', 'sigma0', '0.15')               |      0.24  |   0.217 | 0.251 |
| ('ce', 'sigma0', '0.3')                |      0.225 |   0.186 | 0.234 |
| ('fourier_gd', 'default', 'default')   |      0.25  |   0.303 | 0.254 |
| ('fourier_gd', 'lr', '0.0005')         |      0.297 |   0.696 | 0.283 |
| ('fourier_gd', 'lr', '0.008')          |      0.234 |   0.237 | 0.253 |
| ('fourier_gn', 'default', 'default')   |      0.218 |   0.183 | 0.245 |
| ('kernel_erg', 'bandwidth', '0.01')    |      0.367 |   0.867 | 0.298 |
| ('kernel_erg', 'bandwidth', '0.03')    |      0.298 |   0.73  | 0.259 |
| ('kernel_erg', 'bandwidth', '0.05')    |      0.327 |   0.657 | 0.318 |
| ('kernel_erg', 'bandwidth', '0.1')     |      0.466 |   0.684 | 0.451 |
| ('kernel_erg', 'default', 'default')   |      0.304 |   0.816 | 0.238 |
| ('kernel_erg', 'lr', '0.0005')         |      0.421 |   0.931 | 0.306 |
| ('kernel_erg', 'lr', '0.008')          |      0.268 |   0.602 | 0.22  |
| ('mmd', 'bandwidth', '0.02')           |      0.37  |   0.816 | 0.283 |
| ('mmd', 'bandwidth', '0.1')            |      0.284 |   0.394 | 0.299 |
| ('mmd', 'default', 'default')          |      0.263 |   0.631 | 0.24  |
| ('mmd', 'n_samples', '256')            |      0.282 |   0.637 | 0.272 |
| ('sun_sinkhorn', 'default', 'default') |      0.14  |   0.14  | 0.144 |
| ('sun_sinkhorn', 'step', '0.0025')     |      0.15  |   0.155 | 0.189 |
| ('sun_sinkhorn', 'step', '0.01')       |      0.131 |   0.128 | 0.13  |
| ('sun_stein', 'default', 'default')    |      0.241 |   0.25  | 0.23  |
| ('svgd', 'beta', '1')                  |      0.239 |   0.306 | 0.236 |
| ('svgd', 'beta', '10')                 |      0.252 |   0.282 | 0.242 |
| ('svgd', 'default', 'default')         |      0.238 |   0.266 | 0.251 |
| ('svgd', 'lr', '0.0005')               |      0.28  |   0.585 | 0.275 |
| ('svgd', 'lr', '0.008')                |      0.216 |   0.213 | 0.232 |
| ('svgd', 'particles', '4')             |      0.243 |   0.295 | 0.253 |
| ('svgd', 'particles', '64')            |      0.231 |   0.269 | 0.248 |
| ('tsvec', 'beta', '1')                 |      0.24  |   0.225 | 0.251 |
| ('tsvec', 'beta', '10')                |      0.235 |   0.215 | 0.252 |
| ('tsvec', 'damping', '0.01')           |      0.213 |   0.207 | 0.246 |
| ('tsvec', 'damping', '1')              |      0.239 |   0.207 | 0.254 |
| ('tsvec', 'default', 'default')        |      0.226 |   0.199 | 0.253 |
| ('tsvec', 'kernel_len', '0.02')        |      0.228 |   0.198 | 0.252 |
| ('tsvec', 'kernel_len', '0.1')         |      0.227 |   0.198 | 0.252 |
| ('tsvec', 'kernel_len', '0.2')         |      0.226 |   0.2   | 0.252 |
| ('tsvec', 'particles', '4')            |      0.228 |   0.205 | 0.258 |
| ('tsvec', 'particles', '64')           |      0.225 |   0.208 | 0.253 |
| ('tsvec', 'tau', '0.03')               |      0.233 |   0.237 | 0.253 |
| ('tsvec', 'tau', '0.3')                |      0.218 |   0.2   | 0.255 |

Does any setting rescue the extreme init `point`? (best `point` value over all settings vs. the defaults of `point` and `tsp`):

| solver       |   best_point | best_point_setting   |   default_point |   default_tsp |   spread_line_sun |
|:-------------|-------------:|:---------------------|----------------:|--------------:|------------------:|
| ce           |        0.186 | sigma0 0.3           |           0.291 |         0.256 |             0.088 |
| fourier_gd   |        0.237 | lr 0.008             |           0.303 |         0.254 |             0.062 |
| fourier_gn   |        0.183 | default default      |           0.183 |         0.245 |             0     |
| kernel_erg   |        0.602 | lr 0.008             |           0.816 |         0.238 |             0.198 |
| mmd          |        0.394 | bandwidth 0.1        |           0.631 |         0.24  |             0.107 |
| sun_sinkhorn |        0.128 | step 0.01            |           0.14  |         0.144 |             0.02  |
| sun_stein    |        0.25  | default default      |           0.25  |         0.23  |             0     |
| svgd         |        0.213 | lr 0.008             |           0.266 |         0.251 |             0.063 |
| tsvec        |        0.198 | kernel_len 0.02      |           0.199 |         0.253 |             0.027 |

## W7 — Symmetry and start position (SMC, HEDAC)

Path budget 8; `stall` = share of time steps without motion, `missed` = share of missed modes / arms / sectors, `axis_dev` = largest deviation from the mirror axis x = 0.5, `moved` = largest distance from the start:

| solver   | target       | init     |   delta |   stall |   missed |   hel |   axis_dev |   moved |
|:---------|:-------------|:---------|--------:|--------:|---------:|------:|-----------:|--------:|
| hedac    | center_gauss | axis     |   0     |       0 |    0     | 0.195 |      0.198 |   0.54  |
| hedac    | center_gauss | axis     |   0     |       0 |    0     | 0.19  |      0.207 |   0.556 |
| hedac    | center_gauss | axis     |   0.001 |       0 |    0     | 0.186 |      0.212 |   0.552 |
| hedac    | center_gauss | axis     |   0.01  |       0 |    0     | 0.182 |      0.204 |   0.549 |
| hedac    | center_gauss | centre   |   0     |       1 |    0     | 0.687 |      0     |   0     |
| hedac    | center_gauss | centre   |   0     |       0 |    0     | 0.181 |      0.21  |   0.214 |
| hedac    | center_gauss | centre   |   0.001 |       0 |    0     | 0.184 |      0.208 |   0.218 |
| hedac    | center_gauss | centre   |   0.01  |       0 |    0     | 0.177 |      0.2   |   0.223 |
| hedac    | center_gauss | diagonal |   0     |       0 |    0     | 0.207 |      0.3   |   0.626 |
| hedac    | center_gauss | diagonal |   0     |       0 |    0     | 0.203 |      0.3   |   0.612 |
| hedac    | center_gauss | diagonal |   0.001 |       0 |    0     | 0.204 |      0.3   |   0.609 |
| hedac    | center_gauss | diagonal |   0.01  |       0 |    0     | 0.2   |      0.301 |   0.606 |
| hedac    | center_gauss | generic  |   0     |       0 |    0     | 0.198 |      0.37  |   0.62  |
| hedac    | center_gauss | generic  |   0     |       0 |    0     | 0.198 |      0.37  |   0.62  |
| hedac    | center_gauss | generic  |   0.001 |       0 |    0     | 0.197 |      0.37  |   0.608 |
| hedac    | center_gauss | generic  |   0.01  |       0 |    0     | 0.196 |      0.371 |   0.609 |
| hedac    | cross        | axis     |   0     |       0 |    0     | 0.234 |      0.326 |   0.756 |
| hedac    | cross        | axis     |   0     |       0 |    0     | 0.237 |      0.403 |   0.713 |
| hedac    | cross        | axis     |   0.001 |       0 |    0     | 0.237 |      0.404 |   0.714 |
| hedac    | cross        | axis     |   0.01  |       0 |    0     | 0.235 |      0.405 |   0.73  |
| hedac    | cross        | centre   |   0     |       1 |    0.75  | 0.697 |      0     |   0     |
| hedac    | cross        | centre   |   0     |       0 |    0     | 0.233 |      0.374 |   0.383 |
| hedac    | cross        | centre   |   0.001 |       0 |    0     | 0.222 |      0.37  |   0.393 |
| hedac    | cross        | centre   |   0.01  |       0 |    0     | 0.233 |      0.357 |   0.391 |
| hedac    | cross        | diagonal |   0     |       0 |    0     | 0.261 |      0.342 |   0.751 |
| hedac    | cross        | diagonal |   0     |       0 |    0     | 0.268 |      0.363 |   0.775 |
| hedac    | cross        | diagonal |   0.001 |       0 |    0     | 0.26  |      0.382 |   0.762 |
| hedac    | cross        | diagonal |   0.01  |       0 |    0     | 0.265 |      0.384 |   0.752 |
| hedac    | cross        | generic  |   0     |       0 |    0     | 0.26  |      0.37  |   0.695 |
| hedac    | cross        | generic  |   0     |       0 |    0     | 0.263 |      0.37  |   0.695 |
| hedac    | cross        | generic  |   0.001 |       0 |    0     | 0.262 |      0.37  |   0.699 |
| hedac    | cross        | generic  |   0.01  |       0 |    0     | 0.248 |      0.371 |   0.753 |
| hedac    | quad4        | axis     |   0     |       0 |    0     | 0.363 |      0.28  |   0.659 |
| hedac    | quad4        | axis     |   0     |       0 |    0     | 0.349 |      0.28  |   0.664 |
| hedac    | quad4        | axis     |   0.001 |       0 |    0     | 0.367 |      0.28  |   0.66  |
| hedac    | quad4        | axis     |   0.01  |       0 |    0     | 0.362 |      0.275 |   0.661 |
| hedac    | quad4        | centre   |   0     |       1 |    1     | 0.984 |      0     |   0     |
| hedac    | quad4        | centre   |   0     |       0 |    0     | 0.351 |      0.28  |   0.355 |
| hedac    | quad4        | centre   |   0.001 |       0 |    0     | 0.365 |      0.278 |   0.353 |
| hedac    | quad4        | centre   |   0.01  |       0 |    0     | 0.358 |      0.278 |   0.357 |
| hedac    | quad4        | diagonal |   0     |       0 |    0     | 0.346 |      0.3   |   0.759 |
| hedac    | quad4        | diagonal |   0     |       0 |    0     | 0.363 |      0.3   |   0.755 |
| hedac    | quad4        | diagonal |   0.001 |       0 |    0     | 0.354 |      0.3   |   0.762 |
| hedac    | quad4        | diagonal |   0.01  |       0 |    0     | 0.341 |      0.301 |   0.761 |
| hedac    | quad4        | generic  |   0     |       0 |    0     | 0.359 |      0.37  |   0.75  |
| hedac    | quad4        | generic  |   0     |       0 |    0     | 0.36  |      0.37  |   0.744 |
| hedac    | quad4        | generic  |   0.001 |       0 |    0     | 0.352 |      0.37  |   0.747 |
| hedac    | quad4        | generic  |   0.01  |       0 |    0     | 0.354 |      0.371 |   0.74  |
| hedac    | ring         | axis     |   0     |       0 |    0     | 0.28  |      0.309 |   0.653 |
| hedac    | ring         | axis     |   0     |       0 |    0     | 0.25  |      0.316 |   0.658 |
| hedac    | ring         | axis     |   0.001 |       0 |    0     | 0.251 |      0.317 |   0.659 |
| hedac    | ring         | axis     |   0.01  |       0 |    0     | 0.25  |      0.317 |   0.66  |
| hedac    | ring         | centre   |   0     |       1 |    1     | 0.998 |      0     |   0     |
| hedac    | ring         | centre   |   0     |       0 |    0     | 0.272 |      0.317 |   0.318 |
| hedac    | ring         | centre   |   0.001 |       0 |    0     | 0.27  |      0.317 |   0.317 |
| hedac    | ring         | centre   |   0.01  |       0 |    0     | 0.27  |      0.317 |   0.317 |
| hedac    | ring         | diagonal |   0     |       0 |    0     | 0.255 |      0.309 |   0.73  |
| hedac    | ring         | diagonal |   0     |       0 |    0     | 0.252 |      0.311 |   0.731 |
| hedac    | ring         | diagonal |   0.001 |       0 |    0     | 0.251 |      0.312 |   0.731 |
| hedac    | ring         | diagonal |   0.01  |       0 |    0     | 0.251 |      0.312 |   0.728 |
| hedac    | ring         | generic  |   0     |       0 |    0     | 0.249 |      0.37  |   0.724 |
| hedac    | ring         | generic  |   0     |       0 |    0     | 0.249 |      0.37  |   0.724 |
| hedac    | ring         | generic  |   0.001 |       0 |    0     | 0.248 |      0.37  |   0.724 |
| hedac    | ring         | generic  |   0.01  |       0 |    0     | 0.249 |      0.371 |   0.72  |
| smc      | center_gauss | axis     |   0     |       0 |    0     | 0.161 |      0.261 |   0.608 |
| smc      | center_gauss | axis     |   0     |       0 |    0     | 0.143 |      0.261 |   0.586 |
| smc      | center_gauss | axis     |   0.001 |       0 |    0     | 0.147 |      0.237 |   0.609 |
| smc      | center_gauss | axis     |   0.01  |       0 |    0     | 0.149 |      0.281 |   0.605 |
| smc      | center_gauss | centre   |   0     |       1 |    0     | 0.687 |      0     |   0     |
| smc      | center_gauss | centre   |   0     |       0 |    0     | 0.159 |      0.259 |   0.302 |
| smc      | center_gauss | centre   |   0.001 |       0 |    0     | 0.15  |      0.266 |   0.299 |
| smc      | center_gauss | centre   |   0.01  |       0 |    0     | 0.139 |      0.287 |   0.292 |
| smc      | center_gauss | diagonal |   0     |       0 |    0     | 0.189 |      0.3   |   0.695 |
| smc      | center_gauss | diagonal |   0     |       0 |    0     | 0.165 |      0.3   |   0.716 |
| smc      | center_gauss | diagonal |   0.001 |       0 |    0     | 0.171 |      0.3   |   0.71  |
| smc      | center_gauss | diagonal |   0.01  |       0 |    0     | 0.171 |      0.31  |   0.678 |
| smc      | center_gauss | generic  |   0     |       0 |    0     | 0.182 |      0.37  |   0.649 |
| smc      | center_gauss | generic  |   0     |       0 |    0     | 0.181 |      0.37  |   0.649 |
| smc      | center_gauss | generic  |   0.001 |       0 |    0     | 0.185 |      0.37  |   0.649 |
| smc      | center_gauss | generic  |   0.01  |       0 |    0     | 0.183 |      0.371 |   0.658 |
| smc      | cross        | axis     |   0     |       0 |    0     | 0.217 |      0.443 |   0.72  |
| smc      | cross        | axis     |   0     |       0 |    0     | 0.21  |      0.486 |   0.72  |
| smc      | cross        | axis     |   0.001 |       0 |    0     | 0.242 |      0.49  |   0.694 |
| smc      | cross        | axis     |   0.01  |       0 |    0     | 0.205 |      0.471 |   0.678 |
| smc      | cross        | centre   |   0     |       1 |    0.75  | 0.697 |      0     |   0     |
| smc      | cross        | centre   |   0     |       0 |    0     | 0.254 |      0.444 |   0.454 |
| smc      | cross        | centre   |   0.001 |       0 |    0     | 0.253 |      0.427 |   0.454 |
| smc      | cross        | centre   |   0.01  |       0 |    0     | 0.259 |      0.438 |   0.455 |
| smc      | cross        | diagonal |   0     |       0 |    0     | 0.313 |      0.439 |   0.84  |
| smc      | cross        | diagonal |   0     |       0 |    0     | 0.285 |      0.458 |   0.839 |
| smc      | cross        | diagonal |   0.001 |       0 |    0     | 0.311 |      0.45  |   0.801 |
| smc      | cross        | diagonal |   0.01  |       0 |    0     | 0.265 |      0.428 |   0.788 |
| smc      | cross        | generic  |   0     |       0 |    0     | 0.216 |      0.423 |   0.825 |
| smc      | cross        | generic  |   0     |       0 |    0     | 0.216 |      0.423 |   0.825 |
| smc      | cross        | generic  |   0.001 |       0 |    0     | 0.221 |      0.421 |   0.823 |
| smc      | cross        | generic  |   0.01  |       0 |    0     | 0.224 |      0.423 |   0.817 |
| smc      | quad4        | axis     |   0     |       0 |    0     | 0.418 |      0.4   |   0.81  |
| smc      | quad4        | axis     |   0     |       0 |    0     | 0.356 |      0.401 |   0.784 |
| smc      | quad4        | axis     |   0.001 |       0 |    0     | 0.341 |      0.404 |   0.769 |
| smc      | quad4        | axis     |   0.01  |       0 |    0     | 0.344 |      0.394 |   0.787 |
| smc      | quad4        | centre   |   0     |       1 |    1     | 0.984 |      0     |   0     |
| smc      | quad4        | centre   |   0     |       0 |    0     | 0.312 |      0.392 |   0.433 |
| smc      | quad4        | centre   |   0.001 |       0 |    0     | 0.321 |      0.414 |   0.442 |
| smc      | quad4        | centre   |   0.01  |       0 |    0     | 0.323 |      0.414 |   0.438 |
| smc      | quad4        | diagonal |   0     |       0 |    0     | 0.365 |      0.357 |   0.9   |
| smc      | quad4        | diagonal |   0     |       0 |    0     | 0.366 |      0.385 |   0.9   |
| smc      | quad4        | diagonal |   0.001 |       0 |    0     | 0.299 |      0.34  |   0.9   |
| smc      | quad4        | diagonal |   0.01  |       0 |    0     | 0.299 |      0.352 |   0.887 |
| smc      | quad4        | generic  |   0     |       0 |    0     | 0.308 |      0.397 |   0.824 |
| smc      | quad4        | generic  |   0     |       0 |    0     | 0.308 |      0.397 |   0.824 |
| smc      | quad4        | generic  |   0.001 |       0 |    0     | 0.308 |      0.397 |   0.823 |
| smc      | quad4        | generic  |   0.01  |       0 |    0     | 0.31  |      0.397 |   0.819 |
| smc      | ring         | axis     |   0     |       0 |    0.125 | 0.341 |      0.388 |   0.8   |
| smc      | ring         | axis     |   0     |       0 |    0     | 0.22  |      0.352 |   0.791 |
| smc      | ring         | axis     |   0.001 |       0 |    0     | 0.202 |      0.35  |   0.745 |
| smc      | ring         | axis     |   0.01  |       0 |    0     | 0.189 |      0.348 |   0.72  |
| smc      | ring         | centre   |   0     |       1 |    1     | 0.998 |      0     |   0     |
| smc      | ring         | centre   |   0     |       0 |    0     | 0.188 |      0.351 |   0.405 |
| smc      | ring         | centre   |   0.001 |       0 |    0     | 0.187 |      0.351 |   0.404 |
| smc      | ring         | centre   |   0.01  |       0 |    0     | 0.189 |      0.354 |   0.404 |
| smc      | ring         | diagonal |   0     |       0 |    0     | 0.385 |      0.378 |   0.93  |
| smc      | ring         | diagonal |   0     |       0 |    0     | 0.308 |      0.376 |   0.93  |
| smc      | ring         | diagonal |   0.001 |       0 |    0     | 0.226 |      0.357 |   0.92  |
| smc      | ring         | diagonal |   0.01  |       0 |    0     | 0.231 |      0.361 |   0.919 |
| smc      | ring         | generic  |   0     |       0 |    0     | 0.221 |      0.37  |   0.872 |
| smc      | ring         | generic  |   0     |       0 |    0     | 0.221 |      0.37  |   0.872 |
| smc      | ring         | generic  |   0.001 |       0 |    0     | 0.219 |      0.37  |   0.872 |
| smc      | ring         | generic  |   0.01  |       0 |    0     | 0.218 |      0.371 |   0.867 |

## W8 — Finite-horizon quality

Optimised trajectories vs. feedback controllers at equal path length (median over targets, inits, weights):

|                         |   fb_hel |   opt_hel |   fb_erg |   opt_erg |   jerk_fb |   jerk_opt |
|:------------------------|---------:|----------:|---------:|----------:|----------:|-----------:|
| ('hedac', 'fourier_gn') |    0.421 |     0.255 |    3.303 |     0.098 |  15533.1  |    4248.34 |
| ('hedac', 'kernel_erg') |    0.406 |     0.323 |    3.164 |     2.32  |  17240.3  |    8610.92 |
| ('hedac', 'tsvec')      |    0.413 |     0.249 |    3.436 |     0.071 |  14305.9  |    6365.06 |
| ('smc', 'fourier_gn')   |    0.458 |     0.255 |    3.164 |     0.098 |   5987.86 |    4248.34 |
| ('smc', 'kernel_erg')   |    0.431 |     0.323 |    2.685 |     2.32  |   7504.33 |    8610.92 |
| ('smc', 'tsvec')        |    0.452 |     0.249 |    3.092 |     0.071 |   5007.7  |    6365.06 |
