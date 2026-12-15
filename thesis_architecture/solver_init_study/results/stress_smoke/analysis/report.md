# Solver initialisation study — analysis `stress_smoke`

120 result rows, 432 trace rows, experiments: ['S'].

## S — Stress-test families

3 targets x 2 inits x 5 optimisers x 2 seeds = 60 runs; SMC / HEDAC at path budget 4 (5 seeds).

Share of non-ergodic runs (Hellinger > floor + 0.1) by family (all levels and inits):

| solver       |   bands |   imbalance |   rings |
|:-------------|--------:|------------:|--------:|
| fourier_gn   |     0.5 |           1 |    0    |
| kernel_erg   |     1   |           1 |    1    |
| tsvec        |     1   |           1 |    1    |
| sun_stein    |     1   |           1 |    1    |
| sun_sinkhorn |     1   |           1 |    0.75 |
| smc          |     1   |           1 |    0.5  |
| hedac        |     0   |           1 |    0    |

Share of non-ergodic runs by init group (optimisers, all stress targets):

| solver       |   literature |   generic |   informed |   extreme |
|:-------------|-------------:|----------:|-----------:|----------:|
| fourier_gn   |        0.333 |       nan |        nan |     0.667 |
| kernel_erg   |        1     |       nan |        nan |     1     |
| tsvec        |        1     |       nan |        nan |     1     |
| sun_stein    |        1     |       nan |        nan |     1     |
| sun_sinkhorn |        1     |       nan |        nan |     0.833 |

Per target (columns easy -> hard within a family):

| solver       |   S_imbalance_0.03 |   S_bands_0.012 |   S_rings_0.28 |
|:-------------|-------------------:|----------------:|---------------:|
| fourier_gn   |                  1 |             0.5 |           0    |
| kernel_erg   |                  1 |             1   |           1    |
| tsvec        |                  1 |             1   |           1    |
| sun_stein    |                  1 |             1   |           1    |
| sun_sinkhorn |                  1 |             1   |           0.75 |
| smc          |                  1 |             1   |           0.5  |
| hedac        |                  1 |             0   |           0    |
