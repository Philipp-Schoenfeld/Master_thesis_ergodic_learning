# Phase 1.4: Offline Active-Sensing `debt_density` OOD Diagnostic (cfm_steps=12)

| Model | Target Split | N Cases | Hellinger | E_arclen | E_param |
|---|---|---:|---:|---:|---:|
| `dit630` | `static_holdout` | 4 | 0.2903 | 0.8059 | 0.7265 |
| `dit630` | `as_round_0` | 4 | 0.2592 | 1.0208 | 1.1044 |
| `dit630` | `as_round_1` | 4 | 0.3333 | 2.8782 | 1.5996 |
| `dit630` | `as_round_2` | 4 | 0.3646 | 2.6076 | 1.7588 |
| `dit630` | `as_round_3` | 4 | 0.3903 | 3.3957 | 2.3292 |
| `dit630` | `as_round_4` | 4 | 0.4326 | 4.1465 | 2.4242 |
| `unet630` | `static_holdout` | 4 | 0.3118 | 1.5574 | 1.1332 |
| `unet630` | `as_round_0` | 4 | 0.2669 | 1.4282 | 1.4759 |
| `unet630` | `as_round_1` | 4 | 0.3466 | 2.4486 | 2.0808 |
| `unet630` | `as_round_2` | 4 | 0.3811 | 2.8560 | 2.3923 |
| `unet630` | `as_round_3` | 4 | 0.4005 | 3.3777 | 3.0048 |
| `unet630` | `as_round_4` | 4 | 0.4311 | 4.0016 | 3.0557 |
| `selfsup` | `static_holdout` | 4 | 0.2909 | 0.5748 | 0.2700 |
| `selfsup` | `as_round_0` | 4 | 0.2896 | 1.1013 | 1.2762 |
| `selfsup` | `as_round_1` | 4 | 0.3642 | 2.3773 | 1.2438 |
| `selfsup` | `as_round_2` | 4 | 0.4128 | 3.0161 | 1.2831 |
| `selfsup` | `as_round_3` | 4 | 0.4447 | 2.8695 | 1.4327 |
| `selfsup` | `as_round_4` | 4 | 0.4704 | 2.9663 | 1.6635 |
