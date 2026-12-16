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
