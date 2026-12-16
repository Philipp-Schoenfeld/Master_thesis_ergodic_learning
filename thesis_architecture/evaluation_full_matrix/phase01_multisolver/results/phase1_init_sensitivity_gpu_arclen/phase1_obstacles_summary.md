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
