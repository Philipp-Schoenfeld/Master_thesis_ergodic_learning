# Phase 1.3: Closed 2D Obstacle Barriers (n_iters=200, cfm_steps=16, arclen_weights=True, device=cuda)

**Strict feasibility criterion:** physical radius penetration `<= 1e-3` on 512 dense arc-length samples AND zero topological wall-segment crossings.  
**Initializer obstacle handling:** `linear` uses obstacle-reflecting `wo.ray_init_fn`; `dit630`/`unet` use guided ODE + polish; `selfsup` uses 250-step obstacle polish; `random_walk` has no obstacle preprocessing.  
**Note:** Sun FM-Stein is omitted here (`BatchedSunTorch` does not yet expose obstacle terms).

| Scenario | Solver | Method | Feasible Rate | Wall Cross Rate | E_arc (Feasible Mean) | E_arc (Feasible Best) | E_arc (All Mean) | Max Phys Pen | OOD Frac |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `narrow_gate` | `tsvec` | `random_walk` | 0.0% | 90.0% | N/A | N/A | 48.1101 | 0.0467 | 0.0000 |
| `narrow_gate` | `tsvec` | `linear` | 20.0% | 50.0% | 78.8082 | 10.7085 | 86.1976 | 0.0300 | 0.0000 |
| `narrow_gate` | `tsvec` | `linear_L35` | 95.0% | 0.0% | 91.9693 | 3.9887 | 92.2498 | 0.0022 | 0.0000 |
| `narrow_gate` | `tsvec` | `dit630` | 95.0% | 0.0% | 3.0896 | 1.9310 | 3.0682 | 0.0003 | 0.0000 |
| `narrow_gate` | `tsvec` | `old500` | 100.0% | 0.0% | 3.1661 | 2.2079 | 3.1661 | 0.0000 | 0.0000 |
| `narrow_gate` | `tsvec` | `selfsup` | 60.0% | 0.0% | 5.6079 | 4.8368 | 5.5197 | 0.0023 | 0.0000 |
| `narrow_gate` | `adam` | `random_walk` | 20.0% | 80.0% | 59.7259 | 24.8163 | 33.9318 | 0.0461 | 0.0000 |
| `narrow_gate` | `adam` | `linear` | 60.0% | 30.0% | 69.5155 | 3.2459 | 69.6653 | 0.0152 | 0.0000 |
| `narrow_gate` | `adam` | `linear_L35` | 90.0% | 0.0% | 70.7271 | 2.0782 | 72.4603 | 0.0043 | 0.0000 |
| `narrow_gate` | `adam` | `dit630` | 100.0% | 0.0% | 1.3705 | 1.0495 | 1.3705 | 0.0000 | 0.0000 |
| `narrow_gate` | `adam` | `old500` | 100.0% | 0.0% | 1.3741 | 0.8697 | 1.3741 | 0.0000 | 0.0000 |
| `narrow_gate` | `adam` | `selfsup` | 100.0% | 0.0% | 7.2232 | 6.4055 | 7.2232 | 0.0001 | 0.0000 |
| `u_trap` | `tsvec` | `random_walk` | 5.0% | 80.0% | 153.9933 | 153.9933 | 75.9792 | 0.0413 | 0.0000 |
| `u_trap` | `tsvec` | `linear` | 0.0% | 80.0% | N/A | N/A | 92.8861 | 0.0495 | 0.0000 |
| `u_trap` | `tsvec` | `linear_L35` | 90.0% | 5.0% | 59.4859 | 6.0830 | 73.5896 | 0.0037 | 0.0000 |
| `u_trap` | `tsvec` | `dit630` | 0.0% | 100.0% | N/A | N/A | 1.1168 | 0.0495 | 0.0000 |
| `u_trap` | `tsvec` | `old500` | 0.0% | 100.0% | N/A | N/A | 1.2730 | 0.0475 | 0.0000 |
| `u_trap` | `tsvec` | `selfsup` | 0.0% | 100.0% | N/A | N/A | 0.8483 | 0.0469 | 0.0000 |
| `u_trap` | `adam` | `random_walk` | 30.0% | 70.0% | 92.6969 | 14.9379 | 75.3157 | 0.0342 | 0.0000 |
| `u_trap` | `adam` | `linear` | 80.0% | 20.0% | 67.2484 | 7.9377 | 75.5844 | 0.0092 | 0.0000 |
| `u_trap` | `adam` | `linear_L35` | 95.0% | 5.0% | 67.8920 | 6.9752 | 66.7123 | 0.0022 | 0.0000 |
| `u_trap` | `adam` | `dit630` | 0.0% | 100.0% | N/A | N/A | 0.6539 | 0.0468 | 0.0000 |
| `u_trap` | `adam` | `old500` | 0.0% | 100.0% | N/A | N/A | 0.5883 | 0.0478 | 0.0000 |
| `u_trap` | `adam` | `selfsup` | 0.0% | 100.0% | N/A | N/A | 0.6924 | 0.0356 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `random_walk` | 10.0% | 85.0% | 30.0829 | 11.7122 | 25.7895 | 0.0482 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `linear` | 35.0% | 30.0% | 47.3097 | 12.5054 | 54.7900 | 0.0185 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `linear_L35` | 60.0% | 0.0% | 46.7375 | 10.3495 | 49.6404 | 0.0093 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `dit630` | 25.0% | 35.0% | 6.4707 | 5.3157 | 8.1849 | 0.0241 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `old500` | 5.0% | 65.0% | 7.3111 | 7.3111 | 6.7295 | 0.0422 | 0.0000 |
| `diagonal_barrier` | `tsvec` | `selfsup` | 70.0% | 0.0% | 9.9819 | 5.5399 | 10.4200 | 0.0023 | 0.0000 |
| `diagonal_barrier` | `adam` | `random_walk` | 20.0% | 80.0% | 30.1647 | 8.0135 | 22.7103 | 0.0439 | 0.0000 |
| `diagonal_barrier` | `adam` | `linear` | 90.0% | 5.0% | 43.3912 | 6.6310 | 45.6721 | 0.0038 | 0.0000 |
| `diagonal_barrier` | `adam` | `linear_L35` | 100.0% | 0.0% | 43.3618 | 7.0550 | 43.3618 | 0.0000 | 0.0000 |
| `diagonal_barrier` | `adam` | `dit630` | 95.0% | 0.0% | 4.9304 | 2.5276 | 5.2180 | 0.0001 | 0.0000 |
| `diagonal_barrier` | `adam` | `old500` | 100.0% | 0.0% | 7.0876 | 2.4742 | 7.0876 | 0.0000 | 0.0000 |
| `diagonal_barrier` | `adam` | `selfsup` | 45.0% | 10.0% | 6.8699 | 5.0757 | 10.9914 | 0.0220 | 0.0000 |
