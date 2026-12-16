# Solver initialisation study (W1–W8)

**Question.** Do the classical ergodic solvers depend on their initial trajectory, and are bad
results caused by bad initialisations? No learned network is involved: this is the motivation for
the thesis's learned warm start (CFM prior → TSVEC), measured on the solvers alone.

Literature claim under test (Li et al. 2026, TSVEC, Sec. II, citing Ayvali et al. 2017 and
Hughes et al. 2025): *distant regions of interest cannot attract trajectories from poor
initialisations; the spectral decomposition creates numerous local minima; HEDAC-type methods stay
in the attraction basin of their initialisation.*

## Solvers (`solvers.py`)

| name | family | literature | implementation in this repo |
|---|---|---|---|
| `fourier_gd` | gradient TO, first order | Miller & Murphey 2013 family | Adam on the shared energy V, direct transcription on 25 B-spline CPs (not their projection-based TO with dynamics) |
| `fourier_gn` | gradient TO, Gauss–Newton | Li et al.'s "GN / Batch GN" baselines | `teacher_study.pipeline._levenberg_marquardt` |
| `kernel_erg` | kernel ergodic metric | Sun et al. 2025, T-RO | the paper's metric, optimised by Adam (paper: iLQR on dynamics) |
| `mmd` | MMD ergodic metric | Hughes et al. 2025, ICRA | MMD² to 1024 i.i.d. target samples, Adam |
| `ce` | sampling, gradient-free | Ayvali et al. 2017 (stochastic TO) family | cross-entropy method on the CPs, energy V |
| `svgd` | particles (joint swarm) | Lee et al. 2024 (SVES) | `exploration/common/adam_svgd` math, 16 particles |
| `tsvec` | particles, GN-preconditioned | Li et al. 2026 (TSVEC) | `exploration/common/tsvec_svgd.TsvecSvgd`, 16 particles |
| `sun_stein` | flow (Stein + LQR) | Sun et al. 2025, RSS | `exploration/common/sun_refine` |
| `sun_sinkhorn` | flow (Sinkhorn + LQR) | Sun et al. 2025, RSS | `exploration/common/sun_sinkhorn` |
| `smc` | feedback controller | Mathew & Mezić 2011 | new: first-order SMC law, K = 10, constant speed |
| `hedac` | feedback controller | Ivić et al. 2017 | new: heat-equation potential (DCT Neumann solve), constant speed |

Shared conventions: domain [0,1]², start point x0 hard-pinned, energy
V = 0.5·w_s|D X|² + 0.5·w_e Σ Λ_k (c_k − φ_k)² + boundary with w_e = 600, w_s = 15 (acceleration),
w_b = 30, K = 10 (the ergodic part is the reported `erg_k10`); SVGD/TSVEC temperature β = 100;
1000 iterations for every optimiser (TSVEC paper: fixed 1000, no stopping criterion).

How the literature initialises (checked in the sources): **TSVEC** — "straight line initialization
for all methods connecting the furthest two colored point clouds" + white noise of variance 0.005
per via point (arXiv 2603.09458, Sec. V); **Sun FM** — official tutorial `stein_flow_coverage.ipynb`:
x0 = (0.1, 0.2) with initial velocity towards the centre and zero control, i.e. the straight line
x0 → 1 − x0. Both are in the catalogue (`line_li`, `line_sun`). SMC and HEDAC have no trajectory
initialisation, only a start point.

### Calibration (2026-12-01, once, not per target)
`kernel_erg` / `mmd` metric weights were set so that converged trajectories have an acceleration
RMS comparable to the Fourier solvers (~80–150) on sun_gmm3 and A from the `tsp` and `line_sun`
inits: `w_metric = 0.2` for both; bandwidth 0.02 (kernel) and 0.05 (MMD). The kernel metric compares
the kernel-smoothed time average with the *unsmoothed* density, so its bandwidth must stay below the
mode width — 0.05 produced paths of length ≈ 2 piling up on the peaks. W6 sweeps both bandwidths.

## Initialisations (`inits.py`)
Every init starts at the problem's x0 and is built the same way (polyline → arclength resampling →
25-CP B-spline projection → per-seed jitter σ = 0.02 on CPs 1.. → rendering at 128 points), so all
solvers receive the identical curve. Groups: **literature** `line_sun`, `line_li`; **generic**
`circle`, `spiral`, `lawnmower`, `random_smooth`, `random_walk`; **informed (not learned)** `tsp`
(≤ 12 density peaks joined by a NN + 2-opt tour); **extreme** `point` (collapsed at x0), `corner`
(small loop around x0), `far_line` (straight line in the heading that collects the least mass).
Swarms: 16 copies of the init with white noise σ = 0.01 per CP (Li et al. do the same).

## Targets (`targets.py`)
W1: `sun_gmm3`, `blobs_75_25`, `quad4`, `gmm6`, `ring`, holdout `A`, `korean_5`, `organic_30`.
W2: `farmode_<d>` (two modes on the line x = 0.2, third mode at distance d ∈ {0.15 … 0.7}).
W4: `<base>+newmode` (30 % of the mass moves into a new far mode), `<base>+shift` (drift 0.08).
W7: `ring`, `quad4`, `center_gauss`, `cross` (point / mirror symmetric).
GMM-type targets carry region labels for the per-mode analysis (time share / mass share; < 0.5 =
missed).

## Experiments (`experiments.py`)

| | weakness | design | measure | solvers |
|---|---|---|---|---|
| W1 | init dependence | 8 targets × 11 inits × 10 seeds | final metric distribution, η² of init, worst/best init, Spearman(init → final), non-ergodic share | 9 optimisers |
| W2 | missed modes | far mode at growing distance; inits `near_line`, `line_sun`, `tsp` | far-mode time / mass, share < 0.5; missed modes in W1 | 9 optimisers |
| W3 | convergence cost | traces of W1 (18 log-spaced checkpoints, GPU wall time) + K / nxi sweeps | iterations / seconds to Hellinger ≤ floor + 0.1, time per iteration | all |
| W4 | replanning | base → belief update; phase 2 from `warm` / `line_sun` / `tsp` | quality vs. iteration / time budget; new-mode capture | 9 optimisers |
| W5 | smoothness vs. ergodicity | acceleration and jerk weight sweeps | Pareto Hellinger vs. jerk; init dependence vs. weight | fourier_gn, tsvec, kernel_erg, svgd |
| W6 | hyper-parameters | one-at-a-time sweeps (step, bandwidth, particles, β, damping, σ0, population) × inits `line_sun` / `point` / `tsp` | spread; does any setting rescue `point`? | tsvec, svgd, kernel_erg, mmd, ce, fourier_gd, sun_sinkhorn |
| W7 | symmetry / start | symmetric targets, starts centre / axis / diagonal / generic, perturbation δ | stall share, missed modes, axis deviation | smc, hedac |
| W8 | finite horizon | E along the horizon (path budget ≤ 16) vs. optimised trajectories of matched length (velocity-penalty sweep) | Hellinger / erg / jerk at equal path length | smc, hedac vs. fourier_gn, tsvec, kernel_erg |

## Metrics (`metrics.py`)
`erg_k10` (optimised directly by several solvers — biased towards them) **and** the solver-independent
`hellinger` of `ergodic_validation.ergodicity_metrics` (finite-sample floor of i.i.d. target samples
reported per target), plus tv, low_excess, coverage, path length, velocity / acceleration / jerk RMS,
per-region ratios.

## Running

```bash
cd thesis_architecture
python -m solver_init_study.test_solver_init_study       # 11 unit tests, ~1 min CPU
python -m solver_init_study.run_study --smoke            # every code path, ~30 s CPU (tag smoke)
python -m solver_init_study.run_study --list             # 2128 tasks, 15249 seed runs
# cluster (see run_job_solver_init_study*.bash): a debug-QOS timing test, then three workers
python -m solver_init_study.analyze_study --tag main     # tables, figures, report.md (locally: no pandas on the cluster)
```
Output: `results/<tag>/{rows,trace,done,config}_<worker>.*`, `finals/*.npz`, `analysis/`.

## Known deviations / caveats
* Fourier / kernel / MMD TO use direct transcription on B-spline CPs instead of the papers' dynamics
  models (PTO, iLQR); the claim under test is about the landscape of the objective, which is the same.
* Hellinger differences are small relative to the finite-sample floor (0.14–0.33); `erg_k10`
  differences are larger but favour the Fourier solvers. Both are reported.
* Sun solvers simulate their own 201-step point-mass trajectory; per-checkpoint times are
  total × it / n_iters (constant cost per iteration).
* Swarm results are the best particle by `erg_k10` (what the solver returns); swarm medians are in the
  rows (`role = median`).
