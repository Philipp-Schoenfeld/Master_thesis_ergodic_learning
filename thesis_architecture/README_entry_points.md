# Entry points per research question

Index of the canonical scripts for the research questions of the thesis (status 2026-12-19,
branch `research/autonomous-2026-12`). Every flag below was checked against the script's real
`argparse` (`--help`) on 2026-12-19. Run each script **from its own directory** (most of them set
`sys.path` relative to their location) with the repo venv, e.g.

```powershell
cd thesis_architecture/evaluation_full_matrix
../../.venv/Scripts/python.exe sample_annealed_mission.py --help
```

Model checkpoints: `evaluation_full_matrix/phase01_multisolver/model_registry.py` maps the names
`old500`, `unet630`, `dit630`, `lm1300`, `selfsup` to files under `transfer/`. Chosen models (user
decision): `evaluation_full_matrix/best_models.json` (U-Net = `old500`, DiT = `dit630`, self-supervised
= `selfsup`).

Safety notes: several runners write into `evaluation_full_matrix/results/<tag>` and resume by key;
give new experiments their own `--out_dir`/`--tag`. Archived DBs under `transfer/` are read-only by
project rule (open them with a `file:...?mode=ro` URI, see `research_2026_12/inventory_archive_dbs.py`).

## RQ1 Active sensing (rounds to recovery, information gain, baselines)

| Script | Purpose | Example |
|---|---|---|
| `evaluation_full_matrix/sample_annealed_mission.py` | one annealed multi-round mission for one or a few shapes (GP/AK/NP belief, learned or solver planner) | `python sample_annealed_mission.py --shape_names A --n_rounds 5 --belief_kernel rbf --seed 0 --out <dir>` |
| `evaluation_full_matrix/sample_annealed_mission_overview.py` | panel of missions incl. lawnmower (`lawnmower_round_fn`) and random walk | `python sample_annealed_mission_overview.py --smoke --out_dir <dir>` |
| `evaluation_full_matrix/run_exploration_comparison.py` | full method x kernel x shape x variant comparison into a SQLite DB, equal-budget option `--seg_budget`, obstacles `--obstacles dice6` | `python run_exploration_comparison.py --smoke --out_dir <dir>` |
| `evaluation_full_matrix/run_convergence_tests.py` | per-round SVGD convergence inside missions | `python run_convergence_tests.py --smoke --dry_run --out_dir <dir>` |
| `evaluation_full_matrix/phase01_multisolver/run_phase2_pilot.py` | phase 2 pilot: active sensing at equal distance with Adam/TSVEC/Sun | `python run_phase2_pilot.py --n_shapes 2 --n_rounds 3 --kernels rbf --out_dir <dir>` |
| `exploration/common/` | belief models (`belief.py`, `ak_belief.py`), metrics, Adam-SVGD/TSVEC/Sun refiners | library, no CLI |

Known protocol caveats (spec section 3a): `seg_budget` is an upper bound, not equal distance;
`run_phase2_pilot.py` uses truth-conditioned starts for the first variant; measurement noise shares the
global RNG. The new blind runner (`research_2026_12/run_blind_missions.py`, planned W3-1) addresses this.

## RQ2 Value of the learned prior (raw quality, convergence, smoothness)

| Script | Purpose | Example |
|---|---|---|
| `evaluation_full_matrix/phase01_multisolver/run_phase0_fewstep.py` | raw quality vs. number of ODE steps | `python run_phase0_fewstep.py --n_shapes 2 --n_cand 4 --steps 1 5 --models old500 --out_dir <dir>` |
| `evaluation_full_matrix/phase01_multisolver/run_phase1_init_sensitivity.py` | learned vs. naive inits under Adam/TSVEC/Sun, best-known reference | `python run_phase1_init_sensitivity.py --sections static --n_shapes 2 --unet_model old500 --out_dir <dir>` |
| `evaluation_full_matrix/run_svgd_convergence.py` | convergence curves per init strategy (Sun/TSVEC refiner) | `python run_svgd_convergence.py --out_tag <tag> --n_shapes 2 --dry_run` |
| `solver_init_study/run_study.py` | solver x init study on analytic targets | `python run_study.py --list` then `python run_study.py --smoke` |
| `evaluation_full_matrix/run_smoothness_comparison_v2.py` | smoothness (acceleration/jerk, curvature) before and after refinement | `python run_smoothness_comparison_v2.py --out_tag <tag> --n_shapes 2 --dry_run` |
| `research_2026_12/bench_cells.py` | measured wall time per experiment cell (inference, solvers, missions) | `python bench_cells.py --quick --out_root <dir>` |

## RQ3 Validation of existing claims and data inventory

| Script | Purpose | Example |
|---|---|---|
| `research_2026_12/inventory_archive_dbs.py` | read-only inventory of archived SQLite DBs (what is stored, replayable beliefs) | `python inventory_archive_dbs.py --root ../../transfer/15_12_26 --out <csv>` |
| `research_2026_12/probe_round_storage.py` | probe which DBs store per-round beliefs/observations | see its docstring |
| evidence map | claims, sources, status | `Kontext/2026-12-19_autonome_forschung/01_evidence_map.md` |

## Visualization

| Script | Purpose | Example |
|---|---|---|
| `visualize_checkpoint.py` | regenerate holdout plots from any `.pt` checkpoint without training | `python visualize_checkpoint.py --checkpoint ../transfer/netz2d_startpunkt.pt --n_gen 4 --out_dir <dir>` |

## Tests

`research_2026_12/run_all_tests.py` runs every maintained test file in its own process from its own
directory (pytest or natively, depending on the file) and prints a Markdown table:

```powershell
.venv/Scripts/python.exe thesis_architecture/research_2026_12/run_all_tests.py --only fast
```

Do not call pytest on a whole directory: script-style tests, the package `evaluation_full_matrix/` and
the 2D/3D `obstacles` modules collide in one process (see
`Kontext/2026-12-19_autonome_forschung/04_cleanup_log.md`, F4/F5). Archived one-off and debug scripts
live in `archive/` (see `archive/README.md`).

## Autonomous-research entry points (`research_2026_12/`, addendum 2026-12-24)

All commands below were verified with `--help` on 2026-12-24 (during W2r review). New experiment
runners write to fingerprinted directories under `Kontext/2026-12-19_autonome_forschung/runs/` and
never modify archived databases under `transfer/`.

| Area | Script / module | Verified invocation |
|---|---|---|
| RQ1 Active sensing (blind equal-distance) | `research_2026_12/run_blind_missions.py`, `as_reference.py`, `analyze_e1.py`, `analyze_e1_stats.py` | from `thesis_architecture/research_2026_12/`: `../../.venv/Scripts/python.exe run_blind_missions.py --help` (likewise `as_reference.py`, `analyze_e1.py`, `analyze_e1_stats.py`) |
| RQ1 Stress OOD & sensitivities (E1.7, S1–S4, S6–S8) | `research_2026_12/run_blind_sensitivities.py`, `analyze_e1_sensitivities.py` | from repo root: `.venv/Scripts/python.exe thesis_architecture/research_2026_12/run_blind_sensitivities.py --help` (and `analyze_e1_sensitivities.py --help`) |
| RQ2 Prior quality & measured timing | `research_2026_12/build_reference.py`, `run_prior_quality.py`, `time_end_to_end.py`, `analyze_e2.py` | from `thesis_architecture/research_2026_12/`: `../../.venv/Scripts/python.exe run_prior_quality.py --help` (likewise `build_reference.py`, `time_end_to_end.py`, `analyze_e2.py`) |
| RQ3 Read-only archive audits | `research_2026_12/rq3/audit.py`, `audit_open_claims.py` | from repo root: `.venv/Scripts/python.exe -m thesis_architecture.research_2026_12.rq3.audit --help` (and `...rq3.audit_open_claims --help`) |
| W6 New variants (V1–V3) | `research_2026_12/run_w6.py`, `analyze_w6.py` | from `thesis_architecture/research_2026_12/`: `../../.venv/Scripts/python.exe run_w6.py --help` (and `analyze_w6.py --help`) |
| W8 Architecture study | `research_2026_12/w8/train_w8.py`, `eval_w8.py` | from `thesis_architecture/research_2026_12/`: `../../.venv/Scripts/python.exe -m w8.train_w8 --help` (and `-m w8.eval_w8 --help`) |
| Section 7a family stratification & RQ1 failures | `research_2026_12/analyze_families_and_failures.py` | from `thesis_architecture/research_2026_12/`: `../../.venv/Scripts/python.exe analyze_families_and_failures.py --help` |
| RQ2 P9 reference hull & E2.8 particle sensitivity | `research_2026_12/analyze_reference_hull.py`, `run_particle_sensitivity.py`, `time_e26_steps_clean.py` | from repo root: `.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_reference_hull.py --help` (likewise `run_particle_sensitivity.py --help`, `time_e26_steps_clean.py --help`) |
| New research test suite (60+ files) | `research_2026_12/tests/test_*.py` | from repo root: `.venv/Scripts/python.exe -m pytest -p no:cacheprovider -p no:dash thesis_architecture/research_2026_12/tests/<file>.py` |
