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
