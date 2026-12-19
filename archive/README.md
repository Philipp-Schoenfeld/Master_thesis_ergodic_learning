# Archive

Tracked files that are no longer part of any workflow. They were moved here with `git mv` on
2026-12-19 (W2b cleanup of the autonomous research program, see
`Kontext/2026-12-19_autonome_forschung/04_cleanup_log.md`). Nothing was deleted; the full history
of each file is still available with `git log --follow <new path>`.

Before moving, every file was checked for references in code, shell/SLURM scripts and docs
(`grep` over `*.py`, `*.bash`, `*.sh`, `*.md`): none were found. The scripts use paths relative to
their old location, so to run one again, copy it back to its original folder first.

| New location | Old location | Why archived |
|---|---|---|
| `one_off_fixes/fix_all_runners.py`, `fix_bash.py`, `fix_run_str.py` | repo root | One-off regex rewrites of runner and bash scripts that were already applied. |
| `scratch/scratch_plot_grid.py` | repo root | Scratch-pad plotting script. |
| `scratch/scratch_organic.py` | `thesis_architecture/ergodic_dataset_generator/` | Scratch-pad script for organic shapes. |
| `dataset_generator_debug/debug_<name>.py` (12 files: crash, drawn, fonts, fonts2, init, inverse, inverse2, lissajous_init, lqrax, pid, svgd_init, viz) | `thesis_architecture/ergodic_dataset_generator/test_<name>.py` | Debug scripts without assertions that run plotting code at import time and write PNGs into the working directory. Named `test_*.py`, so pytest collected and executed them. Renamed to `debug_*` to stop that. |

Also done (not a move): `.~lock.Meeting_14_August.odp#` (LibreOffice lock file) was removed from the
git index with `git rm --cached`; the file itself stays on disk and `.gitignore` already ignores
`.~lock.*#`.

Deliberately **not** moved (see the cleanup log for reasons): `thesis_architecture/test_ias_logo_pipeline.py`
(referenced by the unet2 design documents and edited in the unet2 worktree), the SLURM `.out/.err`
logs, meeting files and older root entry points, and all tracked data files.
