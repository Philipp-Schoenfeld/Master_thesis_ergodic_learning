# Unabhängige Nichtautor-Prüfung: Startskripte der Zusatzläufe (`#142/#143`) und Testcheckpoint-Löschskript (`#145`)

- **Prüfer:** Antigravity (Nichtautor; Autor der geprüften Commits `385829e86` und `dfb6615c2` ist Claude Code).
- **Datum:** 27.12.2026, ~05:15 MEZ (reine CPU-Prüfung, kein GPU-Eingriff, keine Änderung an laufenden oder fingerprinteten Modulen).
- **Prüfumfang:**
  1. `Kontext/2026-12-19_autonome_forschung/runs/logs/ext_sequence.ps1`, `ext_small_chain.ps1`, `test_ext_sequence.ps1` (Commit `385829e86`).
  2. `thesis_architecture/research_2026_12/prune_smoke_checkpoints.py`, `tests/test_prune_smoke.py`, `runs/logs/prune_145_report.csv` (Commit `dfb6615c2`).

## Urteil

- **`ext_sequence.ps1` / `ext_small_chain.ps1` (`#142/#143`):** **Nach Korrektur von B1 freigegeben (`approve after fix`).**
- **`prune_smoke_checkpoints.py` (`#145`):** **Nach Korrektur von M1 freigegeben (`approve after fix`), Ausführung `--apply` weiterhin erst nach Exit `0` von `w8_axis_chain.log.exitcode` und außerhalb aktiver Zeitmessungen.**

## Befunde

### B1 (blockierend, behoben) — `ext_small_chain.ps1` übergab bei `e28` bloße Run-Namen statt Pfaden an `run_particle_sensitivity.py analyze`
- **Stelle:** `runs/logs/ext_small_chain.ps1`, Zeilen 26–27.
- **Problem:** Der Post-Analyse-Aufruf lautete `--sweep_run e2_8_particles_val --variance_run e2_8_variance_val --timing_run e2_8_timing_val`. Im Gegensatz zu `analyze_e2_ext.py` (das intern `RUNS / name` bildet) und `analyze_e1_smc_tsp.py` liest `run_particle_sensitivity.py analyze` die Argumente als direkte `pathlib.Path`-Pfade (`folder / "manifest.json"`). Nach Abschluss aller drei GPU-Läufe hätte die Auswertung daher garantiert mit `FileNotFoundError` (Exit `4`) abgebrochen.
- **Behebung:** Auf `"$k/runs/e2_8_particles_val"`, `"$k/runs/e2_8_variance_val"` und `"$k/runs/e2_8_timing_val"` korrigiert. Da `ext_small_chain.ps1` noch nicht läuft (nur `ext_sequence.ps1` PID `42768` wartet auf `w8_axis_chain.log.exitcode`), greift die Korrektur sauber vor dem ersten Start.

### M1 (wesentlich, behoben) — `prune_smoke_checkpoints.py` schützte nicht vor paralleler E2.8-Zeitmessung
- **Stelle:** `thesis_architecture/research_2026_12/prune_smoke_checkpoints.py`, Zeile 20.
- **Problem:** `TIMING = r'time_e26_steps_clean|time_end_to_end'` erfasste `run_particle_sensitivity` nicht. Da `ext_sequence.ps1` unmittelbar nach `w8_axis_chain.log.exitcode` erst `e26t` (~6 min) und direkt danach `e28` (`run_particle_sensitivity.py sweep / variance / timing` mit strenger `max/min <= 2,0`-Streuungsprüfung und Exit `5`) startet, hätte ein manuelles `--apply` (Löschen von ~24 GiB auf `C:`) genau in `e28 timing` fallen können.
- **Behebung:** `TIMING` um `run_particle_sensitivity` erweitert und in `tests/test_prune_smoke.py` per neuem Unit-Test `test_apply_refuses_while_timing_runs_and_guards_e28` abgesichert.

### m1 (gering, dokumentiert) — Prüfdetails ohne Handlungsbedarf
- **Manifest-Kompatibilität E2.6:** `time_e26_steps_clean._code_files_like_rq(['dit630', 'unet630', 'old500'])` stimmt bitidentisch mit `runs/e2_6_steps_val/manifest.json` überein (`code equal: True`, `ck equal: True`).
- **Zellenzahlen & `status.json`-Schema in `ext_small_chain.ps1`:** `e26t` (`300`), `e28 sweep` (`600`), `e28 variance` (`300`), `e28 timing` (`240`) und `e19` (`300`) passen exakt zu den jeweiligen Runnern (`total_cells`/`complete_cells` bzw. `total`/`complete`/`budget_hit`). Exit `5` (abgelehnte Zeitstreuung) führt sofort zu Exit `3` ohne unnötige Wiederholungen.
- **Stufenfolge `ext_sequence.ps1`:** Alle 12 Stufen (`e26t`, `e28`, `e19`, `e1_6_sun_chain`, `s2`, `s1`, `s3`, `e17`, `s4`, `s6`, `s8`, `s7`) passen zu den `ValidateSet`-Definitionen und `gpu_queue`-Konventionen. Selbsttest `test_ext_sequence.ps1` bestand 5/5 Fälle (`EXT_TEST_EXIT=0`).
- **Sicherheitswachen `prune_smoke_checkpoints.py`:** Strikte 3-Ordner-Whitelist (`w8_smoke`, `w8_gpusmoke`, `pytest_tmp*`), Symlink- und Pfadgrenzenprüfung, `u(\d+) <= 50`, `git ls-files`-Schutz, Altersgrenze `1 h` und `w8_axis_chain.log.exitcode == 0`-Gate geprüft. Alle 223 Dateien in `prune_145_report.csv` sind unversionierte Smoke-/Pytest-Artefakte.

## Ausgeführte Prüfungen (CPU, ohne GPU)

- `powershell -NoProfile -ExecutionPolicy Bypass -File Kontext/2026-12-19_autonome_forschung/runs/logs/test_ext_sequence.ps1`: **5/5 PASS (Exit 0)**.
- `ext_small_chain.ps1 -Stage {e26t,e28,e19} -DryRun` nach Korrektur B1: alle Pfade und CLI-Flags gegen die echten `argparse`-Definitionen verifiziert.
- `pytest -q thesis_architecture/research_2026_12/tests/test_prune_smoke.py`: **5/5 bestanden** (nach Ergänzung von M1).
