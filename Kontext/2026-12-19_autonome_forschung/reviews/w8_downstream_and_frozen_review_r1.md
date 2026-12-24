# Unabhängiges Nichtautor-Review: W8-Downstream-Adapter (`w8_planner.py`), eingefrorenes CONF25-Panel (`w8/frozen_conf25/`) und `w8_axis_after_sequence.ps1`

- **Datum:** 2026-12-24
- **Prüfer:** Antigravity (unabhängiger Nichtautor; Code und Läufe stammen von Claude Code, Commits `f0f5a5b26` und `5a1c88e21`)
- **Umfang:**
  1. `thesis_architecture/research_2026_12/w8_planner.py` + `tests/test_w8_planner.py` (Adapter für `#35` Downstream-Checks in RQ1/RQ2)
  2. `Kontext/2026-12-19_autonome_forschung/w8/frozen_conf25/{manifest.json,rows.csv}` (75-Zeilen-Vergleichspanel für `dit630`, `old500`, `selfsup` auf CONF25)
  3. `Kontext/2026-12-19_autonome_forschung/runs/logs/w8_axis_after_sequence.ps1` (Starter-Wrapper für die 14 Achsenläufe nach `gpu_sequence.ps1`)
- **Urteil:**
  - `w8/frozen_conf25/`: **approve** (alle 75 Zeilen vollständig, `w8_confirm.load_frozen` bestanden, Checkpoint-Hashes bitgleich zu `e2_5_curves_conf`).
  - `w8_axis_after_sequence.ps1`: **approve** (14-Zeilen-Wrapper ohne Befund; laufende PID 32168 unberührt).
  - `w8_planner.py`: **approve nach Korrektur** (ein blockierender Befund für dichte Encoder `CE2/CE3/CE4` und ein kleiner Metadatenbefund für direkte Formulierungen `GF3/GF4/GF5` wurden direkt behoben und mit 6 neuen Unit-Tests abgesichert; `w8_planner.py` liegt außerhalb von `w8/` und ist in keinem laufenden Fingerprint enthalten).

## 1. Befunde zu `w8_planner.py`

### B1 (blockierend für `CE2`/`CE3`/`CE4`, behoben): Fehlende Dichte-Packung bei dichten Condition-Encodern
- **Befund:** In der Ausgangsfassung reichte `W8Planner.plan(particles, ...)` ausschließlich den rohen Partikeltensor `(S, 3)` an `formulations.sample` weiter. Die drei dichten Condition-Encoder (`variants.DENSE = ('spectral', 'hybrid', 'patch')` → `CE2`, `CE3`, `CE4`) erwarten jedoch das über `variants.pack(particles, phi)` gepackte Format `(B, S + 4096, 3)` (`eval_w8.py:307-308`). Eine CPU-Sonde gegen `CE2`, `CE3` und `CE4` reproduzierte den Absturz bei allen drei Kandidaten (`RuntimeError: shape '[-1, 64, 64]' is invalid for input of size 2048`). Auch `w8_planner.main()` hätte für einen `CE2/CE3/CE4`-Snapshot versagt.
- **Behebung:** `W8Planner` liest jetzt `self.encoder = getattr(self.model, 'w8_encoder', 'particle_tokens')` und `self.wants_density = self.encoder in variants.DENSE`. `plan(..., phi=None)` packt `phi` automatisch über `variants.pack(parts, phi)`, akzeptiert bereits gepackte Tensoren (`parts.shape[-2] > 4096`) und wirft ohne `phi` einen klaren `ValueError` statt eines undurchsichtigen Reshape-Fehlers. `main()` übergibt `phi=target[1]` bei `planner.wants_density`.
- **Auflage für `#35` (Verdrahtung in `sample_annealed_mission.py` / `run_prior_quality.py`):** Falls ein dichter Encoder (`CE2/CE3/CE4`) ins Downstream-Screening einzieht, muss beim Einbau von `w8:<run>` `phi` an `planner.plan(..., phi=phi)` übergeben werden (analog zum bestehenden `wants_target`-Hook in `sample_annealed_mission.py:339`). Für `BB5` gilt weiterhin die aus Review #111 bekannte Partikelzahl-Bindung `S = 256` (in `run_blind_missions.py` und `run_prior_quality.py` erfüllt).

### m1 (geringfügig, behoben): `steps = 16` für direkte 1-Schritt-Formulierungen (`GF3`/`GF4`/`GF5`)
- **Befund:** `W8Planner.__init__` setzte `self.steps = 16` auch für `regression`, `wta` und `selfsup`. Numerisch ignoriert `formulations.cfm_sample` den Parameter zwar, aber Metadaten und `main()` meldeten 16 statt 1 Schritt (anders als `eval_w8.py:290` und `w8_confirm.py:25`).
- **Behebung:** Für `DIRECT_FORMULATIONS = ('regression', 'wta', 'selfsup')` setzt `W8Planner.__init__` jetzt `self.steps = 1`.

### Geprüft und ohne Befund
- Start-Inpainting und Stufe S0 (`plan` überschreibt Kontrollpunkt 0 nicht; Hindernisübergabe löst `NotImplementedError` aus; fehlender Start löst `ValueError` aus).
- Basisgleichheit zu Stage A (`bspline_basis_matrix(25, 128, 5)` vs. `sa.bspline_basis(25, 128, 5)` innerhalb `1e-6`).
- Determinismus bei festem `x0`, `generator` und globalem `torch.manual_seed` sowie Kompatibilität mit `run_blind_missions.StartErrorProbe`.
- `snapshot_identity()` erfasst vollständigen SHA-256-Hash des Snapshots, `weights`, `run_fingerprint` und `candidate`.

## 2. Prüfung des eingefrorenen CONF25-Vergleichspanels (`w8/frozen_conf25/`)

- **Loader- und Integritätsprüfung:** `w8_confirm.load_frozen('Kontext/2026-12-19_autonome_forschung/w8/frozen_conf25/rows.csv', confirm_shapes.hashes(confirm_shapes.load_conf25(64)))` besteht ohne Fehler (`75/75` Zeilen, je 25 CONF25-Dichten für `dit630`, `old500`, `selfsup`; Manifest-Fingerprint und `grid_sha256` exakt übereinstimmend).
- **Checkpoint-Gleichheit:** Alle drei SHA-256-Hashes in `w8/frozen_conf25/manifest.json` stimmen bitgleich mit `runs/e2_5_curves_conf/manifest.json` überein (`dit630: f4fee97a7021...`, `old500: 318cb7d69084...`, `selfsup: 5b8c97c67f1e...`).
- **Kennzahlenübersicht (Mediane über 25 CONF25-Formen, Stage-A-Paarung mit wahrheitsbedingten Starts):**

| Modell | n | `raw_e_arc_sel` | `q_e_arc_it25` | `q_e_arc_it200` | `qp_e_par_it200` | `sample_ms` | max `start_err_max` | max `start_err_untouched` | max `sampler_max_diff` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dit630` | 25 | 0,5562 | 0,2395 | 0,0985 | 0,0557 | 303,4 | 0,0 | 0,0000 | 4,11e-5 |
| `old500` | 25 | 1,2184 | 0,3928 | 0,0955 | 0,0869 | 440,9 | 0,0 | 0,2138 | 3,36e-4 |
| `selfsup` | 25 | 1,0594 | 0,4064 | 0,1359 | 0,0761 | 39,9 | 0,0 | 0,6044 | 0,0 |

- **Einordnung:** Alle 75 Zeilen sind endlich und positiv; `sampler_max_diff <= 3,4e-4` belegt die Äquivalenz zwischen Deployment- und Harness-Sampler im FP32-Rahmen; `start_err_untouched` dokumentiert sauber den Startfehler von `old500` vor Projektion (`0,2138`) und das Ignorieren des Starts bei `selfsup` (`0,6044`). Ein einzelner `sample_ms`-Ausreißer (`conf_U0414` bei `dit630`: `849,1 ms`) beeinflusst den Median (`303,4 ms`) nicht.

## 3. Prüfung von `w8_axis_after_sequence.ps1`

- Wartet auf `gpu_sequence.log.exitcode` (unabhängig vom Exit-Code, sodass Achsenläufe eine freie GPU nutzen und über `gpu_queue` vor reparierten Stufen weichen), ruft `w8_axis_chain.ps1 -IncludeTR1` auf und gibt `$LASTEXITCODE` unverändert weiter. Kein Befund.

## 4. Tests

- `.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_w8_planner.py`: **9/9 bestanden** (3 bestehende + 3 dichte Encoder `CE2/CE3/CE4` + 3 direkte Formulierungen `GF3/GF4/GF5`).
- `python -m research_2026_12.w8_planner --help` (aus `thesis_architecture/`): Exit 0.
