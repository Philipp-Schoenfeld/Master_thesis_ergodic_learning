# Unabhängiges Implementierungsreview E1.9-CONF (`tsp_ucb` und `smc` auf CONF25, `#155`)

- **Prüfer:** Antigravity (Nichtautor). Autor von Präregistrierung, Auswertung und Kette ist Claude Code (Commit `ad5d824b9`). Der Läufer `run_blind_smc_tsp.py` wurde bereits früher unabhängig geprüft ([extension_implementation_136_r1.md](extension_implementation_136_r1.md)) und ist unverändert.
- **Datum:** 27.12.2026, vor der ersten CONF25-Mission von `tsp_ucb` oder `smc` (`runs/e1_9_smc_tsp_conf` existiert nicht).
- **Urteil:** nach zwei kleinen Absicherungen **freigegeben (`approve`)**.

## Geprüfte Punkte

| Punkt | Ergebnis |
|---|---|
| Präregistrierung (`decisions.md` 27.12. 19:05) | Vollständig und vorab fixiert: primäre Familie `tsp` (`tsp_ucb` gegen `dit630@0`, `igreedy`, `gpmi1`, 6 Tests je Endpunkt), sekundäre Familie `smc` (`smc` gegen `dit630@0`, `igreedy`, `lin+A100`, 6 Tests je Endpunkt), bedingte sekundäre Familie `sun` (`tsp_ucb` gegen `dit630+S60`, 2 Tests je Endpunkt, nur bei vollständigem `e1_6_sun_conf`). Einseitige Richtung streng aus dem eingefrorenen VAL-Median (`val_directions.csv`), `p = 1` bei VAL-Median 0 (`rbf smc vs dit630@0 RMDT90`), konservatives `p = 1` bei vorzeitigem Missionsende innerhalb eines H-Fensters, klare Leseregel für RQ1 (RMDT90 gegen `dit630@0` je Kernel). |
| Eingefrorene Richtungen (`e1_9_conf/val_directions.csv`) | Alle 28 Zeilen vollständig unabhängig direkt aus den Roh-CSVs von E1.1, E1.4, E1.8 und E1.9 nachgerechnet ([verify_e19_and_conf_nonauthor.py](verify_e19_and_conf_nonauthor.py)): `max |Δ| = 0,000e+00` für Mediane, Mittelwerte, `p_observed`, `p`, `p_holm`, `n_better`, `n_nonzero`, `short_window_missions` und `reject_holm`. Zudem reproduziert `analyze_e1_smc_tsp_conf.py freeze --out <tmp>` alle 28 Zeilen mit `max |Δ| = 0,000e+00`. |
| Protokoll- & Parameterprüfung (`load_runs`) | `fac.check_compatible` prüft Protokoll, Checkpoints, gemeinsame Code-Hashes, `H_ref` und Analyse-Einstellungen gegen `e1_6_conf`; `runner_extension()` prüft exakt `smc_tsp_v1` (`tsp_n_points=12`, `tsp_min_dist=0.10`, `tsp_source='phi'`, `tsp_fill=True`, `smc_step=0.025`, `smc_headings=32`). `CONF25`-`truth_sha256` wird über `rbm.protocol_config` identisch geprüft. |
| Ersatzlauf ohne und mit `E1.6-Sun` | Sowohl `with_sun = False` (24 Familienzeilen) als auch `with_sun = True` (28 Familienzeilen, davon 4 `sun`-Zeilen mit `family_size = 2`, `dit630+S60` in `e19_conf_rates.csv` und `e19_conf_exploratory.csv`) end-to-end über umbenannte `e1_6_conf`-Missionen geprüft und bestanden. |
| Startskript (`runs/logs/e1_9_conf_chain.ps1`) & `Test-DiskOk`-Korrekturen | `-DryRun` bestanden; PowerShell-5.1-Syntax (`elseif (++$free -lt 2)`) direkt verifiziert; `Test-DiskOk` gibt in `e1_9_conf_chain.ps1`, `e1_6_sun_chain.ps1` und `e1_s2_gpmi_chain.ps1` sauber `Write-Host` + `$false` zurück (keine Pipeline-Verunreinigung). Wartet auf `e1_6_sun_chain.log.exitcode` (5-s-Poll, sauber vor `ext_sequence.ps1` mit 120-s-Poll), belegt `gpu_queue/e19conf.request`, wartet über `Wait-Free` auf laufende W8-/Extension-GPU-Prozesse, räumt `$req` im `finally`-Block vor der CPU-Analyse (`--device cpu --threads 2`) auf. |

## Befunde

- **m1 (behoben in `analyze_e1_smc_tsp_conf.py`):** `sun_ready()` prüfte bisher `missions.csv`, `horizons.csv` und `analysis_config.json`, nicht aber `rounds_info.csv`, das in `main()` für jeden Eintrag in `runs` gelesen wird. `rounds_info.csv` wurde in `sun_ready()` ergänzt und in `add_e_truth()` eine `Earc_60 > 0`-Prüfung (wie in `analyze_e1_gpmi_conf.py`) ergänzt.
- **m2 (behoben in `tests/test_e1_smc_tsp_conf.py`):** Der `with_sun = True`-Zweig (der nach Abschluss von `e1_6_sun_chain.ps1` produktiv greift) war bisher nicht in den Unit-Tests abgedeckt. Ein neuer Test `test_with_sun_branch_evaluates_all_three_families` deckt ihn nun ab.
- **m3 (Hinweis, keine Änderung nötig):** Bei `short_window_missions > 0` setzt `family_rows()` sowohl `p` als auch `p_two` auf `1.0` (etwas strenger als `analyze_e1_gpmi_conf.py`, verhindert eine `contradicted`-Wertung über verkürzte Fenster; `p_observed` bleibt separat protokolliert). `e1_9_conf_chain.ps1` prüft nur die Existenz dieser Review-Datei, nicht das Urteilswort — da diese Datei erst mit Freigabe angelegt wird, ist das praktisch unkritisch.

## Reproduktion

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'; $env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_e1_smc_tsp_conf.py thesis_architecture/research_2026_12/tests/test_smc_tsp.py
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_e19_and_conf_nonauthor.py
powershell.exe -NoProfile -ExecutionPolicy Bypass -File Kontext/2026-12-19_autonome_forschung/runs/logs/e1_9_conf_chain.ps1 -DryRun
```
