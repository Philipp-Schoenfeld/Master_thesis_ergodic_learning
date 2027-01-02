# Nichtautor-Review: `tour_pool.py`, `analyze_tour_pool.py` und `14b_test_plan.md` §1

- **Geprüft:** Commit `fc9d016fa` (`thesis_architecture/research_2026_12/tour_pool.py`, `analyze_tour_pool.py`, ursprüngliche `tests/test_tour_pool.py`, `prior_advantages/tour_pool/{clock,probe,contrasts,equal_time,tails}.csv`, [14b_test_plan.md](../14b_test_plan.md) §1). Autor: Claude Code (`#174`).
- **Prüfer:** Antigravity (`2027-01-02 07:10 MEZ`). **Offenlegung / Abgrenzung:** Antigravity hat in Commit `b256b62ff` den nachgelagerten Auswertungsteil von `tour_pool_regimes.py` und `14b_test_plan.md` §2–§6 geschrieben. Dieses Review prüft daher **ausschließlich** Claude Codes Teil (`fc9d016fa`: `tour_pool.py`, `analyze_tour_pool.py`, `14b` §1). Abschnitt 2 von `14b_test_plan.md` (`tours16`-Tor auf Hindernissen und Stress-126) bleibt ausdrücklich als ungeprüft zur Prüfung durch Codex oder Claude Code markiert.
- **Betriebsbedingungen:** Reine CPU-Prüfung (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`), kein GPU-Zugriff, laufendes W8-Training (`BB0-s42-full`) unberührt.

## Urteil

**`approve after minor fixes` (`tour_pool.py`, `analyze_tour_pool.py` und `14b` §1 freigegeben; §2 von `14b` bleibt für einen Nichtautor von `b256b62ff` offen).**

## Unabhängige Nachrechnung und Code-Prüfung

1. **Tests:** `pytest thesis_architecture/research_2026_12/tests/test_tour_pool.py -v` → **`5 passed` (5,27 s)**.
2. **Bytegleiche Reproduktion:** `analyze_tour_pool.py --probe <temp_dir>` auf Kopien von `probe.csv` und `clock.csv` reproduziert sämtliche abgeleiteten Tabellen **bitidentisch**:
   - `contrasts.csv`: identisch (`18 886` Bytes),
   - `equal_time.csv`: identisch (`12 151` Bytes),
   - `tails.csv`: identisch (`2 709` Bytes),
   - CPU-gegen-CUDA-Abgleich (`net_cpu_check` vs. gespeicherte `dit630_c1`): `|log E_arclen|` Median `6,67·10⁻⁸`, Max. `3,79·10⁻⁴`.
3. **Zeitmessung (`clock.csv`, `n = 50` warme Wiederholungen über 25 VAL-Formen):**
   - `one_exact` (`exact_max=12`): Median `0,2380 s` (Max. `0,3508 s`),
   - `one_2opt` (`exact_max=0`): Median `0,0123 s` (Max. `0,0883 s`),
   - `diverse16_2opt` (`tours16`): Median `0,1510 s` (Max. `0,8806 s`),
   - daraus abgeleitete geschätzte Startzeiten vor Adam: `tsp_jitter16` `0,043 s`, `tours16` `0,181 s`, `dit630_c1` `0,189 s`, `mix1` `0,202 s` (`0,00265 s/Adam-Schritt`).
4. **Fairness- und Paarungsprüfung in `tour_pool.py`:**
   - Kandidat 0 ist ungestört (`MIN_DIST = 0.10`, unveränderte Dichte), Kandidaten `1..n-1` nutzen log-normales Zellrauschen (`FIELD_NOISE = 0.5`) und `MIN_DIST_RANGE = (0.07, 0.15)` mit deterministischem `np.random.default_rng(seed)` aus `RngStreams("RQ2", shape, seed)`.
   - `patch.object(tsp_tour, "tsp_open_path", ...)` stellt das Original nach Verlassen des Kontextmanagers zuverlässig wieder her (per Test abgesichert).
   - Startpaarung gegen gespeicherte `dit630_c1`- und `tsp_fill`-Läufe wird auf `1e-6` geprüft; `A` und `greek_upper_0` werden über `merge_val_duplicate=True` zu einer Dichte zusammengefasst (`n = 24`).

## Kleinbefunde

- **m1 (Rundung in `14b` §1 Tabelle 2, direkt behoben):** Die Spalte „Zeit“ nennt `0,58 s` bei `150 / 200` Schritten; tatsächlich beträgt `seconds_a` für `dit630_c1@150` `0,586 s` (gerundet `0,59 s`) und `seconds_b` für `fast_2opt@200` `0,572 s` (`0,57 s`) unter der Grenze `0,60 s`. In `14b` §1 präzisiert (`0,31–0,32 s` bzw. `0,57–0,59 s`).
- **m2 (Konstruktion von `tsp_2opt` für `#175`, Hinweis für Umsetzung):** `tour_pool(..., diverse=False)` wiederholt eine 2-opt-Tour ohne das `0,01`-Kontrollpunktrauschen von `run_prior_quality.initial()`. Für die Zeitmessung in `clock.csv` ist das vernachlässigbar (`< 0,1 ms`); im Bestätigungslauf `#175` muss `tsp_2opt` das identische `0,01`-Rauschen aus `streams.seed_of("solver")` erhalten, damit es exakt `tsp_fill` mit `exact_max=0` entspricht.
- **m3 (Dokumentierte Näherung auf CONF25 in `equal_time.csv`):** Für `CONF25:tsp_fast_2opt` werden gespeicherte `exact_max=12`-Energien mit der `2-opt`-Startzeit kombiniert (in `reviews/prior_evidence_map_review_r1.md` B1 offengelegt). Der Bestätigungslauf `#175` misst echte `2-opt`- und `tours16`-Läufe samt direkter Wanduhrzeit ohne diese Näherung.
