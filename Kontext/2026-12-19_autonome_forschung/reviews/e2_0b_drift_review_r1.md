# Unabhängiges Nichtautor-Review: E2.0b R*-Drift-Prüfung (`reference_drift.py` und `runs/e2_0b_drift6000_val/`)

- **Datum:** 2026-12-24
- **Prüfer:** Antigravity (unabhängiger Nichtautor; Code, Lauf und Auswertung stammen von Claude Code, Commit `08a21d76b`, `#27`)
- **Umfang:** `thesis_architecture/research_2026_12/reference_drift.py`, `tests/test_reference_drift.py`, `Kontext/2026-12-19_autonome_forschung/runs/e2_0b_drift6000_val/{manifest.json,status.json,reference.csv,best_known.csv,drift.csv,drift_summary.csv}` sowie die Zitate in `09_e2_7.md`, `decisions.md` (22.12. 01:10) und `99_abschlussbericht.md` (§5 C26, §8.5).
- **Urteil:** **approve** (keine blockierenden oder wesentlichen Befunde; alle 30 Driftzeilen und beide Zusammenfassungszeilen mit `max |Δ| = 0,0` unabhängig aus den Rohdaten reproduziert; 10/10 Unit-Tests bestanden).

## 1. Unabhängige Daten- und Reproduktionsprüfung (CPU, read-only)

- **Vollständigkeit und Fingerprint:** `status.json` meldet `15/15` abgeschlossene Zellen (`5` Stabilitätsformen × `3` Seeds). Der Manifest-Fingerprint stimmt exakt mit `fingerprint.fingerprint_of(manifest['identity'])` überein. Alle `240/240` Zeilen in `reference.csv` (`5 × 3 × 8 Neustarts × 2 Metriken`) sind zulässig (`feasible == True`) und bei genau `6 000` Iterationen ausgewertet.
- **Minima (`best_known.csv`):** Unabhängige Neuberechnung des Minimums über alle 8 Neustarts in `reference.csv` trifft alle `30/30` Zeilen in `best_known.csv` (sowohl `R_frozen` auf `0,0` Differenz als auch das gewinnende `init`).
- **Paarung gegen `e2_0_ref3000_val`:** Alle `240/240` Neustarts `0..7` stimmen in `init` und `(start_x, start_y)` exakt mit den ersten 8 Neustarts von `e2_0_ref3000_val/reference.csv` überein; alle 5 Zieldichte-SHA-256-Hashes sind identisch.
- **Driftberechnung (`drift.csv` & `drift_summary.csv`):** Exakte Reproduktion mit `max |Δgain| = 0,000e+00`:

| Metrik | Paare | Median-Gewinn `8×6000` vs. `16×3000` | Min / Max | Besser | Schwelle > 5 % | Median über 5 Formmittel | Zusatzprüfung `8×6000` vs. `8×3000` |
|---|---:|---:|---:|---:|---|---:|---:|
| `E_param` | 15 | **+5,62 %** (`0,056229`) | −10,53 % / +17,22 % | 13 / 15 | ausgelöst | +6,94 % (5/5 Formen > 0) | **+9,38 % (15 / 15)** |
| `E_arclen` | 15 | **+16,06 %** (`0,160598`) | −3,86 % / +51,01 % | 12 / 15 | ausgelöst | +12,99 % (5/5 Formen > 0) | **+16,65 % (15 / 15)** |

- **Zusatzbefund aus der unabhängigen 8-gegen-8-Prüfung:** Auf denselben 8 Neustarts (`0..7`) verbessert die Verdopplung von 3 000 auf 6 000 Adam-Schritte `15/15` Paare bei **beiden** Metriken (Median `+9,38 %` bei `E_param`, `+16,65 %` bei `E_arclen`). Die vereinzelten negativen Einträge in `drift.csv` (`2/15` bei `E_param`, `3/15` bei `E_arclen`) stammen daher ausschließlich aus den 8 zusätzlichen Neustarts (`8..15`) von `e2_0_ref3000_val`, nicht aus einer Verschlechterung durch längere Optimierung. Auch nach Form-Aggregation (5 unabhängige Basisformen statt 15 gepoolter Seed-Paare) liegen beide Mediane klar über der 5-%-Schwelle (`+6,94 %` und `+12,99 %`; alle 5 Formen positiv).

## 2. Prüfung von Code (`reference_drift.py`) und Berichtstexten

- **Code-Struktur:** Sauberer Wrapper ohne Änderung des fingerprinteten `build_reference.py`; `try/finally` stellt `_ORIGINAL_PARSE` und `_ORIGINAL_CODE_FILES` zuverlässig wieder her; `--iterations` und `--restarts` gehen vollständig in den Fingerprint ein (Resume-Ablehnung bei Änderung getestet).
- **n1 (Hinweis, keine Codeänderung nötig):** Der Protokollabgleich in `reference_drift.py:125` prüft `("smoke", "shape_set", "obstacles", "grid", "beta")`, nicht explizit `length`, `particles`, `start_family` und `solver_weighting`. Da `drift()` Startkoordinaten und Zieldichte-Hashes paarweise prüft und `e2_0b_drift6000_val` bereits mit identischer Konfiguration gelaufen und eingefroren ist, bleibt `reference_drift.py` unverändert.
- **Berichtstexte:** Alle Zahlen (`5,6 %`, `16,1 %`, `12–13/15`, `51 %` bei `rand_ana_poly_10`) und die methodische Einordnung in `09_e2_7.md`, `decisions.md` (inkl. Korrektur `#59`, dass nur Log-Verhältnisse von `R*` unabhängig sind, Schwellenquoten jedoch nicht) sowie `99_abschlussbericht.md` (§5 C26, §8.5) sind korrekt und vorsichtig formuliert.

## 3. Tests

- `.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_reference_drift.py`: **10/10 bestanden**.
