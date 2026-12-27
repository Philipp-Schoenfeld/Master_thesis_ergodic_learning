# Unabhängige Nichtautor-Prüfung: `#144` (`analyze_rq1_combined.py`, `rq1_combined/*` und gekürzter Zwischenstand `99_abschlussbericht.md`)

- **Prüfer:** Antigravity (Nichtautor; Autor von Commit `8973a4e6c` ist Claude Code).
- **Datum:** 27.12.2026, ~05:15 MEZ (CPU-only, lesend auf Laufdaten, keine GPU-Last).
- **Prüfumfang:**
  1. `thesis_architecture/research_2026_12/analyze_rq1_combined.py` und `tests/test_rq1_combined.py`.
  2. Alle vier Tabellen und die Abbildung unter `Kontext/2026-12-19_autonome_forschung/rq1_combined/`.
  3. `08_rq1_e1_1.md` §19 sowie die gekürzte Zwischenfassung von `99_abschlussbericht.md` (alle 12 Abschnitte).

## Urteil

- **`analyze_rq1_combined.py` und `rq1_combined/*` (beschreibend, VAL):** **Freigegeben (`approve`).**
- **`08_rq1_e1_1.md` §19 und gekürzter Zwischenstand `99_abschlussbericht.md` (Stand 27.12.2026 vor W8-Varianten/Volltrainings und Zusatzläufen):** **Nach kleinen Korrekturen (m1–m4) freigegeben (`approve after minor fixes`).** Die Endfassung nach Abschluss von W8 und den Zusatzläufen (`#148`) benötigt eine gesonderte Abschlussprüfung.

## Unabhängige Nachrechnung (ohne Aufruf von `analyze_rq1_combined.py`)

Direkt aus den gespeicherten Auswertungen `runs/{e1_1_main_val,e1_4_factorial_val,e1_8_gpmi_val}/analysis/{missions,horizons,rounds_info}.csv` sowie `runs/e1_0_href_val/h_ref.json` (`3 900` Missionen, `26` Verfahren ohne `gpmi4`, `24` Dichten mit `A`/`greek_upper_0` zusammengelegt):

| Tabelle / Prüfung | Umfang | Maximale Abweichung | Ergebnis |
|---|---|---:|---|
| `rq1_combined/best_per_horizon.csv` (`D = 5..60`) | 26 Verfahren × 2 Kernel × 7 Horizonte | `0,000e+00` | alle Mediane, Ränge und Fett-Markierungen (`gap_hi < 0`) exakt bestätigt |
| `rq1_combined/learned_vs_other.csv` | 14 Horizontzeilen | `0,000e+00` | alle `gap`, `n_learned_better`, `n_units = 24` exakt bestätigt |
| `rq1_combined/recovery_distance.csv` | 52 Zeilen (`rec90`, `rmdt90`) | `0,000e+00` | alle 10 Zeilen in `99 §3.1` auf gerundete Stellen exakt |
| `rq1_combined/recovery_rounds.csv` (`0,90`) | 24 Erweiterungszeilen direkt aus `rounds_info.csv` (`hellinger_end`) | `0,00e+00` | `rmrt90` und `p_recovered` für alle 12 Erweiterungsverfahren exakt |
| `rq1_combined/fig_rq1_combined.png` | visuelle Prüfung | – | weißer Hintergrund, lesbare Legende ohne Überlappung, konsistente Farben/Stile |
| `reviews/check_144_report.py` + Stichproben gegen CSVs | 63 Links, 43 Skripte, 33 Ausgabeordner, Kennzahlen §§1–12 | 0 kaputte Links/Pfade | alle geprüften Kernwerte aus E1.1/E1.4/E1.6/E1.8/E2.1/E2.3/E2.5/E2.6/W6/W8 bestätigt |

## Befunde (gering, direkt behoben)

- **m1 (Rundung in `08_rq1_e1_1.md` §19):** Zwei Intervallgrenzen in §19 wichen um `0,1` von `rq1_combined/recovery_rounds.csv` ab: `rbf dit630+S60` `rmrt_lo = 7,8472` rundet auf **`7,8`** (zuvor `7,9`), und `rbf lin+S60` `rmrt_hi = 10,6458` rundet auf **`10,6`** (zuvor `10,7`). Direkt korrigiert.
- **m2 (AK-Vorbehalt bei `D = 5` in `99 §3.2` und `08 §19`):** Gemäß dem freigegebenen Review `#102` ([ak_refit_control_review_r1.md](ak_refit_control_review_r1.md)) darf die AK-Rangfolge vor dem ersten Fit (einschließlich `lawn` bei `D = 5`, Abweichung im Median `8,6 %`) nicht interpretiert werden. `99 §3.2` zeigte `D = 5` für AK (`lin@0`) und kommentierte `igreedy`/`gpmi1` bei `D = 5` ohne direkten Hinweis auf §8 Punkt 11. Ein expliziter Satz wurde in `99 §3.2` und `08 §19` ergänzt.
- **m3 (Präzisierung einzelner Formulierungen in `99`):**
  1. `§1` („Fehler `E_truth` um den Faktor 0,34 bis 0,43 kleiner“) war im Deutschen missverständlich und wurde zu „beim 0,34- bis 0,43-Fachen von `igreedy` (in den drei auf CONF25 bestätigten Vergleichen)“ präzisiert (`0,340`, `0,363`, `0,433`).
  2. `§3.1` erläutert nun direkt unter der Tabelle, dass `erholt`/`RMDT90` auf `D = 60` und `Runden` (`RMRT90`) auf `K = 12` bezogen sind (erklärt `0,93` vs. `0,94` bei `ak dit630+S60` wegen der einen Mission mit `D = 59,54`).
  3. `§3.6` ergänzt in Klammern, dass der `2,10×`-Gegensatz von `gpmi1` für RBF gilt, während `gpmi1` bei AK in `E_truth` auf Augenhöhe mit `dit630@0` liegt (`0,98×`, aus [v3_e18_result_review_r1.md](v3_e18_result_review_r1.md)).
- **m4 (Prüfstatus):** Header, `§10` in `99_abschlussbericht.md` sowie `08 §19` auf den aktuellen Prüfstand aktualisiert (inkl. Verweis auf [ext_and_prune_review_r1.md](ext_and_prune_review_r1.md)).

## Ausgeführte Tests

- `pytest -q thesis_architecture/research_2026_12/tests/test_rq1_combined.py`: **4/4 bestanden**.
- `reviews/check_144_report.py` nach Korrekturen: 0 kaputte Links, 0 fehlende Skripte, 0 fehlende Ausgabeordner.
