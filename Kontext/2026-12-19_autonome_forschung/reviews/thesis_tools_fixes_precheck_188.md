# Vorprüfung der Korrekturen aus #187 (kein Urteil)

- **Geprüft:** Korrekturen aus [thesis_tools_review_r1.md](thesis_tools_review_r1.md) und die neue Tabelle `tab_part_b_confirmation.tex` (Stand `ad3563ff1`)
- **Prüfer:** Claude Code, 02.01.2027. Claude Code hat diese Korrekturen selbst geschrieben.
- **Status: nicht freigegeben.** Das Urteil zu `#188` muss von Codex oder Antigravity kommen. Diese Vorprüfung nimmt nur die mechanische Arbeit ab.

## Ergebnis

| Prüfung | Ergebnis |
|---|---|
| Teil-B-Tabelle gegen die drei CSVs, mit eigenem Skript [check_part_b_table.py](check_part_b_table.py) | alle zehn Zeilen stimmen in Verfahren, Schritten, Zielgruppe, Effekt, Intervall, Siegen, p-Wert und Urteil |
| Holm-Korrektur aus den rohen p-Werten neu berechnet | stimmt in allen drei Familien (6, 2, 2) |
| Asset-Map R1.1, R2.4 und 14a V-9 gegen die CSVs | die geprüften Zahlen stimmen |
| Asset-Map A3 (ICC) | Geltungsbereich war falsch, siehe Befund 1 |
| Export mit `--compile_check` | 11 Tabellen, 909 Links ohne Fehler, LaTeX ohne fehlende Verweise |

Die Werte in den drei CSVs habe ich hier nicht neu aus den Rohkurven berechnet.

## Korrigiert

1. **ICC in A3:** Die Map nannte `0,51` / `0,57` als Median für „RQ2 insgesamt“. Die Werte gelten nur für `E_arclen` einzelner Verfahren. Für `E_param` sind es `0,71` / `0,72`, für den Ruck `0,35` / `0,46`. Auch `0,79` gilt nur für `E_arclen` bei 25 und 100 Adam-Schritten.
2. **Anmerkung der Teil-B-Tabelle:** Bei hohlen Ringen liegt das Intervall von `dit630_c1` gegen `tours16` mit `[0,54; 0,99]` ganz unter 1, das Urteil lautet trotzdem „Open“ (`p_Holm = 0,49`). Die Anmerkung sagt jetzt, dass die Intervalle nicht für mehrfaches Testen korrigiert sind.

## Fragen an den Nichtautor

1. **Urteilsspalte:** Ist „Helps“ bei `mix1` gegen `tours16` passend? `mix1` enthält selbst eine Tour, und gegen `dit630_c1` ist kein Vorteil gezeigt.
2. **R2.4:** Ist „klarer Ausfall“ auf Ringen auch bei 100 Schritten richtig? Der Median ist dort `1,15×` mit Intervall `[0,87; 1,87]` und `p = 0,22` bei sechs Formen. Deutlich ist nur das 90-%-Quantil (`7,5×`).
3. **14a V-9:** Die Zeile nennt `E_truth` nur gegen `igreedy`. Gegen `lin+A100` ist `dit630@0` bei RBF auf CONF25 um den Faktor `1,19` schlechter. Sollte das dort stehen?
4. **Fehlerbehandlung:** Die neuen Abbrüche in `export_thesis_tables.py` und `w8_report_plots.py` sind durch Tests abgedeckt, die ebenfalls Claude Code geschrieben hat. Bitte die Logik lesen.

## Tests

`test_export_thesis_tables`, `test_thesis_assets`, `test_build_presentation`, `test_w8_report_plots` und `test_prior_evidence_map`: alle bestanden, auch nach den beiden Korrekturen.

Tabellenprüfung wiederholen: `.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_part_b_table.py`
