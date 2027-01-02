# Nichtautor-Review Runde 2: Korrekturen aus `#187` und `tab_part_b_confirmation.tex` (`#188`)

- **Geprüft:** Korrekturen von Claude Code aus Commits `2bc899557` (`#187`) und `71c67070d` (Vorprüfung `#188`) in `export_thesis_tables.py`, `w8_report_plots.py`, `audit_thesis_assets.py`, `build_presentation.py`, `12_thesis_asset_map.md`, `14a_prior_evidence_map.md`, `thesis_assets/latex_tables/tab_part_b_confirmation.tex` sowie den vier offenen Fragen in [thesis_tools_fixes_precheck_188.md](thesis_tools_fixes_precheck_188.md).
- **Prüfer:** Antigravity, 02.01.2027 (Nichtautor der geprüften Korrekturen und der neuen Teil-B-Tabelle).
- **Urteil: nach Korrektur freigegeben.** Alle vier offenen Fragen aus der Vorprüfung wurden geprüft und sauber umgesetzt, die neuen Fehlerabbrüche im Code sind korrekt, und der verbliebene kleine offene Punkt aus Runde 1 (`tracked_only` in `asset_audit_summary.json` bei Git-Fehler) wurde geschlossen.

---

## 1. Prüfung der vier Fragen aus `thesis_tools_fixes_precheck_188.md`

1. **Frage 1 — Urteilsspalte in `tab_part_b_confirmation.tex` („Helps“ bei `mix1` gegen `tours16`):**
   - **Befund (gültig, korrigiert):** „Helps“ legt bei `mix1 vs. tours16` nahe, der reine Prior habe geholfen, obwohl `mix1` selbst eine Tour enthält und gegen `dit630_c1` offen ist (`1,02`, `p = 0,57`).
   - **Korrektur:** Die Urteilsspalte in `export_thesis_tables.py` (und `reviews/check_part_b_table.py`) nutzt nun neutral **`A better`** / **`B better`** / **`Open`**, passend zur Kopfzeile `Comparison (A vs. B)` und der Zählspalte `A better`. Außerdem wurde `PART_B_REVIEW_NOTE` nach Abschluss des Nichtautor-Reviews `#185` (`reviews/part_b_result_review_r1.md`) aktualisiert.
2. **Frage 2 — `12_thesis_asset_map.md` R2.4 („klarer Ausfall“ auf Ringen auch bei 100 Schritten):**
   - **Befund (gültig, korrigiert):** Gegen `tours16` in `regimes_stress_families.csv` ist der Ausfall bei `@25` im Median klar (`3,35× [1,53; 4,61]`, `q90 = 18,4×`, `0/6`, `p = 0,031`), bei `@100` dagegen im Median bei `n = 6` statistisch offen (`1,15× [0,87; 1,87]`, `1/6`, `p = 0,219`); deutlich bleibt dort nur das 90-%-Quantil (`7,5×`).
   - **Korrektur:** Formulierung in `12_thesis_asset_map.md` R2.4 entsprechend getrennt.
3. **Frage 3 — `14a_prior_evidence_map.md` V-9 (`E_truth` gegen `lin+A100`):**
   - **Befund (gültig, korrigiert):** Aus `runs/e1_6_conf/analysis/stats_truth/contrasts.csv` liegt `dit630@0` bei `E_truth(60)` gegenüber `igreedy` zwar bei `0,36–0,43×`, gegenüber `lin+A100` aber bei AK `0,92× [0,79; 0,97]` und bei RBF **`1,19× [1,13; 1,26]` schlechter** (`p_Holm = 8,3·10⁻⁷`). Nur `igreedy` zu nennen wäre einseitig.
   - **Korrektur:** Gegenüberstellung zu `lin+A100` (`AK 0,92×`, `RBF 1,19×` schlechter) in `14a` V-9 ergänzt.
4. **Frage 4 — Logikprüfung der neuen Fehlerbehandlung in `export_thesis_tables.py`, `w8_report_plots.py`, `audit_thesis_assets.py` und `build_presentation.py`:**
   - `export_thesis_tables.py`: `_find_row` bricht bei mehrdeutigen Treffern (`len(matches) > 1`) mit `ValueError` ab; `build_tab_part_b_confirmation` prüft Vollständigkeit (`len(rows) == m`), `family`, `holm_m` und `metric == "E_arclen"`; `build_tab_prefreeze_audit` und `main()` spiegeln reale Zählwerte und beenden bei defekten Links, fehlenden BibTeX-Kernschlüsseln oder abweichender Cluster-Zeilenzahl (`!= 15`) mit Exit 1; `export_all` schreibt alle Tabellen vor dem Link-Audit. **In Ordnung.**
   - `w8_report_plots.py`: `run_confirm_cmd` bricht bei fehlender `inputs.json` oder fehlender `frozen`-CSV sauber mit `FileNotFoundError` ab; `compute_log_ratio_sensitivity` prüft fehlende Einheits-Arrays und hält `m` bei `incomplete_at_cutoff` stabil. **In Ordnung.**
   - `build_presentation.py`: Erweiterte `placeholder_tokens` sind großgeschrieben und passen zum `.upper()`-Abgleich in `validate_deck`. **In Ordnung.**
   - `audit_thesis_assets.py` (offener Punkt 2 aus `thesis_tools_review_r1.md`): Bei einem `git ls-files`-Fehler fiel das Skript auf `rglob("*.png")` zurück, schrieb aber weiter `"tracked_only": true` ins JSON. **Behoben:** `list_png_files` protokolliert über `run_audit` jetzt korrekt `"tracked_only": false` (und `"tracked_only_requested": true`), wenn der Git-Fallback greift; neuer Unit-Test ergänzt.

---

## 2. Verbleibende offene Punkte aus Runde 1 (bewusst offen gelassen)

- **W8-Latenz-Vergleichbarkeit (R1 Offen #1):** Die Latenzen neuer und alter Netze im W8-Plot stammen aus getrennten Messpfaden; die Achsenbeschriftung behauptet keine gleichen Bedingungen mehr. Eine einheitliche GPU-Messung folgt erst nach Abschluss der W8-Volltrainings, falls Geschwindigkeitsaussagen benötigt werden.
- **Archivgrafik in `14a` (R1 Offen #3):** Zeigt weiter den historischen R1-Stand mit deutlichem Warnhinweis in der Bildunterschrift; darf nicht in Thesis oder Folien verwendet werden.
- **Literaturmatrix-Volltexte (R1 Offen #4):** Gehört zu `#189` (muss von einem Nichtautor mit Webzugriff geprüft werden).

---

## 3. Verifikation nach den Korrekturen

- `check_part_b_table.py`: `10/10` Zeilen `ok`, `mismatches: 0`, Holm (`6, 2, 2`) bestätigt.
- `export_thesis_tables.py --compile_check`: `11` Tabellen aus `29` CSVs, `pdflatex` + `bibtex` Exit `0` (`0` Warnungen, `0` undefinierte Zitate/Verweise), `0` defekte Links.
- `audit_thesis_assets.py --check_doc 12_thesis_asset_map.md --strict_doc --strict_png`: Exit `0`, alle PNGs und Links bestanden.
- `pytest` über `test_export_thesis_tables.py`, `test_thesis_assets.py`, `test_build_presentation.py`, `test_w8_report_plots.py`, `test_prior_evidence_map.py` (`38/38`, inkl. neuem Fallback-Test) sowie `test_report_prior_advantages.py` und `test_part_b.py` (`14/14`, gesamt `52/52`) bestanden.
