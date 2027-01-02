# Unabhängiges Nichtautor-Implementierungsreview: W8-Kürzung (#178)

- **Geprüfte Änderungen:** `Kontext/2026-12-19_autonome_forschung/w8/full_budget_selection.json`, `Kontext/2026-12-19_autonome_forschung/w8/full_budget_selection_2026-12-27.json`, `Kontext/2026-12-19_autonome_forschung/07_architecture_study.md`, `Kontext/2026-12-19_autonome_forschung/runs/logs/w8_full_chain.ps1`, `thesis_architecture/research_2026_12/w8_full_budget.py`, `thesis_architecture/research_2026_12/w8_confirm.py`, `thesis_architecture/research_2026_12/tests/test_w8_full_budget.py`, `thesis_architecture/research_2026_12/tests/test_w8_confirm.py` (Umsetzung nach [reviews/w8_amendment_review_r1.md](w8_amendment_review_r1.md)).
- **Prüfer (Nichtautor):** Antigravity (`2027-01-02 06:52 MEZ`).
- **Betriebsbedingungen:** Reine CPU-/Leseprüfung; laufender Block `BB0-s42-full` unberührt.

## Urteil

**`approve` (freigegeben für Commit und Neustart von `w8_full_chain.ps1` nach Exit 4).**

Alle Auflagen aus [w8_amendment_review_r1.md](w8_amendment_review_r1.md) sind sauber umgesetzt und durch Unit-Tests sowie Live-Trockenläufe abgesichert:

1. **Fingerprint-Schutz (`w8/*.py`):** Keine Datei unter `thesis_architecture/research_2026_12/w8/` wurde verändert (`code_hash()` bleibt unverändert `2a7faa17b9efdb63e53ff8b86c309a3ad8d288bc77d96cb1a4732d97741d560a`). `BB0-s42-full` setzt nahtlos fort; `CE4-s42` behält `mode=continue_screening` ab Schritt `13 320`.
2. **Auflage M1 (`w8_confirm.py`, feste Holm-Familiengröße `m = 2`):** `comparisons(..., incomplete=late)` nimmt jeden am Stichtag unvollständigen Auswahlkandidaten mit `p = 1.0` und `status = 'incomplete_at_cutoff'` in `primary` auf, bevor `stats.holm` läuft. `test_w8_confirm.py::test_paired` prüft explizit `p_holm(BB1) == min(1, 2 * p_raw(BB1))` bei fehlendem `BB2`.
3. **Auflage M2 (Stichtag `2027-01-09T00:00:00+01:00` in `full_budget_selection.json` und `w8_full_budget.py`):** `validate_selection()` verlangt zeitzonenbehaftete ISO-Zeitstempel und verbietet Stichtage auf `BB0`. `trained_at()` prüft ausschließlich den finalen Snapshot `u119880.pt` (mtime) plus den letzten `summaries.jsonl`-Eintrag (`reason == 'done'`, `step == 119880`, passender Kandidat und Seed). `missed_cutoff()` filtert rein nach Uhrzeit. `test_cutoff_uses_only_the_completion_time` prüft Grenzwert, Überschreitung um 1 s und `reason='time_budget'`.
4. **Auflage m1 (`07_architecture_study.md` und Cluster-Option):** Die Kürzung nennt für `CE1` explizit Median `Q = 0,0902`, `0,975` gepaart gegen `BB2`, `1,057` gegen `BB0`, `51 h` und `294 ms`; die ursprüngliche Auswahl bleibt als `w8/full_budget_selection_2026-12-27.json` erhalten und `w8_full_table.tsv` bleibt als 15-Läufe-Cluster-Option dokumentiert.
5. **Reihenfolge und Kette:** `w8_full_chain.ps1` erlaubt `6,9,12,15` Jobs; `w8_full_budget plan --resolve`, `w8_full_budget table --verify_screen` und `w8_full_chain.ps1 -DryRun` liefern alle 9 Jobs in der exakt festgelegten Reihenfolge (`BB0-42`, `CE4-42/43/44`, `BB0-43/44`, `BB2-42/43/44`) ohne Fehler.

## Ausgeführte Prüfungen

- `.venv\Scripts\python.exe -m pytest thesis_architecture/research_2026_12/tests/test_w8_full_budget.py thesis_architecture/research_2026_12/tests/test_w8_confirm.py thesis_architecture/research_2026_12/tests/test_tour_pool.py -q` → **`40 passed` in 59,07 s**.
- `powershell.exe -NoProfile -ExecutionPolicy Bypass -File Kontext/2026-12-19_autonome_forschung/runs/logs/w8_full_chain.ps1 -DryRun` → **Exit 0, 9 Jobs in exakter Reihenfolge**.
- `$env:PYTHONPATH='thesis_architecture'; .venv\Scripts\python.exe -m research_2026_12.w8_full_budget table --verify_screen --out "$env:TEMP\w8_table_check.tsv"` → **Exit 0, 9 Zeilen geprüft**.

## Hinweis (kein Befund)

In `w8_confirm.py::comparisons()` greift die Schleife über `incomplete` auf `out[0]` zu. Das setzt voraus, dass mindestens ein Vergleichskandidat neben `BB0` abgeschlossen ist (also der Kern `{BB0, CE4}` fertig wurde); genau dafür gilt nach `decisions.md` die Regel, bei Ausfall des Kerns ohnehin nur beschreibende VAL-Werte auszugeben.
