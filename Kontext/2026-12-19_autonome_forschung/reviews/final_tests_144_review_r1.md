# Unabhängiges Nichtautor-Review: Gemeinsamer Testlauf `#144` und `final_tests_retry.py` (Commit `178130ae3`)

- **Prüfer:** Antigravity (Nichtautor; Commit `178130ae3` wurde von Claude Code erstellt)
- **Datum:** 30.12.2026, ~12:55 MEZ
- **Gegenstand:** Nachtrag in [99_abschlussbericht.md](../99_abschlussbericht.md) (`§9.1` Zeilen 4–5 und Absatz „Zum Testlauf“, `§12` Reproduktion), [final_tests_retry.py](final_tests_retry.py), [final_tests_retry.csv](final_tests_retry.csv), sowie die lokalen Protokolle `runs/logs/final_tests.ps1`, `runs/logs/final_tests.log` und `runs/logs/final_tests_summary.txt`.
- **Rahmenbedingungen:** Rein auf CPU mit Python-Standardbibliothek ([verify_final_tests_144_nonauthor.py](verify_final_tests_144_nonauthor.py)), ohne PyTorch/JAX und ohne GPU-Zugriff (freie Speicherzusage zum Prüfzeitpunkt `1,85–2,5 GiB`, laufende wartende Ketten `e1_sens_e17` und `w8_full_chain` blieben unberührt).
- **Gesamturteil:** **Nach drei Codekorrekturen (`B1`–`B3`) und zwei Textpräzisierungen (`m1`–`m2`) freigegeben (`approve after fixes`).** Die vier offenen Einzeltests in `test_w8_cli.py` (1) und `test_w8_backbones.py` (3) bleiben bis zur Wiederholung ab `5 GiB` freier Speicherzusage offen.

## 1. Forensischer Abgleich aller 94 Testdateien

Das Skript [verify_final_tests_144_nonauthor.py](verify_final_tests_144_nonauthor.py) rekonstruiert den gemeinsamen Lauf vom 30.12. vollständig und widerspruchsfrei:

| Quelle | Umfang | Befund |
|---|---|---|
| `thesis_architecture/research_2026_12/tests/test_*.py` | `94` Dateien | exakte Gesamtmenge |
| `runs/logs/final_tests_summary.txt` (Zeilen 1–30) | `30` Dateien | alle `exit=0` mit Einzelzeile (UTF-8 mit BOM) |
| `runs/logs/final_tests.log` (`11:43:15–12:04:50`) | `64` Restdateien + `1` Abschlusszeile | genau `65` `Out-File`-Zugriffsverweigerungen; exakt `4` Dateien mit Exitcode `≠ 0` (Windows-Zugriffsfehler `0xC0000005`): Block `#46` `test_w6.py` (`2` Punkte), `#50` `test_w8_backbones.py` (`26` Punkte vor Absturz in `test_cfm_overfits_a_tiny_batch`), `#51` `test_w8_cli.py` (`14` Punkte vor Absturz in `test_cli_resume_equals_uninterrupted_and_refuses_changed_config`), `#56` `test_w8_full_budget.py` (`14` Punkte vor Absturz in `test_expected_identity_matches_a_real_train_w8_run`). Alle übrigen `60` Dateien liefen ohne Ausgabe und mit `exit=0`. |
| `runs/logs/final_tests_summary.txt` (Zeilen 31–34, Nachlauf `12:07:45`) | `4` Dateien | `test_w8_full_budget.py` besteht vollständig (`31 passed`); `test_w8_backbones.py` bricht nach `24` Punkten erneut ab. |
| [final_tests_retry.csv](final_tests_retry.csv) (`12:17:16`) | `3` Dateien (`58` Einzeltests) | `test_w6.py`: `14/14 PASSED` (je 1 Absturz bei `dit630` und `rbf`); `test_w8_cli.py`: `14/15 PASSED`, `1 NO_RESULT` (`5` Abstürze bei `test_cli_resume_...`); `test_w8_backbones.py`: **`29/29 NO_RESULT`** (Zeitbudget verbraucht, keine Runde gestartet). |

Die Zählung „**92 von 94 Testdateien bestanden; 4 Einzeltests offen** (`1` in `test_w8_cli.py`, `3` in `test_w8_backbones.py`)“ ist damit anhand der lokalen Protokolle bestätigt.

## 2. Befunde und direkt umgesetzte Korrekturen

### Code-Befunde in `reviews/final_tests_retry.py`

1. **`B1` (Major — Fehlerausgaben verworfen und Endlos-Wiederholungsrisiko bei `code == 1`):** Bisher verwarf `final_tests_retry.py` `stdout`/`stderr` auch bei regulären Testfehlern (`FAILED`/`ERROR`) und bei Fehlern ohne geparste Testzeile (z. B. Sammlungs- oder Fixture-Fehler). Genau deshalb ging im Lauf vom 30.12. die Fehlermeldung des einen regulären Testfehlers in `test_w8_cli.py` verloren. Zudem lief die `while`-Schleife bei `code == 1` ohne neue Testzeile bis `max_rounds` weiter.
   - **Korrektur:** `pytest_run` gibt nun `(returncode, stdout, stderr)` getrennt zurück (verhindert auch, dass `stderr`-Warnungen mit `::` die `--collect-only`-Liste verfälschen). Jeder Lauf mit `code != 0` schreibt das Ende von `stdout` und `stderr` in `--log` (Default `<out>.failures.log`). Bei Pytest-Exitcodes `1..5` ohne Fortschritt bricht die Schleife sofort ab.
2. **`B2` (Major — Speicherprüfung nur einmal beim Programmstart):** `free_commit_gib() < a.min_free_gib` wurde nur einmal vor der Dateischleife geprüft, nicht vor weiteren Runden oder Dateien. Ein Einbruch der Speicherzusage während des Laufs hätte weitere PyTorch-Prozesse gestartet.
   - **Korrektur:** `free_commit_gib()` wird vor jedem `--collect-only` und vor jeder Wiederholungsrunde geprüft; bei Unterschreitung bricht das Skript mit Exitcode `3` sauber ab und sichert die bisherigen Zeilen in `--out`.
3. **`B3` (Minor — unnötiges `--collect-only` nach abgelaufenem Zeitbudget):** Nach Ablauf von `--max_minutes` startete die Dateischleife dennoch ein neues PyTorch-`--collect-only` für `test_w8_backbones.py` (bis 120 s) und schrieb anschließend `29 × NO_RESULT, 0`.
   - **Korrektur:** Bei `time.time() >= end` wird die nächste Datei ohne Prozessstart übersprungen.

Alle drei Korrekturen plus CLI-`--help` und Live-Speicherschranke (`--min_free_gib 9999` → Exit `3`) sind in [verify_final_tests_144_nonauthor.py](verify_final_tests_144_nonauthor.py) mit `6/6` gemockten Standardbibliothek-Prüfungen ohne PyTorch/JAX verifiziert.

### Text-Befunde in `99_abschlussbericht.md`

4. **`m1` (Minor — scheinbarer Widerspruch zwischen Bericht und `final_tests_retry.csv`):** Der Absatz „Zum Testlauf“ in `§9.1` nannte vier offene Tests und verlinkte direkt auf `reviews/final_tests_retry.csv`, ohne zu erwähnen, dass die CSV selbst `30` `NO_RESULT`-Zeilen enthält (`1` in `test_w8_cli.py`, alle `29` in `test_w8_backbones.py`, weil `--max_minutes` vor der zweiten Datei ablief) und die Zahl „26 von 29 bestanden“ aus dem lokalen `runs/logs/final_tests.log` (bzw. `24` im Nachlauf von `final_tests_summary.txt`) stammt.
   - **Korrektur:** In `99 §9.1` explizit klargestellt; Hinweis ergänzt, dass `final_tests_retry.py` nun Fehlerausgaben protokolliert und die 5-GiB-Grenze vor jeder Runde erneut prüft.
5. **`m2` (Minor — Prüfstatus in `99 §10`):** Die neue Testlauf-Prüfung in `99 §10` nachgetragen. (Hinweis zu `check_144_report.py`: die drei gemeldeten „missing scripts“ `test_w6.py`, `test_w8_cli.py`, `test_w8_backbones.py` liegen regulär unter `research_2026_12/tests/`, weil `check_144_report.py` nur den Oberordner prüft; echte fehlende Skripte oder defekte Links gibt es nicht.)
