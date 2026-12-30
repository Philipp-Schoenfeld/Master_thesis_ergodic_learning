# Unabhängiges Nichtautor-Review: Letzte vier W8-Tests und Absturzursache `#165` (Commit `5a0a1714f`)

- **Prüfer:** Antigravity (Nichtautor; Commit `5a0a1714f` wurde von Claude Code erstellt)
- **Datum:** 30.12.2026, ~20:50 MEZ
- **Gegenstand:** Commit `5a0a1714f` (`Letzte vier W8-Tests bestanden, Absturzursache geklaert (#165)`): [final_tests_retry.py](final_tests_retry.py) (`--visible_gpu`), [final_tests_165_cli.csv](final_tests_165_cli.csv), [final_tests_165_backbones.csv](final_tests_165_backbones.csv), [final_tests_165_cli_masked.csv](final_tests_165_cli_masked.csv), [final_tests_165_cli_masked.failures.log](final_tests_165_cli_masked.failures.log) sowie die Änderungen in [99_abschlussbericht.md](../99_abschlussbericht.md) (`§9.1`, `§10`, `§12`) und [decisions.md](../decisions.md).
- **Rahmenbedingungen:** Keine Eingriffe in laufende GPU-Ketten (`e1_0_href_stress` lief störungsfrei bei `98 %` GPU / `1 962 MiB` VRAM weiter, `0` Fehler in `e1_sens_e17.log`, `8,91–9,15 GiB` freie Speicherzusage). Unabhängige Prüfung per Windows-Ereignisprotokoll, statischer Codeprüfung, Standardbibliothek-Testskript ([verify_final_tests_165_nonauthor.py](verify_final_tests_165_nonauthor.py)) und eigener Live-Reproduktion des exakten Berichts-Befehls aus `99 §12` in einem frischen Temp-Ordner.
- **Gesamturteil:** **Nach zwei Kleinpräzisierungen (`m1`–`m2`) freigegeben (`approve after minor fixes`).** Alle 94 Testdateien der Forschungssuite sind damit vollständig bestanden und unabhängig geprüft; der gesamte Zwischenstand vom 30.12. ist wieder zu **100 % unabhängig geprüft**.

## 1. Unabhängige Live-Reproduktion und Befundabgleich

1. **Eigene Live-Reproduktion (`--visible_gpu`, frischer Temp-Ordner, `4m 21s`, CPU):**
   - `test_w8_cli.py`: **`15/15 PASSED`**, `rounds=1`, `exit_codes=[0]`, `crashes={}`.
   - `test_w8_backbones.py`: **`29/29 PASSED`**, `rounds=1`, `exit_codes=[0]`, `crashes={}`.
   - Gesamt-Exitcode `0`, `45` CSV-Zeilen (Kopfzeile + `44` Tests), keine `.failures.log`-Datei erzeugt.
   - `e1_0_href_stress` lief während der gesamten Ausführung ohne Fehler und mit unveränderter VRAM-Belegung weiter (`795/1 512` → `805/1 512`).
2. **Code-Prüfung auf reine CPU-Ausführung:**
   - Weder `test_w8_cli.py` noch `test_w8_backbones.py` referenziert `'cuda'` oder ruft `torch.cuda` direkt auf; alle Modelle und Trainingsaufrufe erzwingen explizit `'cpu'` bzw. `--device cpu`. In `w8/train_w8.py` sind alle `torch.cuda.*`-Aufrufe hinter `device.type == 'cuda'` bzw. `particles.is_cuda` geschützt (`torch.cuda.is_available()` wird lediglich für den CLI-Default ausgewertet, mit `PYTORCH_NVML_BASED_CUDA_CHECK=1` ohne CUDA-Kontext). Die Aussage „die Rechnung lief weiter auf der CPU“ ist damit bestätigt.
3. **Forensischer Abgleich gegen das Windows-Ereignisprotokoll (`Application`, Event-ID `1000`):**
   - Alle fünf protokollierten Abstürze im maskierten Lauf (`final_tests_165_cli_masked.failures.log`, Runden `1–5`, `exit=3221225477 = 0xC0000005`; Runde `6` lief in das Zeitbudget `exit=None`) stehen exakt um `20:27:15`, `20:28:46`, `20:30:15`, `20:31:45` und `20:33:15` (jeweils `85,8–88,2 s` Laufzeit) mit identischer Signatur im Ereignisprotokoll: `python.exe`, Modul `nvdxgdmal64.dll_unloaded`, Ausnahmecode `0xc0000005`, Fehleroffset `0x0000000000008190`.
   - Ergänzender Blick auf die Mittags-Abstürze vom 30.12. (`11:57:28–12:21:13`, ebenfalls mit `CUDA_VISIBLE_DEVICES=-1`): Unter den `17` dort protokollierten `python.exe`-`0xc0000005`-Abstürzen taucht `nvdxgdmal64.dll_unloaded` (`0x8190`) bereits **achtmal** auf, daneben `5 × c10.dll` (`0x6ce14`) und `4 × python312.dll` (`0x2789e8`/`0x2789fb`). Das stützt die vorsichtige Formulierung im Bericht („Speichermangel … erklärt die Abstürze … nicht allein“).
4. **Automatisierte Prüfungen:**
   - [verify_final_tests_144_nonauthor.py](verify_final_tests_144_nonauthor.py): `6/6` Prüfungen unverändert bestanden.
   - [verify_final_tests_165_nonauthor.py](verify_final_tests_165_nonauthor.py): CSV-/Log-Vollständigkeit (`15/15`, `29/29`, `14/15 + 5 Abstürze + 1 Zeitlimit`), 1:1-Knotenabgleich mit `final_tests_retry.csv`, statische CPU-Prüfung und `4/4` Umgebungsfälle für `--visible_gpu` (mit und ohne geerbtem `CUDA_VISIBLE_DEVICES`) bestanden.
   - `reviews/check_144_report.py`: `0` defekte Links (`164`), `0` fehlende Ausgaben (`45`); die fünf gemeldeten „missing scripts“ liegen regulär in `reviews/` bzw. `research_2026_12/tests/`.

## 2. Kleinbefunde und direkt umgesetzte Präzisierungen

1. **`m1` (Minor — `--visible_gpu`-Hilfetext in `reviews/final_tests_retry.py`):** Der Hilfetext verengte die Absturzursache auf „CPU backward passes“ und warnte nicht davor, dass `--visible_gpu` nur für Tests verwendet werden darf, die explizit auf CPU laufen (sonst könnte ein Test mit Default `cuda` neben einer laufenden GPU-Kette VRAM belegen).
   - **Korrektur:** Hilfetext sachlich präzisiert (Hinweis auf `nvdxgdmal64.dll (0xC0000005)` bei `CUDA_VISIBLE_DEVICES=-1` sowie auf explizite CPU-Testdateien); Laufzeitverhalten unverändert.
2. **`m2` (Minor — direkter Beleglink für Runde 6 und Mittags-Abgleich in `99_abschlussbericht.md §9.1` und `§10`):** Die Aussage „ein sechster lief in die Zeitgrenze“ ist im CSV selbst nicht sichtbar, sondern in [final_tests_165_cli_masked.failures.log](final_tests_165_cli_masked.failures.log) (`round=6 exit=None`). Außerdem belegt der Mittags-Abgleich des Ereignisprotokolls die `8 × nvdxgdmal64.dll_unloaded` neben `5 × c10.dll` und `4 × python312.dll`.
   - **Korrektur:** Fehlerprotokoll in `§9.1` verlinkt, Mittags-Abgleich in einem kurzen Satz ergänzt und den Prüfstatus in `§10` auf geprüft aktualisiert.
