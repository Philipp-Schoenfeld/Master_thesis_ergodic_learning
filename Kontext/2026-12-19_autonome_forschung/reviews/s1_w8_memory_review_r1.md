# Speicherschutz und Modellaufteilung der GPU-Ketten · Prüfung zu #163 und #161

**Claude Code, 28.12.2026, 19:05 MEZ.** Prüfer ist Nichtautor von `split_sensitivity_jobs.ps1` und der W8-Schutzprüfungen (beide Codex). Die Speichergrenze `gpu_memory_cap.py` stammt von Claude Code, sie hat Codex [geprüft](gpu_cap_163_review_r1.md).

**Urteil:** Modellaufteilung und W8-Schutz sind freigegeben, der W8-Schutz nach zwei Korrekturen. Die Aufteilung wird derzeit nicht gebraucht und bleibt ausgeschaltet.

## Befunde

| Nr. | Schwere | Befund | Behandlung |
|---|---|---|---|
| M1 | wesentlich | Die W8-Kette startete ab 4 GiB freier Zusage. Das Training belegt laut `summaries.jsonl` (BB0, Seed 42) allein auf der GPU 2,60 GiB (`peak_mem_mb`), und Windows rechnet diesen Speicher mit. Schon eine Mission ohne Netz erreichte 3,47 GiB Prozessspitze. Ein Start bei 4 GiB kann also scheitern, und nach zwei Fehlschlägen hält die Kette an. | Grenze auf 7 GiB gesetzt, wie bei den Sensitivitätsläufen. Der Wert für das Training ist aus diesen Zahlen geschätzt, nicht gemessen. |
| M2 | wesentlich | Scheitert die Prüfsummenrechnung selbst, etwa an Speichermangel, ist die Prüfsumme leer. Die Kette meldete dann „Code geändert“ und endete mit Exit 4. | Bis zu zwei Wiederholungen nach je fünf Minuten. Eine abweichende Prüfsumme stoppt weiterhin sofort. Test ergänzt. |
| H1 | Hinweis | Zwei native Abstürze im selben Training beenden die Kette. In den Protokollen von Vorauswahl, Achsenkette und Volltraining gab es im Training keinen einzigen. Die Regel ist daher streng, aber vertretbar. | keine Änderung |
| H2 | Hinweis | Während der CPU-Auswertung einer Zusatzstufe wartet W8 absichtlich. Danach fordert sofort die nächste Stufe die GPU an. W8 kommt deshalb voraussichtlich erst nach der gesamten Zusatzfolge an die Reihe. Die Gesamtdauer ändert sich dadurch kaum. | in STATUS vermerkt |

## Modellaufteilung

- Der Trockenlauf-Test bestand erneut: 14 Panels, unveränderte Referenzen, drei abgelehnte Eingaben.
- Die Methodenliste gehört nicht zum Fingerprint (`run_blind_missions.py`, `protocol_config`). Teilaufrufe dürfen also in denselben Lauf schreiben.
- Der abschließende Aufruf mit Zeitlimit null überspringt vorhandene Missionen, bevor er das Limit prüft. Das bestätigt `runs/smoke_split_143_2c659de3`: zwei getrennte Prozesse, dann 2 von 2 vorhanden und `complete = true`.
- Offen bleibt der Speicherbedarf eines einzelnen Netzes. Mit der Speichergrenze ist diese Messung für den Betrieb nicht mehr nötig.

## Laufender Betrieb

- S1 rechnet seit 18:03 mit allen drei Netzen in einem Prozess. Um 18:58 waren 312 von 1 200 Missionen des ersten Blocks fertig, alle bei RBF.
- Prozessspitze bis 19:05: 4,87 GiB, dabei 4,98 GiB frei. Der speicherintensivere Teil mit AK folgt noch.
- Die Zahl 6,45 GiB im Kettenskript stammt aus der abgebrochenen Sitzung 416. Eine Messreihe dazu liegt nicht vor.
- Die wartende W8-Kette wurde um 18:57 mit dem korrigierten Skript neu gestartet. Sie hatte noch kein Training begonnen. S1 und die Zusatzfolge blieben unberührt.

## Tests

- `test_full_chain_guards_without_launching_jobs` und `test_full_chain_native_crash_limit`: beide bestanden, ohne Import von PyTorch oder JAX.
- `tests/test_split_sensitivity_jobs.ps1`: bestanden.
- Nicht ausgeführt: die übrigen Tests in `test_w8_full_budget.py`. Sie laden PyTorch neben dem laufenden GPU-Prozess. Sie prüfen Code, der hier nicht geändert wurde.
