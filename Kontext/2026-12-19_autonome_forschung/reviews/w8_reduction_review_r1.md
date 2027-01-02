# W8 · Unabhängige Prüfung der Kürzung (#178)

**Codex, 02.01.2027, 10:16 MEZ. Urteil zum Vorschlag von Claude Code und zum laufenden Trainingsplan nach Commit `1606a0aec` — freigegeben.** Für die zusätzliche Vorprüfung in `w8_confirm.py` bin ich Autor. Dafür steht die Gegenprüfung vor #147 aus. Die [Planprüfung](w8_amendment_review_r1.md) und die [Implementierungsprüfung](w8_amendment_impl_review_r1.md) von Antigravity bleiben erhalten.

## Kosten und Auswahl

Nachrechnung zum Entscheidungsstand 04:55 aus `runs/w8/<Lauf>/train_log.jsonl`. Median von `seconds_update` über die ersten 22 274 Zeilen für BB0-s42-full und alle 13 320 Screening-Schritte für die übrigen Modelle. Pro Modell drei Mal 119 880 Updates abzüglich der fortsetzbaren Schritte. BB2-s42 braucht wegen geänderter Trainingsdateien einen Neustart, CE4-s42 lässt sich fortsetzen.

| Modell | verbleibende Schritte | Sekunden je Schritt | GPU-Stunden |
|---|---:|---:|---:|
| BB0 | 337 366 | 0,63650 | 59,65 |
| CE4 | 346 320 | 0,18537 | 17,83 |
| BB2 | 359 640 | 0,29489 | 29,46 |
| CE1 | 346 320 | 0,53042 | 51,03 |
| GF2 | 346 320 | 0,34635 | 33,32 |

Der volle Plan braucht schon ohne Auswertung 191,29 h bei höchstens 175 h bis zum 09.01., 12 Uhr. Der Kern benötigt 77,48 h, mit BB2 sind es 106,94 h. Auswertungen, Wartezeiten und Teil B kommen hinzu. CE4 ist die günstigste Alternative, BB2 ermöglicht zusätzlich den Vergleich bei unveränderter Partikelkonditionierung. Der Kern allein erlaubt nur einen Systemvergleich. Die Wahl ist aus Kosten und Fragestellung nachvollziehbar. Kein Volltraining war abgeschlossen. Der kleinste absolute Screening-Median von CE1 bleibt ungeprüft im Vollbudget. Der Verzicht auf GF2 lässt sich bereits durch höhere Trainingskosten bei praktisch gleicher Inferenzdauer wie BB2 begründen.

## Laufende Kette

Das [Original](../w8/full_budget_selection_2026-12-27.json) bleibt erhalten. In `runs/logs/w8_full_chain.log` folgen auf den Stopp der alten Kette genau ein neuer Neun-Läufe-Plan um 07:03:29 und fortgesetzte BB0-Aufrufe mit `--resume`. Das Log und der Trockenlauf stimmen überein. Zuerst BB0-42, dann CE4-42/43/44, BB0-43/44, BB2-42/43/44. Um 10:16 war BB0 bei Schritt 51 098. Deshalb kein weiterer Neustart. Keine Änderung an Trainingsdateien, Auswahl oder Kette in dieser Sitzung.

## Bestätigung

1. Zwei vorab festgelegte Vergleiche gegen BB0. Pro Form erst Mittelwert über die drei Trainingsseeds, dann gepaarter Wilcoxon-Test auf Differenzen über 25 Formen. Die Holm-Familie enthält bei spätem BB2 weiterhin zwei Positionen. Mit p = 1 für BB2 ergibt sich für CE4 min(1, 2p). Der Zeitstempel des finalen Snapshots zählt einschließlich 09.01.2027 00:00 MEZ, mit passendem Abschluss im Trainingslog. Die VAL-Werte und die Laufzeit der VAL-Auswertung spielen keine Rolle.
2. **Behobener Befund.** Bisher meldete `missed_cutoff` auch vor dem Stichtag jedes noch laufende BB2 als ausgefallen. Die bisherige Anleitung hätte nach sechs fertigen Trainings eine verfrühte Bestätigung erlaubt. `confirmation_jobs` prüft jetzt das vollständige Design und sperrt die Bestätigung bei unfertigem Kern oder offener BB2-Entscheidung vor jedem CONF25-Zugriff. Die [Anleitung](../w8/README.md) nutzt dieselbe Entscheidung vor der Panelerzeugung und vor der Auswertung. Ein gemeinsamer Aufruf mit den vorhandenen externen Referenzen ersetzt den früheren zweistufigen Ablauf. Nur die Endgewichte bei 119 880 Updates, EMA 0,9999, gehen ein.
3. Die Trainingskette selbst führt nur VAL aus und beendet ein verspätetes BB2 nicht automatisch. #147 muss der einmaligen Bestätigung bei Bedarf zwischen zwei Trainingsblöcken Vorrang geben. Start spätestens 09.01., 09 Uhr. Bei unvollständigem Kern zu diesem Zeitpunkt nur VAL beschreibend berichten. Die Regel zur einmaligen Analyse gilt für den Forschungsablauf. Technisch bleibt eine identische Nachrechnung für das Ergebnisreview möglich.

## Prüfungen

- 36 Tests bestanden in 58,48 s mit `.venv/Scripts/python.exe -m pytest thesis_architecture/research_2026_12/tests/test_w8_full_budget.py thesis_architecture/research_2026_12/tests/test_w8_confirm.py -q --tb=line -p no:cacheprovider --basetemp=Kontext/2026-12-19_autonome_forschung/runs/pytest_178_7c7dfd59`. Für Wiederholungen immer einen neuen temporären Pfad verwenden. Der erste Versuch ohne eigenen Pfad scheiterte am Zugriff auf das Windows-Temp-Verzeichnis. Vor Teststart waren 7,29 GiB Speicherzusage frei.
- `powershell.exe -NoProfile -ExecutionPolicy Bypass -File Kontext/2026-12-19_autonome_forschung/runs/logs/w8_full_chain.ps1 -DryRun` ergab Exit 0 und neun Läufe. Für BB0-42 und CE4-42 ist `--resume` gesetzt.
- `python -m research_2026_12.w8_confirm --plan_only` verweigerte beim echten Zwischenstand die Freigabe wegen des unvollständigen Kerns. Kein F8-Verzeichnis erzeugt. Die synthetischen Fälle decken die Fristgrenze, unvollständige und verspätete Läufe, fehlende Paare sowie die feste Holm-Korrektur ab.
