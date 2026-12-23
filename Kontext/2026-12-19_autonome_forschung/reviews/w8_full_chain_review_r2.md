# W8.3b · Zweite Prüfung der Volltrainingskette (#114)

**Codex, 23.12.2026 · Nach Korrekturen freigegeben.** Ich habe die Änderungen von Claude Code
in `a8dbe38ab` als Nichtautor geprüft. Die ursprüngliche Fassung des Planers und der Kette
stammt von Codex und wurde in [Runde 1](w8_full_budget_review_r1.md) von Claude Code
geprüft. Die nachfolgenden Korrekturen sind von mir selbst getestet. Die Freigabe betrifft
die Ausführungslogik. #33 muss die Auswahl noch einfrieren. Für die Volltrainings fehlen
derzeit außerdem voraussichtlich Speicherkapazitäten. Kein GPU-Start, keine Änderung an
`research_2026_12/w8/*.py`, keine Löschung von Laufdaten.

## Befunde und Entscheidungen

| Schwere | Prüfung und Ergebnis |
|---|---|
| Blockierend, behoben | Ein bloßer Prozesscheck kann zwei gleichzeitig wartende W8-Ketten zwischen Aufrufen übersehen. Vor dem Volltraining ist jetzt `runs/logs/w8_axis_chain.log.exitcode` mit Wert 0 erforderlich. Beide Ketten öffnen dieselbe Datei `gpu_queue/w8.lock` exklusiv über die Lebensdauer des PowerShell-Prozesses. Auch ein zweiter Vollstart bekommt keinen Zugriff. Nach Prozessende ist die Datei wieder benutzbar. Entscheidend ist das offene Handle. |
| Wesentlich, behoben | Das Muster aus a8dbe38ab deckt die bekannten Python-Programme einschließlich `run_blind_extensions`, `run_blind_gpmi`, `run_w6`, `w8_rescue`, `w8_confirm` und `eval_w8_reference` ab. `relay_detach` wird korrekt ausgeschlossen. Abfragefehler gelten als belegt. Zuvor lagen mehrere Sekunden für die Hashberechnung **nach** dem zweiten Test. Jetzt erfolgen der zweite Prozess- und Warteschlangentest nach 45 Sekunden, Hashberechnung und Speicherabfrage. Das gilt auch vor jeder Auswertung. Für sonstige GPU-Nutzer bleibt das vereinbarte Anforderungsprotokoll erforderlich. |
| Wesentlich, behoben | Der Trainer schreibt den Snapshot **vor** der abschließenden Inferenzmessung und der letzten Zeile in `summaries.jsonl`. Ein Absturz dazwischen konnte als Erfolg zählen. Vor dem Überspringen und nach Exit 0 sind nun u119880, identischer Kandidat und Seed, step = stop_at = 119880 und reason = done erforderlich. Bei einem Signal oder Zeitlimit direkt am Endschritt kann ein erneuter Aufruf mit identischem Checkpoint den Abschluss ohne weitere Updates nachholen. |
| Wesentlich, behoben | Exit 1 oder ein Argumentfehler beendet den betroffenen Auftrag. Die übrigen Aufträge können weiterlaufen, am Ende bleibt Exit 1. Bei Zeitlimit (75), Signal (130) oder negativem nativem Exit-Code geht es nur mit Checkpoint weiter. Der Schutz gegen geänderte Quellen beginnt vor der Planung und erfasst auch Planer, Rettungswrapper und Auswahl. Ein unpassendes vorhandenes Trainingsmanifest sperrt den Echtstart, auch bei fertigem Snapshot. |
| Wesentlich, behoben | `eval_w8 --snapshots all` verarbeitet vorhandene Dateien. Ein fehlender Zwischenstand konnte so unbemerkt bleiben. `w8_full_budget check` verlangt am Ende je Lauf 14 Snapshots und 14 reduzierte Panels mit je 25 VAL-Formen sowie je ein vollständiges Panel für EMA 0,9999, Rohgewichte und EMA 0,999. Die Prüfung umfasst Namen, Referenz, Budgets und positive endliche Q-Werte. |
| Wesentlich, behoben | Nach einer erfolgreichen Rettung hätte der Planer still mit 1e-4 weitergearbeitet. Jetzt sind pro Kandidat 1e-4 (Standard) oder 3e-5 zulässig. Die Kette gleicht das Feld `lr` mit `rescue_replaced` in beiden Screening-Dateien ab. Der vorhandene Wrapper `w8_rescue` liefert die kleinere Lernrate für alle drei Seeds. Sein getrennter Pfad und sein Fingerprint bleiben erhalten. Die lokale Tabellenprobe prüft auch den entsprechenden optionalen Bash-Aufruf. |
| Wesentlich, korrigiert | DriveInfo liefert auf diesem Rechner einen Wert. Die Schranke von 20 GiB gilt vor jedem Aufruf. Sie garantiert keinen Mindestbestand während des Aufrufs. Die Prognose vom 23.12. 05:30 unterschätzte insbesondere die zusätzlichen GPU-Kurztests. |

Die Kette verlangt `w8/axis_reference.json`, `w8/axis_summary.json` mit vollständigem Vergleich
sowie die eingefrorene `w8/full_budget_selection.json`. Alternative Auswahlpfade gelten nur
für Trockenläufe. TR3a ist eine Seed-Wiederholung und bleibt ausgeschlossen. TR1 bleibt
bei `locked_missing` gesperrt. Die Kette prüft weder die Rangregel selbst noch die
wissenschaftliche Freigabe möglicher neuer Kandidaten. Ein siegreicher Rettungslauf als
Referenz R und eine Auswahl von SYS1 benötigen weiterhin eine gesonderte Umsetzung vor
der jeweiligen Entscheidung in #33. [Aufruf und Pfade](../w8/README.md).

## Speicherrechnung

Grundlage sind `w8/trainer.py` (Recipe, state, train_loop), die Parameterzahlen in
[smoke100_final/timings.csv](../w8/smoke100_final/timings.csv) sowie die Dateigrößen unter
`runs/w8` und `runs/w8_gpusmoke`. Ein Rohgewichtssatz entspricht näherungsweise
4 × Parameterzahl Bytes. Der Checkpoint enthält etwa fünf Sätze (Modell, zwei EMAs,
zwei Adam-Momente). Ein Volltraining speichert 14 Snapshots und bei zwei davon zusätzlich
beide EMAs. Der Faktor 14 + 4 + 5 = 23 stimmt. Bei Fortsetzung von Seed 42 entfallen
die bereits vorhandenen 6 + 2 + 5 = 13 Sätze. Ein separater Kurztest benötigt 1 + 5 = 6.
Bei BB2 belegen Screening und Kurztest tatsächlich 0,959 und 0,444 GiB.

| Rechenbeispiel ab 23.12. 05:30 | GiB |
|---|---:|
| Frei auf C, gerundet | 58,2 |
| BB5 noch acht Sätze, BB1 mit Kurztest 19 Sätze | −6,8 |
| 13 Achsenläufe mit je 20 Mio. Parametern, Screening | −12,6 |
| 13 zugehörige Kurztests | −5,8 |
| BB0 und drei 20-Mio.-Netze mit je drei frischen Seeds | −25,7 |
| Rechnerischer Rest ohne Stopp | 7,3 |

Das Beispiel braucht rund **13 GiB zusätzlich** für die Reserve. Ersetzt BB1 eines
der drei kleineren Netze, steigt der Bedarf um weitere 17,3 GiB. Zwischenzeitlich
benötigt ein atomarer Checkpointwechsel Platz für zwei Dateien (bei BB1 zusätzlich
rund 1,63 GiB). Dateiheader, Protokolle, weitere Experimente, zusätzliche Rettungen
und mögliche Fortsetzungen sind in der Beispielrechnung nicht enthalten.
BB0, BB2 und BB3 benötigen wegen veränderter Quellen einen Neustart bei Seed 42.
Vor dem Start nach #33 mit tatsächlichen Größen neu rechnen. Die 30 Testdateien unter
`runs/w8_smoke` umfassen 14,77 GiB. Sie bleiben erhalten. Selbst diese Menge würde
im BB1-Szenario allein nicht ausreichen.

## Nachweise

Aus dem Projektstamm, jede Testsuite in einem eigenen Prozess. Die temporären
Verzeichnisse wurden für jeden Aufruf neu gewählt.

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($suite in 'full_budget','axis','confirm') {
  $base=Join-Path $env:TEMP ('w814_'+[guid]::NewGuid().ToString('N').Substring(0,12))
  .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=$base --tb=short "thesis_architecture/research_2026_12/tests/test_w8_$suite.py"
  if ($LASTEXITCODE -ne 0) { throw $suite }
}
```

- **30 + 14 + 2 Tests bestanden**. Der CPU-Test mit echten DiT-Gewichten erzeugte erneut
  die native Windows-Meldung „access violation“ in Torch (linear.py:125). Der Prozess
  lief weiter, pytest meldete 30 bestandene Tests und Exit 0. Die Ursache ist ungeklärt.
  Ein Fehler im neuen Test der Speichergrenze (doppelt angelegter Testordner) wurde vor
  dem abschließenden Lauf korrigiert.
- Der PowerShell-Test lädt ausschließlich die Funktionsdefinitionen der Kette.
  Die Simulation einer während der Hashprüfung eintreffenden Anforderung ergab
  die erwartete Folge 45, 300, 45 Sekunden ohne echte Wartezeit. 19,99 GiB führten
  zu Exit 5. Ein separater Versuch mit einer temporären Sperrdatei blockierte das
  zweite Handle und erlaubte das erneute Öffnen nach Freigabe.
- Trockenlauf mit einer temporären UTF-8-Datei gemäß Modulkopf, BB0, BB2, BB3 und CE1
  auf BB2. Exit 0, zwölf Trainings, 48 Auswertungen und der Prüfaufruf. Bei
  `frozen=false` Exit 3. Die Achsenkette meldete mit einer temporären BB2-Referenz
  13 Aufträge und Exit 0. Auf diesem Rechner war für die lokalen Skripte
  `-ExecutionPolicy RemoteSigned` für den jeweiligen PowerShell-Prozess nötig.

```powershell
$logs='Kontext/2026-12-19_autonome_forschung/runs/logs'
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "$logs/w8_full_chain.ps1" -DryRun -Selection "$tmp/sel.json"
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "$logs/w8_axis_chain.ps1" -DryRun -ReferenceFile "$tmp/ref.json"
```

- Eine zweite synthetische Auswahl enthielt BB7 und CE1 als Rettungsgewinner.
  Der Planer erkannte das echte BB7-Rettungsmanifest als kompatibel und erzeugte
  sechs Standard- und sechs Rettungsaufrufe. Der Abgleich mit synthetischen
  Screening-Dateien lehnte eine fehlende Lernratenangabe für CE1 ab (Exit 3).
  Das war ein Test der Zuordnung. Tatsächlich hat BB7 sein Q im zweiten Versuch
  nicht verbessert. Keine Entscheidung über Kandidaten aus diesen Beispielen ableiten.
- Konkurrenz zwischen realen GPU-Läufen, ein vollständiger Lauf mit 119 880 Updates
  und die Speichergrenze auf einem tatsächlich vollen Datenträger wurden nicht erprobt.
