# W8.2 – Funktionsprüfung der Architekturvarianten

**Historischer CPU-Test.** Die Beschreibungen zu GF4 und TR1 in diesem Abschnitt gelten für die damaligen Gewichte und Messungen. Für das GPU-Screening gelten die [neuen GF4-Köpfe](../reviews/w8_wta_heads_review_r2.md) und die [überarbeitete TR1-Regel](../reviews/w8_tr1_precheck_55.md); BB4–BB8, TR1 und TR3b sind [unabhängig durch Antigravity freigegeben](../reviews/w8_backbones_review_antigravity_r1.md) (TR1 mit Deutungsauflagen `AG-M3`/`AG-m4`). Die [Auswertung der GPU-Läufe](../07_architecture_study.md) steht separat.

[Parametertabelle und CPU-Zeiten](smoke100_final/timings.csv) – [Prüfsummen und Rezept](smoke100_final/manifest.json)

23 von 23 Kandidaten haben 100 Updates und einen endlichen Pool mit eingehaltenem Start geliefert. BB7 und TR3a ergeben in dieser Kontrolle denselben letzten Verlust (7,38555145). Für die Interpretation der Zeilen ist wichtig, dass die Varianten mit BB7 nur die technische Funktion prüfen. Die wissenschaftlichen Vergleiche folgen nach Auswahl von R.

## Was die Messungen zeigen

Jeder CPU-Smoke trainiert ein frisch initialisiertes Modell mit Seed 42 auf den ersten 32 Trainingszeilen der LM-Datenbank. Er benutzt den gemeinsamen W8Trainer, AdamW, beide EMAs, Sinkhorn mit Gewicht 630, 32 Kurvenpunkte, 32 Partikel, Batch und Mikrobatch 4, eine Kopie. Ein Durchlauf umfasst 100 Updates. Der kurze Epochenplan dient nur dem Test. Die CSV gibt die Zahl trainierbarer Parameter, die Dauer der Updates und den letzten Verlust an. Die Verluste verschiedener Formulierungen sind nicht direkt vergleichbar.

Die Inferenzprüfung verlangt einen endlichen Pool von 16 Bahnen mit exakt eingehaltenem Start. Die separate Zeitmessung gilt für **eine** Bahn, Median aus drei warmen Aufrufen mit einem CPU-Thread, ohne Datenaufbereitung und Solver. GF4 berechnet dabei alle Köpfe und liefert den ersten. Mehrere CPU-Prozesse liefen parallel zur CONF25-Kette. Die absoluten Zeiten sind lastabhängig. Weder diese Messungen noch die Verluste dienen der Backbone-Auswahl.

BB7 dient als kompakter Testträger für CE, GF und TR. Die Auswahl von R gemäß Plan §4 bleibt offen. CE0 und GF0 sind identisch mit R. Vor dem Screening muss #32 unabhängig prüfen. Danach sind die GPU-Tests mit vollständigem Rezept und der tatsächlich ausgewählten Referenz erforderlich.

## Reproduktion

Aus dem Verzeichnis `thesis_architecture` in PowerShell mit einem neuen Ausgabeordner. Bereits vorhandene CSV-Dateien werden abgewiesen. Die Tests schreiben keine Gewichte und unterstützen kein Resume.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$out = '../Kontext/2026-12-19_autonome_forschung/w8/smoke100_reproduction'
New-Item -ItemType Directory -Path $out
$names = 'BB0 BB1 BB2 BB3 BB4 BB5 BB6 BB7 BB8 CE1 CE2 CE3 CE4 CE5 GF1 GF2 GF3 GF4 GF5 TR1 TR2 TR3a TR3b'
foreach ($name in $names.Split(' ')) {
    ../.venv/Scripts/python.exe -m research_2026_12.w8.smoke_candidates $name --out "$out/$name.csv"
    if ($LASTEXITCODE -ne 0) { throw $name }
}
../.venv/Scripts/python.exe -m research_2026_12.w8.smoke_candidates collect --out $out
```

Der Sammelschritt prüft die Vollständigkeit und speichert Prüfsummen für Tabelle, DB und den abschließenden Reproduktionscode. Der Fingerprint wird bei diesen kurzlebigen Funktionstests erst beim Einsammeln gebildet. Während der Tests wurden unter anderem die Protokollierung von TR1 und die Auswertung ergänzt. Für GF3 wurde die Berechnung identischer Bahnen im Pool zusammengefasst. Das Training sowie die gemessene Einzelinferenz benätigen jeweils dieselben Eingaben. Die regulären Trainings- und Auswertungsbefehle prüfen das Manifest vor dem Schreiben.

## Implementierungsentscheidungen für das Review

- **Backbones.** BB4 nutzt drei lange Verbindungen zwischen sechs DiT-Blöcken. BB5 koppelt beide Modalitäten in vier gemeinsamen Attention-Schichten. BB6 liest Partikel in 32 Latents und aktualisiert sie zweimal. Der Encoder wird je Schritt neu berechnet. BB7 kombiniert vier gelernte Attention-Abfragen mit einem MLP. BB8 führt zwei selektive Scans über 25 Positionen aus. Keine zusätzlichen CUDA-Erweiterungen. BB5 ist als einziger Backbone nicht invariant gegenüber der Partikelzahl, weil alle Tokens eine gemeinsame Softmax teilen. Er ist deshalb nur mit 256 Partikeln gültig, siehe [Review #47](../reviews/w8_backbones_review_r1.md).
- **Encoder.** CE1 kombiniert zwei ISAB mit je 16 Induktionspunkten und einer Attention-Abfrage. CE2 bildet auf 64 – 64 Pixeln 16 – 16 Kosinusmomente. Die alte Frequenzkodierung addiert beide Achsen symmetrisch. Eine zusätzliche gerichtete Projektion unterscheidet vertauschte Frequenzen. CE3 addiert 4 – 4 Momente zur globalen Konditionierung und maskiert bei CFG auch diesen Anteil. CE4 nutzt 64 Patches mit gelernter Position. CE5 teilt die vorhandenen Fourier-Frequenzen gleichmäßig auf σ = 1, 4 und 16 auf.
- **Geometrie.** Das dichte Bild wird durch inverse affine Abbildung bilinear abgetastet. Außerhalb des Quadrats ist es null. Der unabhängige Punkt-Jitter und das Clamping am Rand betreffen weiterhin die Partikel des Hilfsverlustes. Daher sind Bild und Partikel bei Randübertritt unterschiedliche Näherungen. Alle drei dichten Varianten behalten die Partikel für den identischen Hilfsverlust.
- **Formulierungen.** GF1 verwendet die Zeitrichtung Rauschen – Daten und die zugehörige v-Rotation. GF2 lernt mit Schritt 1/16 auf drei von vier Zeilen. Die vierte verwendet zwei gradientenfreie halbe Schritte für die Ziele bei 1/8, 1/4, 1/2 oder 1. Für die Sensitivität `eval_w8 --steps 1`, `2`, `4` oder `16` getrennt ausführen. Nur 16 geht ins Screening ein.
- **Direkte Modelle.** GF3, GF4 und GF5 benätigen kein CFG und verwenden den Hilfsverlust ohne Zeitrampe. GF3 wiederholt die deterministische Lösung. GF4 lernt 16 lineare Köpfe auf der gemeinsamen Bahnausgabe mit 95 % Gewinner-MSE und 5 % mittlerer MSE. Nur der Gewinner trägt den Hilfsverlust. Inferenz und Auswahl sehen keinen Lehrer. GF5 nutzt Rauschen und den Start, ohne Regressionsziel. Die gemeinsame Datenaugmentierung benutzt weiterhin den Schwerpunkt der Lehrerbahn. Selbstüberwachung bezieht sich hier auf die Verlustfunktion.
- **Training.** TR1 verwirft nach dem Jitter unzulässige Vorschläge für die gesamte Bahn und Partikelwolke. Nach acht Fehlversuchen skaliert ein gemeinsamer Faktor alle Verschiebungen zur Identität ab. Das Log enthält Dichte-ID, Versuche und Rückfall. Die Zusammenfassung zählt akzeptierte Vorschläge je Versuch und erfolgreiche Beispiele innerhalb von acht Versuchen pro Familie. TR2 normiert über alle behaltenen Zeilen des logischen Batches. TR3a ist bei durchgehendem FP32 eine Negativkontrolle. TR3b gewichtet die gerenderte Bahn im Sinkhorn-Term nach halben angrenzenden Segmentlängen.

## Prüfprotokoll vom 21.12.2026

Mit denselben CPU-Umgebungsvariablen wie oben, ab `thesis_architecture`, jeweils ein frisches pytest-Verzeichnis verwenden.

```powershell
../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --tb=short research_2026_12/tests/test_w8_variants.py research_2026_12/tests/test_w8_backbones.py research_2026_12/tests/test_w8_cli.py research_2026_12/tests/test_w8_eval.py research_2026_12/tests/test_w8_harness.py --basetemp=../Kontext/2026-12-19_autonome_forschung/runs/pytest_tmp_w831b
```

89 Tests in 398,36 s bestanden, Exit 0. Nach zehn Tests meldete Windows eine Speicherzugriffsverletzung in Torch AdamW (adamw.py, Zeile 429). Der Prozess setzte den Lauf fort. Der zu dieser Stelle passende Einzeltest `test_w8_variants.py::test_one_update_and_sample[TR1]` bestand isoliert in 6,26 s ohne Meldung. Die Zuordnung anhand der Reihenfolge ist kein Nachweis einer Ursache. Keine Freigabe für lange GPU-Läufe aus diesem Befund ableiten.

Zusätzliche Integrationskontrolle mit frisch initialisierten BB7-Testgewichten, einem VAL-Ziel und zehn Verfeinerungsschritten. CE2 (16 Schritte), GF2 (2 Schritte) und GF4 (1 Aufruf) wurden aus einem Test-Snapshot geladen und mit dem richtigen Backbone, korrekter Schrittzahl und Startfehler unter 0,0001 in die CSV geschrieben. Die Testgewichte sind kein trainiertes Ergebnis.

## Vollbudget #34

Seit 02.01. gilt die [Auswahl mit neun Läufen](full_budget_selection.json). Der
[ursprüngliche Plan](full_budget_selection_2026-12-27.json) ist archiviert. Die
Trainingskette führt nur VAL aus. Für CONF25 gilt die gesonderte Prüfung unten.

Ab thesis_architecture. Erst nach #33 und den Reviews die Auswahl aus decisions.md in
`../Kontext/2026-12-19_autonome_forschung/w8/full_budget_selection.json` eintragen
(Schema im Modulkopf von w8_full_budget.py). Die Beispieldaten sind keine Auswahl.
Die Achsenkette mit dem Lognamen `runs/logs/w8_axis_chain.log` ausführen. Für den
Echtlauf werden Exit 0, `w8/axis_reference.json` und `w8/axis_summary.json` mit
`status=complete` vorausgesetzt. Den Vergleich nach allen ausgelösten Rettungen mit
`../.venv/Scripts/python.exe -m research_2026_12.w8_axis compare --out_dir ../Kontext/2026-12-19_autonome_forschung/w8`
erstellen. Nur falls TR1 freigegeben und vollständig gemessen ist, zusätzlich `--include_tr1` verwenden.
Steht ein ausgewählter Kandidat in einer der beiden Listen `rescue_replaced`, muss sein
Eintrag `"lr": 3e-5` enthalten. Dann trainieren alle drei Seeds über `w8_rescue` unter
`runs/w8_rescue` mit dem Zusatz `-lr3e-5`. Für alle anderen gilt 1e-4. TR3a ist ausgeschlossen.
Die Auswahl nach Q und die Prüfung eines möglichen SYS1 bleiben Aufgaben von #33. Steht in
`axis_summary.json` `sys1_needed: true`, verlangt der Planer in der Auswahl den Eintrag
`"sys1_decision"` mit dem Verweis auf das protokollierte SYS1-Ergebnis.

```powershell
../.venv/Scripts/python.exe -m research_2026_12.w8_full_budget plan --resolve --verify_screen
../Kontext/2026-12-19_autonome_forschung/runs/logs/w8_full_chain.ps1 -DryRun
../.venv/Scripts/python.exe -m research_2026_12.w8_full_budget status
../.venv/Scripts/python.exe -m research_2026_12.w8_full_budget aggregate --out ../Kontext/2026-12-19_autonome_forschung/w8/val_final_units.csv
```

Echtlauf ausschließlich lokal über relay_detach.py mit der PowerShell-Kette ohne -DryRun, nach Prüfung
der GPU, Prozesse, Speicher und Screening-Abschlussdateien. Pro Trainingsaufruf 120 Minuten.
Die Kette schreibt w8/full_status.jsonl. Der Status listet vorhandene CSVs. Am Kettenende prüft
`w8_full_budget check` alle 14 Lernkurvenpunkte und die drei Endauswertungen je Lauf.
Den Aufruf von `aggregate` zusätzlich mit --weights raw und --weights ema0.999 und eigenen
CSV-Namen auswerten.

### Option für den Nutzer, nur lokal geprüft

Für eine spätere separate Clusterkopie werden der Code, die Auswahl einschließlich
`axis_reference.json` und `axis_summary.json` im selben Ordner, die Trainings-DB
transfer/ergodic_dataset_lm_nxi25.db und thesis_architecture/ergodic_dataset_generator/ergodic_dataset_775.db
benötigt. Trainierte lokale Läufe nicht doppelt starten. Bei Unterbrechung nur den betroffenen Index
erneut einreichen. Aus dem Projektverzeichnis auf dem Cluster wären die Befehle

```bash
cd ~/Master_thesis/thesis_architecture
source ~/miniconda3/etc/profile.d/conda.sh && conda activate thesis
table=research_2026_12/w8_full_table.tsv
python -m research_2026_12.w8_full_budget table --selection ../Kontext/2026-12-19_autonome_forschung/w8/full_budget_selection_2026-12-27.json --verify_screen --out "$table" &&
DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 bash research_2026_12/sbatch_w8_full.bash "$table" &&
sbatch --array="0-$(($(wc -l < "$table")-2))%3" research_2026_12/sbatch_w8_full.bash "$table"
```

Der letzte Befehl würde Jobs einreichen. Kein Clusterzugriff durch die Agenten.

## Bestätigung #35

Nach Review ab `thesis_architecture` zuerst die Teilnahme prüfen. Vor Abschluss
von BB0 und CE4 oder bei noch offener BB2-Entscheidung bricht die Prüfung ab.
BB2 muss alle drei Seeds bis einschließlich 09.01.2027, 00:00 MEZ abgeschlossen
haben. Fehlt BB2 nach Fristablauf, bleiben sechs Läufe und BB2 zählt mit p = 1.
Bei unvollständigem Kern zum Bestätigungszeitpunkt bleibt es bei VAL.

Die folgenden Befehle gehören in ein freies lokales GPU-Zeitfenster von #147.
Die einmalige Bestätigung startet spätestens am 09.01. um 09:00 MEZ. Bei Abbruch
dieselben Ausgabepfade zum Fortsetzen der Panels verwenden. Keine Zwischenanalyse.

```powershell
$py = '../.venv/Scripts/python.exe'
$root = '../Kontext/2026-12-19_autonome_forschung/w8'
if (Test-Path "$root/f8") { throw 'F8 output already exists' }
$plan = & $py -m research_2026_12.w8_confirm --plan_only
if ($LASTEXITCODE -ne 0) { throw 'Confirmation not ready' }
foreach ($run in ($plan | ConvertFrom-Json)) {
    & $py -m research_2026_12.w8.eval_w8 --run_dir $run --shape_set CONF25 --snapshots 119880 --weights ema0.9999 --protocol full
    if ($LASTEXITCODE -ne 0) { throw "Incomplete panel for $run" }
}
& $py -m research_2026_12.w8_confirm --out "$root/f8" --frozen "$root/frozen_conf25/rows.csv"
if ($LASTEXITCODE -ne 0) { throw 'F8 analysis failed' }
```

Die Tabellen units.csv und contrasts.csv enthalten Seedmittel und gepaarte Vergleiche.
Die Vergleichsdatei für dit630, old500 und selfsup liegt bereits vor. Sie stammt aus
`../.venv/Scripts/python.exe -m research_2026_12.w8_frozen_panel --out ../Kontext/2026-12-19_autonome_forschung/w8/frozen_conf25`. `load_frozen`
prüft das Manifest (kein Smoke, Paarung, Gitter, 16 Kandidaten, 16 Schritte, CFG 2,0) und die 75 Zeilen. Der Lauf nutzt
dieselben Stage-A-Starts, Teilchen, Rauschwerte, Auswahlregeln und `eval_w8.evaluate_shape`. selfsup ignoriert den
Start. Deshalb wird Kontrollpunkt 0 projiziert, und der Startfehler davor steht in `start_err_untouched`. Details stehen
in reviews/w8_confirm_review_r1.md. E2.5 hat andere Starts.
