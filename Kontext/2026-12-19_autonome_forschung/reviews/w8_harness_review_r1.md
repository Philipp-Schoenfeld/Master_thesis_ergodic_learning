# W8.1 · Unabhängiges Review #30

Codex, 21.12.2026 · Autor des Harness Claude Code · Basis 219c38dd8

## Urteil

**Freigabe nach Korrekturen** für BB0–BB3 im gemeinsamen CFM-Pfad. Neue Formulierungen brauchen in #31 auch die Anbindung an Training, Inferenzmessung und Auswertung. Dort ist CFM bisher explizit gewählt. #32 prüft die Erweiterungen vor dem Screening. GPU-Speicher und CUDA-Reproduzierbarkeit sind offen.

## Befunde und Korrekturen

1. **Blockierend, behoben.** Der alte Akkumulationstest prüfte nur CFM ohne Hilfsverlust bei Batch 8. GeomLoss bestimmt standardmäßig den Start seiner Regularisierungsfolge aus den Ausdehnungen des aktuellen Batches. Mit identischen Beispielen und Zufallszahlen unterscheiden sich dadurch die Gradienten. CPU-Gegenprobe mit TinyModel, λ = 630, 32 Kurvenpunkten, 16 Partikeln, ohne Dropout und 256 Beispielen ergab für 1 × 256 gegenüber 4 × 64 Verluste von 15,963916 und 15,960151 sowie eine maximale absolute Gradientenabweichung um 0,001. Bei festem Durchmesser 2,0 sank die Abweichung auf 1,19 × 10⁻⁷. Der neue Test prüft die Gradienten mit atol 10⁻⁶ und rtol 10⁻⁵. Der Wert 2 liegt über der Diagonalen des Einheitsquadrats. Er legt den Start der Folge fest und begrenzt keine Vorhersagen. Das ändert die numerische Näherung gegenüber P1/P2. Alle W8-Modelle einschließlich Baseline neu trainieren.
2. **Wesentlich, behoben.** Smoke-Ergebnisse standen unter Spaltennamen für 25/200 Schritte, obwohl sie 5/10 Schritte verwendeten. Die CSV enthält nun die tatsächlichen Budgets. Der CLI-Befehl `summarize` verlangt 25/200, alle 25 Formen, 24 bzw. 25 Einheiten und vollständige Snapshots je Metrik. Doppelte Beobachtungen und ungültige Werte werden abgewiesen. Die interne Funktion `q_value` erlaubt weiterhin Teildiagnosen. Alte Smoke-CSV bleiben reine Funktionstests.
3. **Wesentlich, behoben.** Der Auswerter übersprang vorhandene Zeilen ohne Abgleich der gespeicherten Gewichtsprüfsumme. Beim Fortsetzen prüft er nun den Snapshot-Hash. Gitter und Gerät gehen in den Fingerprint ein. VAL wird per `ro_connect` mit derselben Reihenfolge und Normierung geladen. Ein zwischen Checkpoint und Snapshot unterbrochener Meilenstein wird beim Fortsetzen nachveröffentlicht.
4. **Ergänzt.** Die CSV zeigt beide Fehlermaße und Länge für den ersten rohen Kandidaten, die beiden Auswahlregeln sowie die jeweiligen verfeinerten Pfade. Aufwärmen der Auswertung mit derselben Poolgröße und Schrittzahl wie bei der Messung.

## Prüfpfad

- `data.load_split` filtert nach train, sortiert nach ID und liest die Kontrollpunkte direkt. Der Abgleich in `w8/leakage_lm_train_vs_val_conf25.csv` enthält 49 Zielverteilungen mit minimalem H = 0,148303 gegen laut #29 2 272 Trainingsdichten. Code und gespeicherte Abstände geprüft, vollständige Suche nicht wiederholt. Das schließt identische Dichten nach dem vereinbarten Rastertest aus. VAL bleibt Entwicklungsmenge.
- Dieselben Zufallsströme für Permutation, Partikel, gemeinsame geometrische Transformation, Rauschen und CFM-Ziehungen. Gewichte je Teilbatch nach tatsächlicher Größe. AdamW, globales Clipping, beide EMA und Epochenplan laufen einmal pro logischem Update bzw. Epochenende. Das Screening kürzt den Horizont des Cosinusplans nicht.
- Stufe A übernimmt dieselbe Start-, Partikel- und Rauschpaarung, 16 Euler-Schritte, CFG 2 und die Solver-Metriken. Historisches P1 wählt nach Parameterzeit und verfeinert nach Bogenlänge. W8-Q wählt und verfeinert nach Bogenlänge, Q_param beides nach Parameterzeit. Daher keine direkte Gleichsetzung mit P1. Die gemeinsame Verfeinerung von M Kandidaten ist ein separater Versuch. A und greek_upper_0 bilden eine Einheit.
- `sample_ms` erfasst das aufgewärmte Sampling, `q_ms` und `qp_ms` jeweils die gemessene gesamte Solverzeit. Keine interpolierten Zwischenzeiten verwendet. Für Trainingskosten über Fortsetzungen die Aufrufzeiten summieren. Die einzelnen Logs beginnen je Aufruf erneut bei null.

## Verifikation

Ab thesis_architecture mit CUDA_VISIBLE_DEVICES=-1, OMP_NUM_THREADS=2, MKL_NUM_THREADS=2

```powershell
../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=../Kontext/2026-12-19_autonome_forschung/runs/pytest_tmp_w8_r30b research_2026_12/tests/test_w8_harness.py research_2026_12/tests/test_w8_cli.py research_2026_12/tests/test_w8_eval.py --tb=short
../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=../Kontext/2026-12-19_autonome_forschung/runs/pytest_tmp_w8_r30c research_2026_12/tests/test_w8_eval.py::test_screening_requires_both_duplicate_labels --tb=short
```

30 Tests in 156,51 s plus ein nachträglicher Paneltest in 5,36 s bestanden. Darin BB2-CLI mit 4 Updates gegen 2+2, identischen Gewichten und EMAs sowie Auswertung eines kleinen Checkpoints auf zwei VAL-Zielen mit Rohgewichten und EMA. Die vier alten 50er-Smokes wurden nicht wiederholt. Ein erster Durchlauf während einer Änderung an eval_w8.py hatte einen Fehler beim Resume-Test. Bei unverändertem Harness bestand der Test. Windows meldete in beiden Läufen während nativer Torch-Operationen „access violation“, im zweiten bei AdamW. Der Prozess lief weiter und endete mit Exit 0. Ursache ungeklärt. Vor langen Läufen die vorgesehenen 50 GPU-Updates mit echtem Rezept je Kandidat prüfen, bei erneutem Auftreten die betroffene Konfiguration zunächst isolieren.
