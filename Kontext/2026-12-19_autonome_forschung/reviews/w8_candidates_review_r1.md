# W8.2 · Technische Vorprüfung vom 21.12.2026

**Urteil offen.** Codex hat #31 abgeschlossen, Claude Code hat BB4–BB8 begonnen. Beide sind Mitautoren. Antigravity muss vor #33 ein unabhängiges Urteil ergänzen. Diese Vorprüfung verbraucht keine unabhängige Reviewrunde.

| Prüfpunkt | Befund und verbleibende Prüfung |
|---|---|
| Initialisierung | BB4/6/8 setzen die Cross-Attention-Projektion auf null, BB6/7 und CE1 auch die ungegateten Attention-Ausgänge. BB5 setzt das adaLN-Gate auf null. Bei gleichzeitig verschwindender Projektion und Gate hätte das Produkt nach beiden Faktoren Gradient null. Beim Review den Gradientenfluss nach Öffnung der Gates prüfen. |
| Räumliche Information | BB7 nutzt vier gelernte Abfragen, CE1 induzierte Attention. In den neuen Backbone- und Encodermodulen fand sich kein räumliches Mittelwert-Pooling. Für das später ausgewählte R die Schnittstelle zum Tokenizer erneut testen. |
| GF1 | Mit a = cos(πt/2), b = sin(πt/2) gilt x = a·Rauschen + b·Daten und v = a·Daten − b·Rauschen. Die Drehung um πΔt/2 rekonstruiert mit exaktem v die nächste Position. Der Orakeltest prüft 1, 2 und 16 Schritte. |
| GF2 | Die Schrittweite wird vor der Mikrobatch-Aufteilung gezogen. Jede vierte Zeile nutzt den Mittelwert zweier gradientenfreier Halbgeschwindigkeiten, die zweite am Euler-Zwischenpunkt. Der Gittertest prüft Anteil und Zeitgrenzen. Offen bleibt die unabhängige Kontrolle der Zielwerte bei nichtkonstantem Feld und des CFG-Verhaltens. |
| Vergleichbarkeit | Laut [Tabelle](../w8/smoke100_final/timings.csv) liegen BB2–6 und BB8 bei 19,28–21,33 Mio. Parametern. BB7 liegt mit 12,38 Mio. über der Schätzung von 10 Mio. BB0 und BB1 haben 39,95 bzw. 87,49 Mio. Gleiche Updatezahl kontrolliert weder Kapazität noch Rechenzeit. CE/GF/TR auf BB7 sind Funktionstests. |

Ab thesis_architecture mit CUDA_VISIBLE_DEVICES=-1, OMP_NUM_THREADS=1 und MKL_NUM_THREADS=1 bestanden 12 Tests in 4,35 s. 41 weitere waren abgewählt.

```powershell
../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider research_2026_12/tests/test_w8_variants.py research_2026_12/tests/test_w8_backbones.py -k 'ddim or shortcut or projections or pool or zero_velocity or hybrid_null' --tb=short
```
