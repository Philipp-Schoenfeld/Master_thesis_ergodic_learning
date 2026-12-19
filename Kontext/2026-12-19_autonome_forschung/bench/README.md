# W0b – Lokale Laufzeiten für die Versuchsplanung

Aus dem Projektstamm mit `.venv/Scripts/python.exe thesis_architecture/research_2026_12/bench_cells.py`.
Lauf vom 19.12.2026 um 11:09:22, RTX 2070 SUPER, 52,7 GiB frei auf C:.
`bench_environment.json` nennt den Basiscommit vor Aufnahme des Skripts. Jeder Lauf erhält ein
neues Verzeichnis. Nur der erste erfolgreiche Vollauf veröffentlicht die beiden Sammeldateien.
Die Zeitlimits je Teilprozess sind 300/420/360/540 s, insgesamt 19 Minuten ab Start des Elternlaufs.

## Was die CSV misst

CUDA-synchronisierte Sekunden, Median und Spannweite über technische Wiederholungen.
GPU-Spitze in MiB laut PyTorch einschließlich geladener Modelle. Nur Form A, keine Qualitätsaussagen.

- `infer` misst nach zwei Aufwärmaufrufen fünfmal plan() mit 256 vorbereiteten Partikeln.
  16 Schritte für die Flows, ein Durchlauf für selfsup. Laden separat. Für alle vier Netze zusammen
  ergeben 25 Formen × 3 Seeds × (0,76713 + 0,32838 + 0,77739 + 0,02746) s rund 143 s bei 16 Kandidaten.
- `solver` misst den Solveraufruf mit Verlauf für 16 Strahlen, ohne Spline-Fit und Rendering.
  Adam β=100 mit 1000 Iterationen kostet für 75 solche Pools rund 185 s. TSVEC nutzt β=1,
  Sun den gebündelten FM-Stein-Backend der Phase 1. Keine Zeit aus Zwischenständen abgeleitet.
- `pipeline` umfasst Partikelsampling, dit630, Rendering, erneuten Spline-Fit und Solver bis
  zur Ergebnisprüfung für einen Kandidaten. Spektralziel und Modell sind vorbereitet.
  Die fünf Budgets zusammen kosten hochgerechnet 75 × 2,994 s ≈ 225 s.
- `mission_*` misst vier Runden einschließlich Auswertung, ohne Laden und ohne DB.
  Zehn Kandidaten bei Planern, Streckenobergrenze 5 je Runde, 64 Beobachtungen je Runde,
  AK mit 200 Fit-Iterationen. Je eine Mission nach einer kurzen dit630-Adam-Aufwärmmission.
  Das Pilotprotokoll nutzt für lawn einen Eckstart und sonst die Mitte. Rauschen ist nicht
  methodenübergreifend gepaart. Für W3 gemeinsame Starts, Anfahrt und getrennte Zufallsströme vorsehen.
  TSVEC meldete bei der Tensorumwandlung ein schreibgeschütztes NumPy-Array (tsvec_svgd.py, Z. 517).
  Vor dem Hauptlauf auf In-place-Schreibzugriffe prüfen.

## Hochrechnung für Active Sensing

| Methode | RBF (s) | AK (s) |
|---|---:|---:|
| Lawn | 0,10 | 3,61 |
| Strahlen + Adam 100 | 1,38 | 4,70 |
| dit630 + Adam 100 | 2,15 | 5,56 |
| old500 + Adam 100 | 3,75 | 7,67 |
| dit630 + TSVEC 40 | 2,02 | 5,38 |
| Strahlen + Sun 60 | 11,15 | 11,29 |

25 Formen × 3 Seeds × 6 Methoden × 2 Kernel = 900 Missionen.
75 × 58,77 s ≈ 73,5 Minuten seriell bei dauerhaft geladenen Modellen.
Bei 15 Methoden mit gleichem Kostenmix rund 3,06 Stunden für vier Runden.
Als Planungsreserve zunächst 50 % aufschlagen und nach den ersten vollständigen Missionen
neu schätzen. Mehr Runden können wegen wachsender GP-Daten überlinear kosten.
Insbesondere Sun mit beiden Kerneln erneut kalibrieren, da der sonst typische AK-Aufschlag
in dieser Einzelmessung fast fehlt. Die gesamte Benchmark-Ausführung dauerte 165,93 s.
