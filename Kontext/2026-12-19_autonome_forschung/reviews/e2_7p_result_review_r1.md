# E2.7-P · unabhängiges Ergebnisreview #66

Codex, 22.12.2026, geprüft gegen 312d3a011 (Claude Code). **Approve nach Korrekturen**, ausschließlich deskriptiv. Keine offenen Blocker. Codex war bereits an der Implementierungsprüfung #62 beteiligt.

## Nachrechnung

Die drei CPU-Befehle aus 09_e2_7.md mit unveränderten Eingaben und Ausgabepräfixen unter runs/review66 ausgeführt. Alle 15 Dateien stimmen per direktem Bytevergleich überein, einschließlich peaks_contrast.csv, tsvec_b100_contrast.csv und envelope_adam1000_summary.csv. Ab thesis_architecture mit deaktivierter CUDA und einem OMP-Thread bestanden alle 11 Tests in research_2026_12/tests/test_peaks.py.

Quoten, Vorzeichen und Schrittbudgets mit den Kontrasttabellen verglichen. Energien, Längen und Zulässigkeit aus den Zellzeilen nachgerechnet. Für jede der 36 Formen pro Metrik das Minimum unter zulässigen Gewinnern erneut bestimmt, zuerst aus Haupt- und Hüllenlauf, dann zusätzlich mit β = 100. In beiden Fällen je 12 eindeutige Richtungen für Auslassen, Besuch und Besuch bei aufsteigendem Gewicht. Damit ist das Quorum 8 erfüllt. E_param bezieht sich ebenfalls auf die nach E_arclen gewählten Sieger.

## Korrigierte Befunde

- Wesentlich. Die Regel vom 22.12. um 01:10 erkennt bei 0,10 einen Besuchsvorteil an. Die Ergänzung um 08:45 ist als symmetrische zweite Betrachtung gerechtfertigt. Sie darf den Endpunkt nicht rückwirkend ersetzen. Zeile 6 weist beide Ergebnisse aus.
- Wesentlich. Bei 0,10 ändern 33 tsp_fill- und 30 dit630-Zellen den Siegerindex zwischen Adam 100 und 1000 (je 36 Paare über Form und Seed im Hüllenlauf). Die Rückkehr desselben Pfads ist unbelegt. Auch S1 enthält Verfehlungen. Bei Sun mit old500 sind drei Sieger bei 25 Schritten unzulässig.
- Wesentlich. Große Energien belegen keine fehlende Konvergenz von Sun. Der Bereich der E_param-Mittelwerte wurde korrigiert. Der β-Vergleich isoliert keinen Mechanismus für TSVEC. Gleiche Verfehlungsquoten bedeuten keine Gleichheit der Pfade.
- Kleinere Korrekturen betreffen die symmetrische Lage der Zentren, die Trennung von Schrittbudget und gemessener Zeit sowie den unveränderten Adam-Kontrast bei festen Budgets.
