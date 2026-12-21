# Architekturstudie W8 – Zwischenstand am 21.12.2026

**Die Architekturwahl bleibt offen.** Für die laufenden Vergleiche behalten wir dit630, old500 und selfsup als feste Bezugspunkte. BB0 trainiert einen DiT-12 neu. Sein Ergebnis lässt sich deshalb getrennt vom vorhandenen dit630-Checkpoint beurteilen. Das Screening wartet auf den Abschluss der laufenden GPU-Kette. Eine unabhängige Ergebnisprüfung ist erst nach der Bestätigung möglich.

## Welche Evidenz trägt die Entscheidung bisher?

Die [Pilotstudie P2, Abschnitt 4](../2026-12-16_unet_dit_research/05_cluster_bestand_daten_plan.md) zeigt, wie stark die Wahl des Messzeitpunkts den Vergleich beeinflusst. Die Tabelle gibt den früheren Median von E_arclen nach 200 Adam-Schritten auf 25 Entwicklungsformen wieder (Seed 42, Rohgewichte, kleiner ist besser). Striche markieren fehlende Messpunkte.

| Updates | unet2 | DiT-6 | DiT-12 | Altes U-Net |
|---:|---:|---:|---:|---:|
| 1 998 | 0,159 | 0,156 | 0,144 | 0,133 |
| 3 996 | 0,148 | 0,133 | 0,156 | – |
| 6 660 | 0,155 | 0,115 | 0,123 | – |
| 9 990 | 0,113 | 0,110 | – | – |
| 13 320 | 0,104 | 0,138 | – | – |

Bei 9 990 Updates liegt DiT-6 knapp vorn, beim nächsten Messpunkt unet2. Für den letzten Punkt berichtet P2 ein gepaartes Verhältnis DiT-6/unet2 von 1,00 (95-%-KI 0,72–1,36). Der Median der formweisen Quotienten kann vom Quotienten der beiden Tabellenmediane abweichen. Ein Gleichwertigkeitsnachweis fehlt. W8 ändert zudem die Auswahl aus 16 Bahnen und fasst zwei identische Dichten zusammen. Die Pilotwerte bleiben deshalb außerhalb der W8-Rangfolge.

## Technische Prüfung aller 23 Varianten

[Messdaten](w8/smoke100_final/timings.csv) und [Reproduktionsbefehle](w8/README.md) für 100 CPU-Updates je Variante auf den ersten 32 Trainingszeilen, Batch 4, Seed 42. Die letzte Spalte misst eine Bahn ohne Datenaufbereitung und Solver (Median dreier warmer Aufrufe, ein CPU-Thread). GF4 berechnet alle Köpfe. Parallele Last und das verkleinerte Rezept beschränken die Vergleichbarkeit. Die Trainingszeit umfasst alle 100 Updates.

| ID | Modell und Prüffrage | Parameter | Training (s) | Schritte pro Inferenz | Inferenz (ms) |
|---|---|---:|---:|---:|---:|
| BB0 | DiT-12 als neu trainierte Referenz | 39954818 | 92,92 | 16 | 1368,94 |
| BB1 | Altes U-Net als Ausgangspunkt der Arbeit | 87494018 | 250,90 | 16 | 3409,10 |
| BB2 | unet2 mit schmalem Engpass für kurze Sequenzen | 19784962 | 45,43 | 16 | 1204,65 |
| BB3 | DiT-6 zum Größenvergleich mit unet2 | 20442242 | 38,71 | 16 | 971,10 |
| BB4 | U-ViT für lange Skip-Verbindungen | 21332738 | 36,78 | 16 | 711,70 |
| BB5 | MM-DiT für gemeinsame Attention beider Modalitäten | 20288642 | 36,69 | 16 | 728,99 |
| BB6 | Perceiver für kompakten Kontext aus vielen Partikeln | 19275266 | 41,68 | 16 | 833,47 |
| BB7 | Residual-MLP als einfache Kontrolle bei 50 Koordinaten | 12377138 | 18,42 | 16 | 188,26 |
| BB8 | Selektiver Scan für bidirektionale Sequenzverarbeitung | 19826306 | 238,41 | 16 | 1916,90 |
| CE1 | Set Transformer für Kontext je Partikel | 18015794 | 29,37 | 16 | 437,65 |
| CE2 | Spektraltokens für dieselbe Basis wie im Solver | 12304562 | 23,78 | 16 | 260,59 |
| CE3 | Hybrid für globale Frequenzen und lokale Partikel | 12383666 | 25,34 | 16 | 250,40 |
| CE4 | Bildpatches für Peaks zwischen Partikeln | 12203570 | 25,09 | 16 | 360,43 |
| CE5 | Mehrskalige Fourier-Merkmale für schmale Peaks | 12377138 | 20,17 | 16 | 226,01 |
| GF1 | DDIM mit v-Prädiktion als Diffusionsvergleich | 12377138 | 16,65 | 16 | 192,40 |
| GF2 | Shortcut für variable Schrittzahl | 12525746 | 27,65 | 16 | 324,72 |
| GF3 | Regression als Kontrolle ohne Zufall | 12377138 | 21,94 | 1 | 8,35 |
| GF4 | 16 Hypothesen für Vielfalt in einem Aufruf | 12417938 | 20,52 | 1 | 15,84 |
| GF5 | Selbstüberwachung ohne Lehrerziel | 12377138 | 26,13 | 1 | 12,19 |
| TR1 | Verwerfen unzulässiger Augmentierungen gegen Randhäufung | 12377138 | 17,12 | 16 | 172,97 |
| TR2 | Hilfsverlust nur mit Bedingung gegen Zielkonflikte | 12377138 | 19,97 | 16 | 188,83 |
| TR3a | Hilfsverlust in FP32 zur Präzisionskontrolle | 12377138 | 16,66 | 16 | 234,06 |
| TR3b | Bogenlängengewichte zur Anpassung an die Ausführung | 12377138 | 20,18 | 16 | 221,11 |

CE, GF und TR laufen hier auf BB7. Nach der Backbone-Auswahl ändern sich damit potenziell alle Parameterzahlen und Zeiten dieser Zeilen. CE0 und GF0 entsprechen dem gewählten Backbone R im Standardrezept. Alle 23 Varianten erzeugten im Funktionstest 16 endliche Bahnen mit fixiertem Start. Der sporadische native Absturz beim CPU-Rückwärtslauf von BB8 bleibt ein Stabilitätsrisiko. Bei TR3a kann der CPU-Test den Präzisionsunterschied unter gemischter GPU-Präzision nicht belegen.

## Welche Messungen fehlen?

Für **alle 23 Zeilen** fehlen die vergleichbaren W8-Lernkurven über Updates und verstrichene Zeit, GPU-Kosten, Rohqualität, Qualität nach 25 und 200 Adam-Schritten, Pfadlänge, Diversität und Glattheit. Aus einem letzten Trainingsverlust lässt sich dafür kein Konfidenzintervall bestimmen.

1. Im [Screening](06_w8_plan.md) entscheidet E_arclen nach 200 Schritten für die vorab nach E_arclen beste von 16 Bahnen. Q aggregiert zunächst geometrisch über 9 990, 11 655 und 13 320 Updates, dann per Median über 24 VAL-Einheiten. Innerhalb von 5 % entscheidet die warme Inferenzzeit. Die Auswahl mit Seed 42 bleibt explorativ.
2. Im Volltraining vergleichen wir BB0 und die eingefrorene Auswahl bei 119 880 Updates mit EMA 0,9999. Für jede Form mitteln wir über Seeds 42–44. E_param und E_arclen, Einzelbahn und Pool sowie Glattheit bei Zeit- und Bogenlängenparametrisierung zeigen mögliche Zielkonflikte.
3. Auf CONF25 vergleichen wir gepaarte Formmittel mit BB0 (Wilcoxon, Holm für Q). Die 95-%-Intervalle der medianen Quotienten beruhen auf 10 000 Bootstrap-Stichproben über 25 Formen. Sie erfassen keine zusätzliche Unsicherheit über neue Trainingsseeds. Externe Vergleiche erfordern identische Starts und Samplingbedingungen. Die [Auswertungsanleitung](w8/README.md) trennt diese Vergleiche von F8.

## Welche Alternativen bleiben außerhalb des Trainings?

Die Zuordnung folgt dem [Literaturbericht](03_related_work.md) und den Kriterien in [W8 §6](06_w8_plan.md). Eine verwandte Variante prüft jeweils nur die genannte Frage. Ein negatives Ergebnis dieser Variante schließt die übrige Familie nicht aus.

| Familie | Grund für die Abgrenzung |
|---|---|
| Spektrale, Kernel- und Transportmaße, SVGD, TSVEC, FM-Stein | Diese Verfahren definieren ein Ziel oder optimieren Bahnen. Ein Wechsel des nachgelagerten Lösers gehört zum Vergleich in RQ2. |
| Gelernte Pushforward-Abbildungen und ergodische Rückkopplungsregler | Eine räumliche Abbildung oder ein Regelgesetz liefert ohne zusätzliche Integration keinen startfixierten Kontrollpunktvektor. |
| GP-Akquisition, informationsbasierte IPP, RL und Diffusions-IPP | Sie wählen Aktionen anhand fortlaufender Messungen. Der Trainingsdatensatz enthält keine interaktiven Beobachtungsverläufe. RQ1 prüft die Planungsaufgabe. |
| Abruf früherer Lösungen, amortisierte Regression | Für den Abruf müssten Distanz und Startanpassung separat festgelegt werden. GF3 und GF4 prüfen die direkte Vorhersage mit einer bzw. mehreren Lösungen. |
| MPD, Flow-Opt und MPC mit Dynamik oder Nebenbedingungen | GF1 prüft Diffusion auf denselben Splines. Gekoppelte Roboterzustände, aktive Multiplikatoren und dynamische Rollouts fehlen im W8-Trainingsziel. |
| B-Spline-Policies für Roboter, π0 und RDT-1B | Die Spline-Ausgabe ist bereits gemeinsam. Für Bild-, Sprach- und Aktionsvortraining fehlen hier gepaarte Demonstrationen. |
| Latente Diffusion | Ein Autoencoder fügt bei 50 Ausgabekoordinaten einen eigenen Rekonstruktionsfehler hinzu. |
| MeanFlow und Consistency | GF2 prüft wenige Schritte im gemeinsamen Flow-Training. MeanFlow benötigt zusätzliche Richtungsableitungen, Consistency ein eigenes Konsistenzrezept. |
| Reflow und progressive Destillation | Zusätzliche Lehrerläufe und Trainingsstufen verändern das festgelegte Rechenbudget. |
| E(2)-äquivariante Netze und Graphencoder | Beliebige Translationen erhalten die Quadratgrenzen nicht. Die Partikel besitzen keine vorgegebene Nachbarschaft. CE1 modelliert Beziehungen ohne festgelegten Graphen. |
| Riemannsches Flow Matching, LBO auf Oberflächen | Das ebene Quadrat enthält weder Oberflächengeometrie noch SE(3)-Orientierungen. |
| Top-k-Lehrer und Hindernisreparatur im Training | Pro Bedingung liegt eine Lehrerbahn vor. Passende Trainingspaare mit Hindernissen fehlen. |
| Kosten- und Belief-Guidance, Best-of-N, alternative Integratoren | Diese Eingriffe verändern die Inferenz und lassen sich mit eingefrorenen Gewichten in W6 isolieren. |
