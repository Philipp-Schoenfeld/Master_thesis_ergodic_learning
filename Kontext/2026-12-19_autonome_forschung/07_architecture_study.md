# Architekturstudie W8 – Zwischenstand am 22.12.2026, 17:25 Uhr

**Die Architekturwahl bleibt offen.** Sechs von neun Backbones sind im Screening ausgewertet. Fünf davon lassen sich nach Q nicht unterscheiden. Klar schlechter ist nur das MLP ohne Token-Attention (BB7). Welches Netz vorn liegt, hängt von der Fehlermetrik ab: nach E_arclen gewinnt die Auswahlregel für das schmale U-Net BB2, nach E_param für den Perceiver BB6.

Alle Zahlen sind explorativ (ein Trainingsseed, 11 % des vollen Budgets) und **ungeprüft**. BB8, BB5 und BB1 fehlen noch. Für laufende Vergleiche bleiben dit630, old500 und selfsup die festen Bezugspunkte. BB0 ist ein neu trainierter DiT-12 und nicht der vorhandene dit630-Checkpoint.

## Vergleich der Backbones

Q ist der registrierte Auswahlwert: E_arclen nach 200 Adam-Schritten für die beste von 16 Bahnen, gemittelt über drei späte Trainingsstände. Q_param ist dasselbe vollständig in Parameterzeit. Kleiner ist besser. Das Verhältnis zu BB0 ist je Dichte gepaart, ein Wert unter 1 spricht für das Netz in der Zeile.

| Netz | Q [95 % KI] | Verhältnis zu BB0 | Q_param [95 % KI] | Verhältnis zu BB0 |
|---|---:|---:|---:|---:|
| BB0 DiT-12 | 0,102 [0,050 bis 0,160] | 1 | 0,051 [0,043 bis 0,107] | 1 |
| BB2 unet2 | 0,105 [0,061 bis 0,137] | 0,98 [0,92 bis 1,18] | 0,086 [0,050 bis 0,115] | **1,16 [1,07 bis 1,30]** |
| BB4 U-ViT | 0,108 [0,061 bis 0,143] | 1,01 [0,87 bis 1,11] | 0,059 [0,038 bis 0,112] | 1,02 [0,91 bis 1,15] |
| BB6 Perceiver | 0,110 [0,065 bis 0,181] | 1,04 [0,97 bis 1,18] | 0,053 [0,032 bis 0,110] | 1,11 [0,95 bis 1,27] |
| BB3 DiT-6 | 0,116 [0,054 bis 0,161] | 1,03 [0,95 bis 1,15] | 0,070 [0,043 bis 0,116] | 1,12 [0,94 bis 1,30] |
| BB7 MLP | 0,127 [0,073 bis 0,190] | **1,27 [1,09 bis 1,43]** | 0,098 [0,051 bis 0,140] | **1,35 [1,24 bis 1,66]** |

Der Median der gepaarten Verhältnisse kann vom Quotienten der beiden Mediane abweichen. Bei BB2 und BB6 fällt das nach Q_param besonders auf. Fett markiert sind Intervalle ohne die 1.

**Die Wahl des Referenznetzes R ist nicht stabil.**

- **Nach Q** liegt BB0 vorn und BB2 innerhalb der 5-Prozent-Grenze. Dann entscheidet die Inferenzzeit für BB2. In den vollen Lauf kämen BB0, BB2, BB6 und BB4.
- **Nach Q_param** gilt dasselbe für BB0 und BB6. In den vollen Lauf kämen BB0, BB6, BB4 und BB3. BB2 fiele heraus.
- **Zieht man die 24 Dichten neu,** wird BB2 nach Q nur in 56 % der Fälle gewählt, BB0 in 27 %. Nach Q_param gewinnt BB6 in 59 % und BB2 in 2 % der Fälle.

Es gilt weiter die registrierte Auswahl nach Q. Ob die Arbeit E_arclen oder E_param verwendet, ist deine offene Entscheidung. Sie wirkt sich hier direkt aus.

### Was aus den Hypothesen wird

| Vorab registriert | Stand |
|---|---|
| Kein Backbone ist mehr als 10 % besser als BB0 | bisher kein Gegenbeispiel, drei Netze fehlen |
| BB2, BB3 und BB4 liegen innerhalb von ±10 % bei halber Inferenzzeit | Punktwerte passen (0,98 bis 1,03 bei 39 bis 50 % der Zeit). Alle drei Intervalle reichen über ±10 % hinaus, **Gleichwertigkeit ist also nicht gezeigt** |
| BB7 ist mehr als 20 % schlechter | Punktwert 27 %. Das Intervall schließt 20 % ein, belegt ist nur „schlechter“ |

## Roher Pfad, Verfeinerung und Glattheit

Die Werte gelten für den letzten Stand (13 320 Updates) und E_arclen.

| Netz | Erster Pfad | Bester von 16 | Nach 25 Schritten | Nach 200 Schritten | Diversität |
|---|---:|---:|---:|---:|---:|
| BB0 | 1,32 | 0,74 | 0,22 | 0,099 | 0,245 |
| BB2 | 1,60 | 0,76 | 0,32 | 0,125 | 0,235 |
| BB3 | 1,52 | 0,69 | 0,24 | 0,099 | 0,233 |
| BB4 | 1,42 | 0,68 | 0,25 | 0,112 | 0,231 |
| BB6 | 1,26 | 0,76 | 0,27 | 0,099 | 0,228 |
| BB7 | 2,26 | 1,28 | 0,50 | 0,124 | 0,162 |

- **Verfeinerung verdeckt Unterschiede.** BB7 startet mit dem 1,7-Fachen von BB0. Nach 200 Schritten bleibt am letzten Stand das 1,3-Fache.
- **BB7 streut weniger.** Diversität ist der mittlere paarweise RMS-Abstand der 16 Bahnen.
- **Die Pfadlänge erklärt die Rangfolge nicht.** Nach 200 Schritten liegen alle Mediane zwischen 3,80 und 3,96.
- **Adam macht die Bahnen bei konstanter Geschwindigkeit ruckiger.** Die mediane Änderung des RMS-Rucks liegt je nach Netz zwischen +3 230 und +4 363, alle sechs Intervalle über null. In Parameterzeit sinkt der Ruck, nur bei BB6 schließt das Intervall die Null ein.
- **Die Krümmung** (95. Perzentil) steigt nur bei BB7 erkennbar (+9,0 [5,4 bis 11,6]).

Nach Formfamilie zeigt sich bei zwei bis sieben Dichten je Gruppe kein Muster, das über die Streuung hinausgeht ([families.csv](w8/screen/families.csv)).

**Unsicherheit.** VAL umfasst 25 Formen. A und greek_upper_0 sind dieselbe Dichte, daher 24 Einheiten. Für Q gilt das geometrische Mittel über Trainingsstände und Doppelbelegung vor dem Median. Die Perzentilintervalle (10 000 Bootstrap-Stichproben über Dichten) erfassen weder Trainingsstreuung noch Modellselektion. Es gibt keine Korrektur für mehrfaches Testen.

## Lernverlauf und Kosten

![Lernkurven über Updates und gemessene Trainingszeit](w8/screen/learning_curves.png)

Die [Kurven](w8/screen/learning_curves.csv) zeigen E_arclen nach 25 Adam-Schritten und schwanken zwischen benachbarten Ständen deutlich. BB2 geht zuletzt von 0,255 auf 0,320 zurück. Deshalb verwendet Q drei Stände. Bei gleicher Trainingszeit statt gleicher Updatezahl hat BB0 keinen sichtbaren Vorsprung vor BB3, BB4 und BB6.

| GPU, Seed 42 | Parameter (Mio.) | Median s/Update | Reine Updatezeit (h) | Warme Inferenz, 16 Pfade (ms) | Speicher (MiB) |
|---|---:|---:|---:|---:|---:|
| BB0 | 40,0 | 0,633 | 2,35 | 367 | 2 601 |
| BB2 | 19,8 | 0,295 | 1,09 | 142 | 1 309 |
| BB3 | 20,4 | 0,357 | 1,33 | 182 | 1 509 |
| BB4 | 21,3 | 0,365 | 1,36 | 180 | 1 561 |
| BB6 | 19,3 | 0,257 | 0,96 | 171 | 1 320 |
| BB7 | 12,4 | 0,131 | 0,50 | 45 | 758 |
| BB8, 50 Updates | 19,8 | 3,55 | läuft | 697 | 3 483 |

**BB8 ist viel teurer als geplant.** Der selektive Scan läuft als Python-Schleife und braucht je Update rund achtmal so lang wie geschätzt (0,45 s). Ein volles Training würde etwa 119 Stunden je Seed dauern. Das liegt an der Umsetzung ohne CUDA-Kernel und sagt nichts über die Modellfamilie.

Die Inferenz umfasst 16 Schritte ohne Adam (Median aus fünf Wiederholungen).

## Rettungslauf für BB7

Der Plan sieht einen zweiten Versuch mit Lernrate 3e-5 vor, wenn ein Netz nach 3 996 Updates mehr als 50 % hinter R liegt. **BB7 löst diese Regel aus** (1,98-Faches von BB2). Das war bisher übersehen worden. Der Lauf ist eingereiht, ein Ergebnis gibt es noch nicht. In die Auswahl geht der bessere der beiden Läufe ein, als Rettungslauf markiert. BB7 hat damit einen Versuch mehr als die übrigen Netze.

## Frühere Pilotstudie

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

Für **17 der 23 Zeilen** fehlt das Screening auf der GPU: BB8, BB5, BB1 und alle Encoder-, Formulierungs- und Trainingsvarianten. Diese 14 Varianten starten erst, wenn R feststeht. Offen sind außerdem der Rettungslauf für BB7, alle vollen Trainings und CONF25.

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
| OT-CFM und alternative Kopplungen | Eine minibatchweise Zuordnung muss Ziel und Start erhalten. Eine freie Umordnung der Bahnen verletzt die Konditionierung. |

## Reproduktion des Screenings

Die [Screening-Tabelle](w8/screen/screen_table.csv) und [Intervalle mit Mittelwert und Maximum](w8/screen/intervals.csv) beruhen auf den vollständigen VAL-Panels. Metrikvergleich, Stabilität von R und Rettungsregel stehen in [sensitivity.json](w8/screen/sensitivity.json). Die [Kurztestanleitung](w8/README.md) nennt die Befehle für die CPU-Tabelle. Für Tabellen und Lernkurven ab thesis_architecture in PowerShell ausführen.

~~~powershell
$d = '../Kontext/2026-12-19_autonome_forschung'
../.venv/Scripts/python.exe -m research_2026_12.w8_screen_summary --runs_dir "$d/runs/w8" --out_dir "$d/w8/screen"
../.venv/Scripts/python.exe -m research_2026_12.w8_intervals $d
../.venv/Scripts/python.exe -m research_2026_12.w8_screen_sensitivity --runs_dir "$d/runs/w8" --out_dir "$d/w8/screen"
~~~
