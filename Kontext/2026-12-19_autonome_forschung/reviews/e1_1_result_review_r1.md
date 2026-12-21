# E1.1 · Unabhängiges Ergebnisreview #44

21.12.2026, Codex · Autor des Berichts und der F1-Auswertung war Claude Code.

**Urteil nach Korrekturen – approve für VAL.** Kein blockierender Befund. CONF25 und die S5-Eskalation bleiben offen. Die Aussagen zur Planungsfrequenz sind explorativ.

## Unabhängige Reproduktion

Vom Projektstamm mit `.venv/Scripts/python.exe thesis_architecture/research_2026_12/verify_e1_f1.py`. Das Prüfskript liest nur die vorhandenen CSVs, ohne die Analysebibliothek aufzurufen. Es rekonstruiert r aus H, H0 und H_ref und bestimmt die anhaltende Erholung über den letzten unterschwelligen Horizont. Alle 2 100 Missionen stimmen bei 0,75, 0,90 und 0,95 hinsichtlich Ereignis und beobachteter Zeit überein. Die Prüfung beginnt bei den gespeicherten H-Werten und umfasst keine erneute GP-Anpassung.

Alle fünf geplanten Vergleiche pro Kernel haben 75 vollständige Paare aus Form und Seed 0–2. Nach Seedmittelung bilden A und greek_upper_0 gemeinsam eine der 24 gleich gewichteten Einheiten. 10 000 Bootstrap-Stichproben mit Seed 0, zweiseitiger SciPy-Wilcoxon ohne Nulldifferenzen und schrittweise Holm-Korrektur über alle zehn Tests reproduzieren die F1-Tabelle bis auf 1e−12. Sechs Tests in test_e1_stats.py bestanden.

| Kernel | A gegen B | Siege / Gleichstände / Niederlagen | Median Δ [95-%-KI] | Holm-p |
|---|---|---|---|---|
| RBF | dit630+A25 gegen lin+A100 | 3 / 15 / 6 | 0 [0, 0] | 0,766 |
| RBF | old500+A25 gegen lin+A100 | 3 / 15 / 6 | 0 [0, 0] | 0,766 |
| RBF | lin+A100 gegen lawn | 8 / 15 / 1 | 0 [−1, 0] | 0,313 |
| RBF | dit630+A25 gegen lawn | 6 / 17 / 1 | 0 [0, 0] | 0,766 |
| RBF | dit630+A25 gegen igreedy | 0 / 5 / 19 | 6,83 [1,67, 9,08] | 0,0000381 |
| AK | dit630+A25 gegen lin+A100 | 12 / 0 / 12 | 0 [−3,17, 4,33] | 0,989 |
| AK | old500+A25 gegen lin+A100 | 9 / 0 / 15 | 1,67 [−0,33, 3,33] | 0,766 |
| AK | lin+A100 gegen lawn | 15 / 1 / 8 | −2,17 [−6,67, 1] | 0,766 |
| AK | dit630+A25 gegen lawn | 15 / 2 / 7 | −3,33 [−6, 0] | 0,766 |
| AK | dit630+A25 gegen igreedy | 2 / 0 / 22 | 10,17 [7, 18,33] | 0,000307 |

## Befunde und Änderungen in 08_rq1_e1_1.md

- **Major.** Die Siegquote gibt jedem Gleichstand einen halben Punkt. Die ursprüngliche Aussage von 10 % echten Siegen bei RBF gegen igreedy war falsch. Beide Holm-signifikanten Tests sprechen für igreedy. Die übrigen acht belegen keine Überlegenheit. Bei den ersten vier RBF-Kontrasten bleiben nur 7–9 von null verschiedene Differenzen. Selbst ein Median-KI [0, 0] belegt hier keine praktische Gleichwertigkeit.
- **Major.** Zwei AK-Missionen von old500@0 erreichten das Rundenlimit. Beide sind aus der primären Familie ausgeschlossen, weil dieser Arm explorativ ist. Der Bericht nennt nun Nachbeobachtung, konservative Wertung und Sensitivität. Die Wilson-Intervalle über 75 Läufe sind rein deskriptiv. Für Inferenz über Formen gilt recovery_by_method.csv.
- **Minor.** r_gt1 bezieht sich auf das Maximum über die Mission. Die Informationsraten sind Mediane der Basisformmittel. K1 und K2 untersuchen H, eine kausale Erklärung der RMDT-Differenz bleibt offen. Bei AK old500 umfasst das K1-Intervall null.
- **Folge.** Nur AK dit630+A25 gegen lawn erfüllt die S5-Regel. Das bisherige Intervall berührt null und 3,33 übersteigt 5 % von 48. Den ursprünglichen Dreiseedbefund neben der adaptiven Erweiterung erhalten.
