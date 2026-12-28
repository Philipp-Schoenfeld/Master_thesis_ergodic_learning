# Ergebnisprüfung S2 und #151 · RBF-Längenskala (#162)

**Claude Code, 28.12.2026. Urteil: nach vier Textkorrekturen freigegeben.** Alle geprüften Zahlen stimmen.

**Unabhängigkeit.** Die Regeln und Auswertungsskripte stammen von Antigravity, der Berichtstext von Codex. Eine frühere Sitzung von Claude Code hat in `analyze_e1_gpmi_s2.py` den fehlerhaften Aufruf für die Zielkoeffizienten ersetzt und die Auswertung angestoßen. Der [Prüfer](verify_s2_nonauthor.py) verwendet deshalb weder diese Skripte noch `e1_s2_supplement.py`, sondern beginnt bei den Rohmessungen. Die allgemeinen Formeln für GP, Hellinger-Abstand und E_truth stammen aus dem früheren Prüfskript zu E1.9-CONF.

## Was nachgerechnet wurde

| Prüfung | Ergebnis |
|---|---|
| Manifeste aller sieben Vergleichsläufe gegen E1.1 | nur Längenskala, Erweiterungen und deren Code verschieden |
| Startpunkt und Rauschen je Form und Seed | in allen zehn geprüften Missionen gleich |
| Bahnen von `gpmi1` bei gleicher Planungslänge, gemeinsam gegen abweichend | 150 von 150 identisch, auch die Messwerte |
| Abweichende Planung ändert die Bahn gegenüber ℓ = 0,08 | 75 von 75 je Längenskala |
| Laufender Belief nutzt die Bewertungslängenskala | größte Abweichung im Mittelwert 6 × 10⁻⁸ (je eine Mission pro Form und Einstellung) |
| 1.050 Hellinger-Verläufe (`gpmi1`, `igreedy`, `dit630@0`, `dit630+A25`) | größte Abweichung 5,6 × 10⁻⁸ |
| 24 registrierte Vergleiche mit Intervall und Holm-Wert | alle reproduziert |
| E_truth(60) von `gpmi1` gegen `dit630@0`, vier Einstellungen | alle reproduziert |
| Erholung genau bei D = 60 | zählt als erholt, Zahlen stimmen (0 bis 12 von 75 bei ℓ = 0,04) |
| 32 Verschiebungen und 16 Richtungsvergleiche | mit dem Skript der Autoren wiederholt und gegen die CSVs gelesen, nicht ab Rohdaten |

Die Holm-Familien entsprechen den Regeln vom 24.12., 08:45 und 27.12., 05:35 (2 × 16 und 4 × 6). `A` und `greek_upper_0` zählen als eine Dichte. Keine Referenz verfehlt das Streukriterium. Planungszeiten werden zu Recht nicht verglichen.

## Befunde, alle im Bericht behoben

1. **Ausgelassener Rangtest.** Zu `dit630@0` gegen `lin+A100` bei ℓ = 0,04 stand nur, das Intervall lasse die Richtung offen. Der Wilcoxon-Test in derselben Tabelle zeigt p = 0,008 zuungunsten des Netzes (16 von 24 Dichten schlechter). Der Vorsprung vor `lin+A100` hängt damit an der Längenskala. Das steht nun auch in der Sicherheitstabelle des Abschlussberichts.
2. **Vorsprung bei gemeinsamer Längenskala 0,16.** Der Text zeigte, dass die relative Schwelle täuscht, wendete das aber nicht auf den Vorsprung von `gpmi1` an. Mit fester Schwelle ist der gepaarte Median gegen alle drei Gegner null. Die Aussage hält trotzdem, weil H(60) ohne Schwelle auskommt und auf 22 bis 24 von 24 Dichten besser ist. Der Abstand ist dort kleiner als bei 0,08.
3. **Zwei Versuchsteile, gleiche Bahnen.** Die Regel vom 27.12., 05:45 hält fest, dass beide Teile keine unabhängigen Belege sind. Im Bericht fehlte das.
4. **E_truth bei abweichender Planung.** Berichtet waren nur 1,32 und 3,82 bei gemeinsamer Änderung. Ergänzt sind 1,79 [1,70; 1,93] und 2,52 [2,37; 3,25].

## Grenzen

- Nur VAL, nur RBF, nur drei Längenskalen. Die feste Schwelle, H(60) von `gpmi1` und H(30) sind nachträgliche Vergleiche ohne Korrektur.
- Bei ℓ = 0,04 erholen sich die Gegner kaum. Die RMDT90-Differenzen dort messen vor allem, dass `gpmi1` die Schwelle überhaupt erreicht (55 von 75 gegen 0 bis 6).
- `tsp_ucb` wurde nicht mit anderer Längenskala gerechnet. Für die Hauptaussage zu RQ1 bleibt das offen.

```powershell
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_s2_nonauthor.py
```
