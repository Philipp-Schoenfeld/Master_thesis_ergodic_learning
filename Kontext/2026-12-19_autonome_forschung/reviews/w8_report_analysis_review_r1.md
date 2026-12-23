# Review #116 · erweiterte W8-Berichtsauswertung

**Claude Code, 23.12.2026, Nichtautor der geprüften Änderungen (Codex, Sitzung 179).**
Die ursprünglichen Fassungen von `w8_screen_summary.py` und `w8_screen_sensitivity.py` stammen von Claude Code.
Geprüft wurden die Ergänzungen und [Bericht 07](../07_architecture_study.md).

**Urteil: freigegeben mit Textkorrekturen.** Alle veröffentlichten Zahlen stimmen. Eine Aussage aus dem Protokoll
vom 22.12. war falsch begründet (B1), und im Bericht fehlten mehrere Einordnungen (B2 bis B5). Alles ist eingetragen.
Das Ergebnisreview nach den Volltrainings bleibt nötig.

## Was geprüft wurde

| Punkt | Ergebnis |
|---|---|
| Reproduktion | Der Aufruf aus dem Bericht liefert in einem neuen Ordner alle elf Dateien in `w8/screen` byteweise gleich. |
| Unabhängige Nachrechnung | [Prüfskript](w8_report_analysis_probe_116.py) ohne die geprüften Module: 408 Intervallzeilen, 70 Vergleiche am letzten Stand und 36 Vergleiche je Stand. Schätzer gleich bis auf Rundung. Intervallgrenzen der Verhältnisse mit anderem Zufallsstrom höchstens 3,9 % verschieden. |
| Berichtstabellen | 162 Zellen in fünf Tabellen gegen die Rohzeilen, kein abweichender Punktwert. |
| Trainingszeit BB8 | Aufrufgrenzen allein aus den Rücksprüngen der Stoppuhr bestimmt, sie decken sich mit den sieben Zusammenfassungen. 13,24 h Trainingszeit, davon 13,23 h Updates. Der letzte Aufruf allein ergäbe 1,24 h. |
| Trennung BB7-Rettung | Eigener Lauf, eigene Zeilen, eigener Fingerabdruck. Nicht in Q-Rangfolge oder Lernkurven. |
| Snapshots und Protokolle | Volles und reduziertes Protokoll liefern nach 25 Schritten auf allen 600 gemeinsamen Punkten denselben Wert für E_arclen. |
| Dichtemittel | Geometrisch für Q und `paired_snapshots`, arithmetisch für `paired_last`, beides so beschrieben. Der Unterschied beträgt höchstens 6,3 % je Verhältnis. Bei keinem im Bericht zitierten Vergleich ändert sich, ob das Intervall die 1 enthält (einzige Änderung: Rohlänge BB8, obere Grenze 1,006 gegen 0,998). |
| Tests | 24 bestanden (intervals 2, screen_summary 3, screen_sensitivity 5, axis 14). |

## Befunde

**B1 (major, behoben) · Reproduzierbarkeitsprüfung nach Plan §4.1.** `decisions.md` (22.12., 05:00 Uhr) meldet für BB2
„0,6 % Abweichung, bestanden“. Verglichen wurde Q (Mittel über drei Stände, 24 Dichten, Auswahl nach E_arclen) mit dem
Pilotwert 0,104 (ein Stand, 25 Formen, Auswahl nach E_param). Der direkte Vergleich bei 13 320 Updates ergibt 0,1245
gegen 0,1042, also +19,5 % und damit knapp unter der Schwelle von 20 %. Mit gleicher Auswahlregel sind es 0,1245 gegen
0,087 (+43 %). Das hätte eine Klärung gebraucht. Die gespeicherten Pilotpanels haben dieselben Starts, Partikel und
dasselbe Rauschen:

| Stand 13 320, Adam 200, Auswahl E_arclen | Mediane Pilot → W8 | Gepaart | p | W8 besser |
|---|---|---|---:|---:|
| BB2 / unet2 | 0,087 → 0,124 | 1,02 [0,92 bis 1,27] | 0,33 | 11/24 |
| BB3 / DiT-6 | 0,104 → 0,085 | 1,06 [0,86 bis 1,16] | 0,62 | 8/24 |

Beide Mediane wandern in entgegengesetzte Richtungen, gepaart ist kein systematischer Unterschied erkennbar. Die
plausibelste Erklärung ist die Streuung eines einzelnen Trainingsstands. Ein Nachteil des neuen Trainingscodes ist
damit nicht ausgeschlossen (obere Grenze 1,27). Das Screening läuft weiter. Für die Deutung zählt: Die Mediane einzelner
Stände streuen stärker als die Q-Abstände der sechs vorderen Netze (höchstens 16 %).

**B2 (minor, behoben) · Inferenzzeit.** Der Bericht nannte nur den letzten Aufruf. Bei BB8 liegen die sieben Aufrufe
zwischen 693 und 881 ms, bei BB0 bei 339 und 367 ms. BB2 gegen BB0 bleibt klar. BB3, BB4 und BB6 (182, 180, 171 ms) sind
nicht getrennt. Die vorläufige Kandidatenmenge hängt davon nicht ab.

**B3 (minor, behoben) · Einzelne Stände.** Der Zeitpunkteffekt war nur für BB2 beschrieben. BB4 liegt nach 9 990
Updates bei 0,87 [0,74 bis 0,96] und wäre dort mehr als 10 % besser als BB0. Das steht jetzt bei der ersten Hypothese.

**B4 (minor, behoben) · BB7-Rettung.** Q ist beim zweiten Lauf schlechter (0,152 gegen 0,127), gepaart ist das nicht
aufgelöst (1,11 [0,92 bis 1,23]). Die Regel entscheidet nach dem Punktwert, der erste Lauf zählt weiter.

**B5 (Hinweis, dokumentiert) · Zwei Codestände.** BB0, BB2 und BB3 liefen vor Commit 1ea405f2, die übrigen danach.
`check_pairing` vergleicht die Code-Prüfsummen zwischen Läufen nicht. Der Diff ändert nur GF4-Zweige, und BB0 liefert mit
beiden Ständen dieselben Werte. Bei künftigen Änderungen muss das wieder von Hand geprüft werden.

**B6 (Hinweis) · Abbruch während laufender Auswertung.** `w8_intervals` bricht jetzt ab, solange ein Lauf in `runs/w8`
ein unvollständiges Panel hat. Das ist sinnvoll. Bis dahin den Kopierweg aus dem Bericht verwenden.

## Reproduktion

```powershell
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/w8_report_analysis_probe_116.py
```

Teil 8 liest die Pilotpanels schreibgeschützt aus `unet2-worktree` neben diesem Repository und entfällt, wenn der
Ordner fehlt.
