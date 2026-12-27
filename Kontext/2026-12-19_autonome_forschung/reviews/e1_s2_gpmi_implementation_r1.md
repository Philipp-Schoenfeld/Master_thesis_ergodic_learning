# Unabhängiges Implementierungsreview S2 für `gpmi1` (#151)

- **Prüfer:** Claude Code. Autor von Regel, Wrapper, Auswertung und Kette ist Antigravity (Commits `eb90ba882`, `230a0f96e`). Die zugrunde liegenden Läufer `run_blind_gpmi.py` und `run_blind_missions.py` stammen von Claude Code und wurden früher von Codex geprüft.
- **Datum:** 27.12.2026, vor der ersten S2-Mission und vor der ersten `gpmi1`-Mission mit anderer Längenskala.
- **Urteil:** nach einer kleinen Korrektur **freigegeben** (beide Arme).

## Geprüft

Nachrechnung: [e1_s2_gpmi_r1_probe.py](e1_s2_gpmi_r1_probe.py), nur CPU.

| Punkt | Ergebnis |
|---|---|
| Paarung mit S2 | Die Konfiguration, die der Wrapper bei 0,04 und 0,16 in den Fingerprint schreibt, ist bis auf die beiden `gpmi`-Erweiterungen identisch mit der des S2-Läufers. Alle Codedateien von S2 sind enthalten. |
| Paarung mit E1.1 (Arm B) | Konfiguration identisch mit dem gespeicherten Manifest von `e1_1_main_val`, alle dort erfassten Codedateien enthalten |
| Reihenfolge der Patches | Der Live-Belief hat die neue Längenskala, und `gpmi1` plant mit genau diesem Belief. In Arm B bleibt der Live-Belief bei 0,08. |
| Planung | An 96 Schritten je Einstellung gegen eine direkt gelöste Posterior-Varianz geprüft: Der gewählte Schritt ist bis auf 8e-7 (Größe der Zufallsstörung bei Gleichstand) der beste. Rechnung in float64. |
| Auswertung | Mit den fertigen Daten aus E1.8 gefüttert, liefert sie alle sechs RBF-Zeilen der geprüften E1.8-Tabelle: gleiche Mediane, KIs und p-Werte |
| Verfahren | `igreedy`, `dit630@0` und `dit630+A25` gehören zum S2-Satz (acht Verfahren) |
| Kette | Trockenlauf für `coupled`, `misspec` und `all` mit Exit 0. Run-Namen, H_ref-Namen und Missionszahlen passen zur S2-Stufe. Speicherwächter, Warteschlange und Fortsetzen wie in den geprüften Ketten |
| Tests | 8 von 8 bestanden, nach der Korrektur erneut |

## Befunde

- **m1, behoben:** Der Vergleichslauf `--matched_gpmi` (E1.8) wurde ohne Prüfung eingelesen. Ein Lauf mit anderem Protokoll, anderem H_ref oder fehlenden Missionen wäre nicht aufgefallen. Jetzt gelten dieselben Bedingungen wie für die übrigen Läufe, ein Test sichert das ab. `e1_8_gpmi_val` erfüllt sie.
- **m2, Deutung, in `decisions.md` ergänzt:** Bei RBF hängt die Route von `gpmi1` nur vom Start und vom Planungskern ab. Arm A und Arm B fahren deshalb für dieselbe Planungslänge **exakt dieselben Bahnen** (Abweichung 0,0) und bekommen dieselben Messwerte. Sie unterscheiden sich nur in der Bewertung und in den Vergleichsverfahren. Sie dürfen nicht als zwei unabhängige Bestätigungen gezählt werden.

## Grenzen der Aussage

- Nur Arm B beantwortet Grenze 2 des Abschlussberichts direkt: falscher Planungskern bei fester Bewertung. Arm A ändert für alle Verfahren zugleich Belief, Bewertung und H_ref.
- r und RMDT90 sind je Längenskala auf ein eigenes H_ref bezogen. Absolute Werte zwischen 0,04, 0,08 und 0,16 sind nicht direkt vergleichbar, nur die Differenzen innerhalb einer Stufe.
- Erholt sich bei einer Längenskala kaum ein Lauf, bedeutet „kein Unterschied“ dort „beide nicht erholt“.
- Die Kette kann nach S2 hinter weiteren Zusatzläufen warten, weil `ext_sequence.ps1` sofort die nächste Stufe startet. Das kostet nur Zeit.
