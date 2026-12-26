# Restpunkte aus #136 · Nachprüfung #141

**Alle Restpunkte sind bestätigt oder im Bericht korrigiert.**

Claude Code, 26.12.2026. Autor der Auswertungen: Antigravity. Berechnung mit [check_141.py](check_141.py) und Einzelabfragen, nur CPU und nur lesend. Keine Tabelle geändert, nur Berichtstexte.

| Punkt | Ergebnis |
|---|---|
| Zeitinterpolation ([10](../10_rq2_prior.md)) | **Korrigiert.** 6,4 / 4,1 / 38,3 % sind richtig. Bei 48 Zellen stand der obere der beiden mittleren Werte im Text (6,6 / 4,2 / 39,0 %). Die Zahl der bestandenen Zellen ändert sich nicht. |
| Akquisitionsfunktionen ([08 §16](../08_rq1_e1_1.md)) | **Korrigiert.** `debt_ucb` ist erst ab Runde 4 am nächsten an der Unsicherheit, in Runde 2 ist es `phi_ucb`. Bei der Trägerfläche liegt `debt_ucb` auf CONF25 nur in Runde 7 (beide Kernel) und Runde 11 (AK) vorn. `phi_ei` behält ab Runde 4 0,3 bis 2,7 % der Fläche, nicht 0,5 bis 0,8 %. Die Werte zu `phi_mi`, `phi_lse` und `phi_eid` in Runde 11 stimmen. |
| C24 ([05](../05_rq3_reanalysis.md)) | **Korrigiert.** Der Ruck fällt bei allen vier Lösern monoton. Der Hellinger-Abstand steigt nur bei `fourier_gn` und `tsvec` durchgehend, bei `kernel_erg` und minimal bei `svgd` nicht. Die Längen (6,01 auf 2,71) und der Wiederanstieg bei `tsvec` ab w = 50 stimmen. |
| W8-Metrikkonflikt ([07](../07_architecture_study.md)) | **Korrigiert.** 13,0 bis 17,8 stimmt. Der umgekehrte Faktor beginnt bei 6,8 (BB7), nicht bei 7,5. Die Pfadverlängerung beginnt bei 1,03. Der Satz, die Vorauswahl schöpfe 90 bis 100 % des Pool-Gewinns aus, folgt nicht aus dem Verhältnis und ist gestrichen. |
| W8-Pareto-Front ([07](../07_architecture_study.md)) | Bei `Q` bestätigt (BB7, BB2, BB0). BB0 und BB1 liegen dort nur 10⁻⁵ auseinander. Bei `Q_param` fehlte BB2 auf der Front. |
| W8-Achsenabbildung | Mit fünf fertigen Kandidaten neu erzeugt und angesehen. Die Legende verdeckt keinen Wert. Eine Zahl wurde von der Bezugslinie gekreuzt, die Beschriftungen haben jetzt einen weißen Hintergrund. |

Registrierte Tests und Hauptaussagen sind nicht betroffen. Ältere Einträge in `STATUS.md` und `decisions.md` bleiben als Protokoll unverändert und enthalten teilweise die alten Werte.
