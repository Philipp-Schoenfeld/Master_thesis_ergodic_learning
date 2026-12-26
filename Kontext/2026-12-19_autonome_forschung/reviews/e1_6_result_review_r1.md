# E1.6 · Nichtautorprüfung #120 / #136

Codex, 26.12.2026 · Stand 6e21d4c24 und lokaler Datenbestand. **Teilurteil zur Statistik positiv. Gesamtprüfung offen.** Die 60 Median- und Holm-Ergebnisse stimmen. Eine Reproduktion der Konfidenzintervalle, Informationsmaße und Abbildungen steht aus.

## Daten und Zensierung

`tests/test_review_136.py::test_conf25_medians_holm_and_missing_target` verknüpft die 1.200 eindeutigen Missionen mit `stats_truth/e_truth.csv` und `stats_info/mission_recovery.csv`. Alle haben mindestens zwölf Runden. Genau die drei AK-Läufe von `old500@0` auf `conf_ana_poly_complex_900011` erreichen D = 60 nicht (55,89 / 56,86 / 58,81). RMDT90 berücksichtigt nicht erholte Missionen mit 60. Für E(60) fehlt diese Dichte vollständig. Keine Extrapolation.

Der CLI-Standard `stop` bleibt in `analyze_e1_truth_conf.py` erhalten. Die nachträgliche Option `p1` hält alle zwölf Plätze der Familie und setzt die drei betroffenen Tests auf p = 1. Die beobachteten Mediane basieren dort auf 72 Paaren und 24 Dichten. Bei allen 24 negativen Differenzen ergibt ein zusätzlicher positiver Maximalrang 25 exakt p = 0,0000269413 (eigene Summation über die Rangverteilung). Diese Sensitivität ersetzt den konservativen Test nicht.

## Unabhängiger Abgleich

Eigene Berechnung der gepaarten Differenzen je Start und ihres Mittels je Dichte, dann Median. Für die gegebenen VAL-Richtungen wurden auch die einseitigen p-Werte nachgerechnet. Die unabhängige Implementierung entfernt Nullen und verwendet mittlere Ränge bei Bindungen, die exakte Verteilung bei ungebundenen Rängen oder höchstens 13 nichtnull Differenzen und sonst die bindungskorrigierte Normalapproximation. Bei RMRT werden die Dichtemittel auf zwölf Stellen gerundet. Holm wurde je Familie separat rekonstruiert. Bei α = 0,05 ergeben sich folgende Ablehnungen auf CONF25.

| Familie | Anzahl | Einordnung |
|---|---:|---|
| F1 gerichtet | 4/10 | Zwei auch auf VAL, `dit630+A25` gegen `igreedy` um +3,67 (RBF) und +10,33 (AK) schlechter. Zwei AK-Vergleiche mit `lawn` nur auf CONF25. |
| F1-raw | 4/4 | Größtes korrigiertes p = 0,000349. |
| E1e RMDT90 / log E(60) | 10/12 und 9/12 | Die drei p = 1 betreffen nur log E. |
| E1f R1 / R2 | 2/10 und 10/12 | In R2 ein Treffer nur auf CONF25. |

Ein CONF25-Treffer allein belegt keine Replikation. Die H_ref-Mediane betragen 0,11687 (AK) und 0,15952 (RBF), mit jeweils vier gesättigten Referenzen. Bei AK ist vor dem ersten Fit die Interpretation an D = 5/6 eingeschränkt. Ein Intervall über null für Belief-Änderung belegt keine Unabhängigkeit. §9.3 wurde korrigiert, weil K1 die Strecke und K2 auf AK die Neuplanungszahl nur teilweise kontrolliert.

## Noch ausstehend

Im nächsten messfreien CPU-Fenster `test_e1_truth_conf.py` und `test_e1_info_conf.py` ausführen. `report_e16.py` (Standardausgabe), `analyze_directional.py`, `analyze_e1_truth_conf.py`, `analyze_e1_info.py` und `analyze_e1_info_conf.py` nach Bericht 08 in frischen Verzeichnissen reproduzieren. Testlauf und Grenzen der bisherigen Prüfung siehe [Prüfprotokoll](extension_implementation_136_r1.md).
