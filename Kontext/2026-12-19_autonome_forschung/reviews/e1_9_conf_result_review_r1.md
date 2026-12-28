# E1.9-CONF · Unabhängige Ergebnisprüfung #160

**Urteil am 28.12.2026 nach Korrekturen freigegeben.** Antigravity begann die Prüfung, Codex hat die unterbrochene Arbeit übernommen, den Prüflauf erweitert und die Ergebnisse verifiziert. Claude Code verantwortet Präregistrierung und Auswertung (`ad5d824b9`, Bericht `0c3ef95a1`). Antigravity hatte bei der Implementierungsprüfung Code und Tests ergänzt (`4de33afe2`). Codex war an der E1.9-CONF-Auswertung nicht beteiligt. Geprüft wurden [Bericht 08](../08_rq1_e1_1.md) §§20.5 und 21.4 sowie die Änderungen im [Abschlussbericht](../99_abschlussbericht.md) einschließlich Kurzfassung, §§1, 3, 8 bis 12 und Abbildung.

## Was die Daten belegen

Die vorab festgelegte Aussage über die Erholungsstrecke gilt auf beiden Kerneln. Der Median der gepaarten Differenzen in RMDT90 für `tsp_ucb` gegenüber `dit630@0` beträgt bei RBF **−12,67 [−14,67, −8,00]** und bei AK **−7,33 [−9,00, −5,67]**. Nach Holm ergeben sich p = 0,000121 und 0,00205. Auf jedem Kernel liegt die Tour auf 21 von 25 Dichten vorn. Die Einstufung „hoch“ ist für diese konkrete Gegenüberstellung in 2D ohne Hindernisse gerechtfertigt. Sie beruht auf einer explorativen VAL-Auswahl mit anschließender vorab festgelegter Bestätigung auf neuen Formen derselben Generatoren.

Gegen `dit630+S60` gibt es bei RMDT90 keinen gesicherten Unterschied (−0,33 und −2,00, beide p_Holm = 0,313). Auch H_mean ist nicht bestätigt. Das zeigt weder Gleichwertigkeit noch eine generelle Überlegenheit der Tour. Bei D = 10 hat das Netz mit Sun explorativ Vorteile. Der belegte Nutzen des Priors für RQ2 bleibt davon getrennt.

## Rechenprüfung

- Die [VAL-Richtungen](../e1_9_conf/val_directions.csv) sind seit der Präregistrierung unverändert. Drei gepaarte Seed-Differenzen je Dichte, dann einseitiger Wilcoxon-Test auf den auf zwölf Nachkommastellen gerundeten Dichtewerten ohne Nullen, Median und 95-%-Bootstrap-Intervall aus 10.000 Ziehungen. Holm je Endpunkt über beide Kernel mit 6, 6 und 2 Positionen. Bei `smc` gegen `dit630@0` (RBF, RMDT90) ist der VAL-Median null. Die Position bleibt mit p = 1 enthalten.
- Alle 28 Zeilen der [registrierten Tests](../runs/e1_9_smc_tsp_conf/analysis/smc_tsp_conf/e19_conf_families.csv) stimmen bei Differenzen, Intervallen, p-Werten, Richtungen und Urteilen überein. Für die Tour sind neun Vergleiche bestätigt, zwei nur auf CONF25 signifikant und einer unbestätigt. Für `smc` sind zehn bestätigt, einer nur auf CONF25 signifikant und einer ohne Richtung. Keiner der vier Sun-Vergleiche ist bestätigt.
- Die AK-Mission `conf_ana_poly_complex_900011`, Seed 0, `dit630+S60` endete bei 58,9323. Beobachtet lag r ab 23 bis zum letzten ganzen Horizont 58 über der Schwelle. Primär gilt nicht erholt bis 60. Mit dem beobachteten Wert beträgt die Differenz −1,67 [−2,67, +0,67], p = 0,206 vor Holm. Für H_mean bleibt p = 1 trotz beobachtetem einseitigem p = 0,683. Für H(60) und E_truth(60) bleiben 74 Paare mit 25 Dichten und p = 1 nach Kurzfensterregel.
- Die vier Manifeste stimmen bei den gemeinsamen Code- und Checkpoint-Hashes, den 25 Zieldichte-Hashes, Protokoll und Referenz überein. Für alle 300 neuen Missionen stimmen Start, Messabstand und Rauschen auf den gemeinsamen Indizes mit `dit630@0` überein (maximale Rauschdifferenz 2,2 × 10⁻¹⁶). Kürzeste Strecke 60,235. Laut Logs liegt die GPU-Phase 05:20:09–07:23:27 zwischen W8 und S2 mit 168 bzw. 162 Sekunden Abstand.
- Aus den gespeicherten Hellinger-Verläufen aller **2.100** Missionen (14 Verfahren) stimmen H0 und die Erholungsstrecken für 75, 90 und 95 % exakt. Zusätzlich wurden für **164 Rohmissionen** die GP-Mittel aus den Beobachtungen an 10.004 Horizonten rekonstruiert. Enthalten sind alle 150 RBF-Missionen der Hauptpaarung, alle elf nicht erholten Touren und eine Stichprobe beider Kernel. Größte H-Abweichung 4,06 × 10⁻⁸, keine abweichende RMDT90. Die RBF-Hauptdifferenz und ihr Intervall folgen damit auch direkt aus den NPZ-Dateien.
- E_truth(60) wurde für **599 von 600** Rohpfaden von Tour, `smc`, `gpmi1` und `dit630+S60` berechnet. Die eine zu kurze Bahn wurde nicht extrapoliert. Acht zusätzliche Rohpfade aus E1.6 stimmen bis 3,4 × 10⁻⁷ mit der gespeicherten Auswertung überein. Die unabhängige NumPy-Auswertung nutzt dieselben Formparameter und `pdf_on_grid_fast`. Sie rekonstruiert das Gitter numerisch, ohne JAX zu laden. Bei 304 explorativen Vergleichen sind alle p-Werte gleich, die Faktoren weichen maximal um 5,3 × 10⁻⁷ ab. Die kontrollierten Kennzahlen der 22 Zellen und 22 Raten stimmen bis 6,9 × 10⁻⁷ bzw. 3,6 × 10⁻¹⁵.
- Phasen, Runden, Familien und Ausfälle stimmen als explorative Befunde. Bei gleicher Rundenzahl hat die Tour gegenüber dem rohen Netz weiterhin Vorteile (−2,0 und −1,33 Runden). Bei AK liegt sie gegen `igreedy` und `gpmi1` jeweils auf 2/6 GMMs und 7/7 Polygonen vorn. Die Zellen sind klein. Die Konfidenzgrenzen der RMRT90 schwanken bei geänderter Reihenfolge der Dichten im Bootstrap um bis zu wenige Hundertstel Runden. Für die Berichtswerte ist die Reihenfolge im Ergänzungsskript maßgeblich.

## Korrekturen in den Berichten

1. Die drei dokumentierten Zeitfenster schließen 124 Missionen aus der Zeitbetrachtung aus (RBF Tour 52, `smc` 53, AK 9 und 10). Die übrigen Endpunkte nutzen das gesamte Panel. Die Tabelle verwendet den Median der Missionsmediane. Die Raten-CSV enthält alle Runden, auch bei `n_clean=75`. Für die RBF-Tour ergeben sich 0,350 s in der Tabelle, 0,365 s für alle Einzelrunden und 0,359 s für die bereinigten Einzelrunden. Die Vergleiche sind deskriptiv.
2. Kurzfensterregel und beobachtete p-Werte sind getrennt. Rundungen und die Deutung der Phasenrangliste wurden präzisiert. Bei D = 60 liegt für RBF `gpmi1` gegen die Tour das unkorrigierte p bei 0,048, das Medianintervall enthält null.
3. Die Fußnote zur geometrischen Seed-Mittelung gilt für die markierten CONF25-Werte. Die arithmetischen Gegenwerte sind ergänzt. Die niedrigste RBF-Energie der gezeigten Verfahren hat die Tour. Die übrigen Tabellenzeilen ändern sich um höchstens 2,5 %. Außerhalb dieser Tabelle erreicht die Abweichung bei AK `gpmi1` 9,8 %.
4. `mission_baselines.tsp_path_fn` und `tsp_tour.fill_tour` optimieren die Reihenfolge der Punkte und ergänzen bei Bedarf weitere Maxima. Zwölf ist ein Startwert. Die Aussagen zur fehlenden Optimierung, zum Einfluss der Rundenlänge und zu einem Vergleich bei gleicher Rechenzeit wurden eingegrenzt.

## Reproduktion

Im Repository-Stamm, ein CPU-Thread, ohne Schreibzugriff auf Laufdaten. Alle drei Prüfungen endeten mit Exit 0. Die Linkprüfung fand keine fehlenden Ziele unter 131 Links, 52 Skripten und 42 Ausgabepfaden. Die Abbildung wurde visuell geprüft. Wegen des laufenden GPU-Jobs wurde die PyTorch-Testsuite nicht erneut gestartet. Das [Implementierungsreview](e1_9_conf_implementation_r1.md) gilt für den unveränderten Analysecode.

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
$r='Kontext/2026-12-19_autonome_forschung/reviews'
.venv/Scripts/python.exe -u "$r/verify_e19_conf_nonauthor.py"
.venv/Scripts/python.exe "$r/e1_9_conf_supplement.py"
.venv/Scripts/python.exe "$r/check_144_report.py"
```
