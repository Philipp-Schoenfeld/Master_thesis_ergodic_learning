# E1.1f · Ergebnisprüfung #109

23.12.2026 · Codex als Nichtautor von #108 · Regeln aus `13b6a83c7`, Auswertung aus `326300c36`

**Urteil nach Korrekturen · freigegeben für VAL als sekundäre, explorative Analyse.** Keine neue Mission. Die Freigabe umfasst [Bericht 08, §12](../08_rq1_e1_1.md) und die Ergänzungen in [Bericht 99](../99_abschlussbericht.md), Abschnitte 1, 3.1, 3.3, 3.5, 3.7, 8 und 9. CONF25 steht noch aus. Die Ergebnisse an beobachteten Rundenenden benötigen keine Annahme über den AK-Fit zwischen den Runden.

## Befunde

1. **Wesentlich, Deutung.** Zwölf Runden geben allen Verfahren gleich viele Gelegenheiten zur Planung. Pro gefahrener Strecke können die Netze weiterhin öfter neu planen. Die Messorte und die Zahl der Beobachtungen unterscheiden sich ebenfalls. Das Urteil, häufigeres Neuplanen allein sei als Erklärung ausgeschlossen, wurde gestrichen. Die Befunde nach Runden und nach Strecke sind zwei Auswertungen derselben Missionen. Sie liefern keine unabhängige Bestätigung.
2. **Wesentlich, Vollständigkeit.** Das ursprüngliche Skript gab nur Phasenraten aus und übernahm keine Budgettreue für die ersten zwölf Runden. Die vorgefundene, unvollständige Überarbeitung ergänzt Einzelraten und berechnet die 95-%-Regel wie der Runner inklusive Anfahrt von lawn. Die geprüfte Fassung verlangt zusätzlich das vollständige Panel einschließlich aller drei Seeds und beider Kernel. Eine fehlende Methode darf die Holm-Familie nicht still verkleinern. Die Zahl der Bootstrap-Ziehungen beträgt jetzt auch in den deskriptiven Tabellen 10 000 (vorher 2 000).
3. **Statistik, geringe Auswirkung.** Die Mittelung der sechs Läufe für A und greek_upper_0 kann gleich große Beträge in der letzten Binärstelle trennen. Drei R2-Tests bekamen dadurch andere Ränge. Nur für den Rangtest werden die Differenzen auf zwölf Dezimalstellen gerundet. Die Gegenrechnung mit ganzzahligen Sechsteln bestätigt die Korrektur. Alle 28 Entscheidungen bei 5 % bleiben gleich. Die nicht adjustierten 95-%-Bootstrap-Intervalle betreffen den Median bzw. Mittelwert, die Wilcoxon-Tests die vorzeichenbehafteten Ränge. Bei old500@0 gegen lawn mit AK berührt das Medianintervall die Null trotz p_Holm = 0,04673.
4. **Messung und Benennung.** `t_belief` reicht in `sample_annealed_mission.py` von der Pfadwahl bis nach `belief.observe`. Es enthält Pfadaufbereitung und simulierte Messung. Die separate Dauer des Kernel-Fits lässt sich daraus nicht ablesen. Die Zeiten in §12.5 beziehen sich jetzt auf den direkt aggregierten Abschnitt. Die Korrelationen sind deskriptiv und zeitgleich. Größere Belief-Änderung ist für die Vorzeichenkonvention positiv orientiert, ohne dass sie an sich eine Verbesserung wäre. Auf CONF25 bleibt R1 bei zehn Tests, nur R2 schrumpft auf zwölf.

| R2-Vergleich | p_Holm vorher | p_Holm geprüft |
|---|---:|---:|
| RBF old500@0 gegen lawn | 0,001563 | 0,001550 |
| RBF old500@0 gegen lin+A100 | 0,002148 | 0,002144 |
| AK dit630@0 gegen lin+A100 | 0,004237 | 0,004864 |

## Gegenrechnung

- Die im Arbeitsverzeichnis vorgefundene Reproduktion `runs/review109_repro/` stimmt bei allen sechs CSVs bytegenau mit `runs/e1_1_main_val/analysis/stats_info/` überein. Für die [geprüfte Neuberechnung](../e1_1f_reviewed/) wurde ein eigener Ausgabeordner verwendet. Die alten Laufdaten blieben unverändert.
- Der unabhängige Prüfer `check_e1_info_109.py` liest aus `rounds_info.csv` die Hellinger-Werte. Er vergleicht sie direkt mit H₀ − Schwelle × (H₀ − H_ref) und bestimmt das letzte Unterschreiten der geforderten Erholung. Geprüft sind alle 2 100 Zeitreihen, die Schwellen 0,75, 0,90 und 0,95, Ersttreffer, die Horizonte 6, 8, 10 und 12 sowie das Halten bis zum letzten beobachteten Rundenende. Wer bis 12 nicht erholt ist, zählt mit 12. Erstmalig anhaltend in Runde 12 erholte Missionen zählen ebenfalls mit 12, aber als Ereignis.
- Alle 28 RMRT90-Mittel und 28 Kontraste wurden aus den gepaarten Verläufen nachgerechnet. Je Form zählen drei Seeds, die beiden identischen Dichten werden zu einer Einheit zusammengefasst. Beispiel AK igreedy mit 75 von 75 Ereignissen und 6,5903 Runden [5,8748 bis 7,3542]. AK dit630+A25 minus igreedy ergibt im Median +2,3333 Runden [1,0000 bis 3,3333], p_Holm = 0,000804. R1 enthält zwei, R2 vierzehn signifikante Vergleiche. Bei RBF erreicht keines der drei rohen überwachten Netze gegenüber igreedy Signifikanz. Das belegt keine Gleichwertigkeit.
- Der Prüfer berechnet die Raten für Gewinn, Belief-Änderung und Hellinger-Rückgang aus Summen innerhalb jeder Mission. Er vergleicht Einzelrunden und Phasen je Strecke und Planungssekunde einschließlich Zahl der unbelasteten Missionen und Dichten. AK igreedy in den ersten drei Runden ergibt 16,7221 Nats pro Längeneinheit. Bei den Zeitaussagen bleiben nur 38–40 Läufe je Verfahren aus 14–15 Dichten mit RBF und 65–69 aus 24 Dichten mit AK.
- Für A, Seed 0, AK igreedy bestätigt eine direkte Log-Determinante von I + K/0,05² die zwölf Zuwächse, jeweils für alte und neue Orte unter demselben aktuellen Kernel. Die Summe beträgt 436,4062 Nats, der Gesamtgewinn unter dem letzten Kernel 364,8834 Nats. Nur für den festen RBF-Kernel ist Gleichheit gefordert. Die größte relative Abweichung ist dort 1,50 × 10⁻¹⁴. Die Rangkorrelation vergleicht H mit Varianz und KL-Fehler direkt, mit Gesamtgewinn und kumulierter Belief-Änderung nach Vorzeichenwechsel. Das Weglassen von selfsup und Random Walk bleibt nachträglich.

## Reproduktion ab Projektwurzel

Die beiden letzten Befehle verwenden einen neuen gemeinsamen Ordner. Der Prüfer liest ohne Argument die abgelegten geprüften Tabellen.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$r = 'thesis_architecture/research_2026_12'
$out = "Kontext/2026-12-19_autonome_forschung/review109_$([guid]::NewGuid().ToString('N'))"
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -q "$r/tests/test_e1_info.py" "$r/tests/test_e1_stats.py" "$r/tests/test_e1_rounds.py" --basetemp="${out}_tests"
.venv/Scripts/python.exe "$r/analyze_e1_info.py" --run e1_1_main_val --out $out
.venv/Scripts/python.exe "$r/check_e1_info_109.py" --out $out
```

31 CPU-Tests bestanden. Die Regressionstests decken insbesondere Rangbindungen, fehlende Methoden oder Seeds, Zeitfilter, die Anfahrt des Lawnmowers und die Familiengrößen auf CONF25 ab.
