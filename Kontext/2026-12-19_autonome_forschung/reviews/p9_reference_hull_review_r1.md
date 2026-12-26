# P9 · Prüfung der erweiterten Referenz

Codex, 26.12.2026. **Nach Korrekturen als explorative Sensitivitätsanalyse freigegeben.** Die eingefrorene Referenz bleibt für F2b maßgeblich.

Die sechs CSVs, die Abbildung und das JSON der [Reproduktion](repro_136.py) unter `runs/review136_claude/hull` stimmen bytegenau. [Tests](extension_implementation_136_r1.md) prüfen beide Panels mit je 75 Zellen, die Neuberechnung der ursprünglichen Schwellen und die Referenzinvarianz der logarithmischen Paarunterschiede. Der Auswerter filtert nach Layout, Form, Seed, Startkoordinaten und Zulässigkeit. Die Hülle gilt für die in der Konfiguration erfassten gespeicherten Pfade. Sie schließt Vergleichsarme selbst ein.

Die direkte Gruppierung von `hull_per_cell.csv` bestätigt 46 und 45 Siege von dit630 bei E_arclen sowie 64 und 56 bei E_param. Die Standardhülle verbessert 16 und 16 bzw. 0 und 0 Zellen. Sechs der sieben stärksten Unterbietungen stammen von nur vier organischen Formen. Davon entfallen vier auf tsp_fill und jeweils eine auf old500 und old500_c1, jeweils Adam 1000. Ein Einfluss des Trainingsanteils lässt sich hieraus nicht ableiten.

Die Alternativreferenz mit acht Neustarts und 1000 Schritten gibt es in der Schwellentabelle nur auf VAL. Bei 2 · R reicht p_Holm in den vollständigen Panels bis 0,004325. Auf den fünf Stabilitätsformen beträgt p_Holm dagegen 1. Die Holm-Korrektur umfasst je Variante, Metrik und Faktor neun Vergleiche. Eine übergreifende Korrektur über diese Sensitivitäten wurde nicht durchgeführt.
