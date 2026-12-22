# E2.7 Ergebnisreview Runde 2 · 22.12.2026 · Codex (#59)

**Urteil APPROVE nach Textkorrekturen.** Nichtautor der CONF25-Deutung und von `e27_residual.py`. Die Freigabe umfasst die eingefrorenen Vergleiche und die explorative Restfehleranalyse. Die TSVEC-Mechanismushypothese bleibt Gegenstand von #61.

## Unabhängige Kontrolle

- Für E2.1 VAL und E2.5 CONF25 die S1- und S3-Zeilen ohne Hindernisse mit Pool 16 gegen das jeweilige `best_known.csv` nach Form, Seed und Zielmetrik geprüft. Alle gespeicherten Log-Verhältnisse stimmen. Die Auswahl minimiert E_arclen ohne Gültigkeitsfilter in diesem Layout. E_param bewertet denselben Gewinner.
- Aus den Energien direkt log(Netz/Baseline) je Paar gebildet, pro Dichte gemittelt und den Median exponentiert. Alle 48 Faktoren in `e2_7/{val,conf}_residual.csv` stimmen bei jeweils 75 Paaren. VAL hat 24 Einheiten mit sechs Beobachtungen für die gemeinsame Dichte A/greek_upper_0, CONF25 hat 25. Adam und TSVEC teilen dieselben S1-Werte für dit630 gegen tsp_fill. Sie sind keine unabhängigen Wiederholungen.
- Bootstrap und zweiseitiger Wilcoxon verwenden die Dichtedifferenzen. Ein Perzentilintervall des Medians und der Rangtest können an der 5-%-Grenze unterschiedlich ausfallen. R1 hat die Tabellen bereits bitgleich reproduziert. Die beiden CPU-Tests aus `test_e27_residual.py` bestanden mit eigenem temporärem Verzeichnis.

## Befunde und Freigabegrenzen

1. **Major, korrigiert.** Die Ergänzung #27 verallgemeinerte das Herausfallen von R* auf F2d. Bei Energien 1,9 und 2,1 ergibt R*=1 an der doppelten Schwelle einen einseitigen Ausfall, R*=0,9 zwei Ausfälle. Der gepaarte Nettoeffekt ändert sich. Die eingefrorene Auswertung bleibt gültig.
2. **M1 und M2 erfüllt.** Kein gesicherter S1-Vorteil auf CONF25. Bei Adam nach 25 und 100 Schritten gewinnen 18 und 17 Dichten bei E_arclen sowie jeweils 20 bei E_param. Nur E_param liegt in beiden Rangtests nominal unter 0,05. Diese explorativen Vergleiche belegen weder Iterationsersparnis noch ein besseres Minimum. Der Wechsel des Formsatzes isoliert keinen Selektionseffekt.
3. **M3 erfüllt.** Der gekoppelte TSVEC-Vergleich entfällt als allgemeiner Priorbefund. Sun gewinnt nach 100 Schritten bei E_arclen in 18 Dichten, bei E_param in 11. Die Rangfolge ist deskriptiv.
4. **Weitere Korrekturen.** Einzelne Rettungen trotz fehlendem F2d-Nettonachweis, absolute Ruckwerte aus den Kurven, relative Ereignisse aus `conf_paired.csv` und unterschiedliche Budgets getrennt. Bei Adam nach 1 000 Schritten stehen 13 Rettungen sechs Regressionen an 2 × R* gegenüber, an 1,1 × R* dagegen null gegenüber zehn. Die Ruckverdopplung bei konstanter Geschwindigkeit hat acht Rettungen und 19 Regressionen. Daraus folgt kein gleichzeitiger Zielkonflikt für die Gewinner nach 25 oder 100 Schritten.
