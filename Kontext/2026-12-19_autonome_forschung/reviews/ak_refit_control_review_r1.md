# P6 · Prüfung der AK-Neuanpassung (#102)

**Codex, 23.12.2026 · Urteil nach Korrekturen freigegeben.** Claude Code hat #95 implementiert und ausgewertet.
Geprüft wurden 99468cb29 und cb78680a9 gegen Plan P6/R1-m1 und die Festlegung vom 22.12. um 17:20 Uhr.
Die fünf Hashwerte im Manifest stimmen. Laut Nachtrag entstand die Festlegung gegen 17:08 Uhr.
Der Lauf begann um 17:14 Uhr und der erste Commit folgte um 17:18 Uhr. Git allein belegt die Reihenfolge der Festlegung und des Starts daher nicht.

## Unabhängige Nachrechnung

- Alle 45 Schlüssel aus drei Formen, fünf Verfahren und drei Seeds liegen genau einmal mit D = 1 bis 60 vor.
  Der Abgleich mit den NPZ-Dateien bestätigte die Zuordnung aller Messungen zu den Runden, die 583 Rundenenden
  und den zuletzt verfügbaren Fit an allen Horizonten. Alle 2 700 kausalen H-Werte stimmen exakt mit E1.1 überein.
  Die 16 Gruppenzeilen einschließlich der vorzeichenbehafteten Differenz ließen sich aus den beiden H-Spalten
  und der eingefrorenen AK-Referenz reproduzieren. Median 0,60217 %, 90-%-Quantil 3,1314 %, Maximum 80,45 %.
  Die Grenze von 5 % gilt für den gepoolten Median. Die Messwerte innerhalb einer Mission sind abhängig.
- `AKBelief.observe` führt 200 Adam-Schritte auf allen bis dahin vorliegenden Beobachtungen aus. Der Hauptpfad
  beginnt bei `ak_rinit`. Das Laden der gespeicherten Gewichte nach jeder Runde lässt Adam-Parameterreferenzen
  und Momente intakt. Die Kopie für D enthält auch den Optimierer. Sie erhält ausschließlich die fehlenden
  Messungen bis D mit der Sensor-Toleranz 10⁻⁹. An einem abgeschlossenen Rundenende entfällt ein zweites Training.
  An zwölf Zwischenhorizonten ohne neue Messung trainiert die Kopie nochmals auf dem bisherigen Präfix, wie für
  einen zusätzlichen Fit bei D vorgesehen. Maximales |ΔH| / (H₀ − H_ref) an Rundenenden 1,57·10⁻⁹.
- Separate CPU-Rechnung ohne `refit_beliefs`, `replay_belief` oder `belief_row` für digit_5, Seed 0,
  dit630@0, D = 12. Direkt in `AKBelief` die Messpräfixe nach Strecke aufgeteilt, nach 63 und 127 Punkten
  die gespeicherten Gewichte eingesetzt und bis Punkt 153 fortgeführt. Adam-Zähler 200, 400, 600.
  Gegenprobe mit `GPBelief.observe` und dem eingefrorenen zweiten Fit. H aus der euklidischen Distanz
  der Wurzeln der geklippten, normierten und mit 0,001 Gleichverteilung gemischten Dichten dividiert durch √2.
  Kausal 0,306681713865633 und neu angepasst 0,313164410546861, jeweils weniger als 10⁻¹⁴ vom Export entfernt.

## Befunde und Folgen

1. **Wichtig, frühe Rangfolge.** Vor dem ersten Fit 189 Werte mit Median 7,48 %. Dazu gehören alle neun
   Kontrollfahrten von `lawn` bei D = 5 (Median 8,60 %, alle Methoden 2,38 %). Die erste Runde endet auf
   ganz VAL für `lawn` zwischen 5,177 und 6,130. Daher keine Interpretation des ersten Platzes bei D = 5.
   Die Einschränkung hängt vom Rundenende ab und gilt sinngemäß für E1.6. CONF25 wurde hier nicht gemessen.
2. **Klein, Zensierung.** Der letzte Wert unter 0,90 bestimmt den Beginn der anhaltenden Erholung.
   28 Paare erreichen sie in beiden Auswertungen, 16 in keiner. Ein Ereignis bei D = 54 fällt weg.
   Die Differenz von sechs betrifft die begrenzte Zeit. Bei beobachteter Erholung auf beiden Seiten
   beträgt die größte Verschiebung fünf. Die zehn nachträglichen Paarvergleiche (je neun Paare)
   behalten ihr Vorzeichen und ändern sich um maximal eine Einheit. Die RMDT sinkt von 47,67 auf 47,27.
3. **Klein, Vollständigkeit.** Die Mengenprüfung in `cmd_summarize` allein erkennt doppelte Schlüssel
   oder fehlende Zwischenhorizonte nicht. Der neue Test prüft deshalb zusätzlich die eingefrorenen
   Exporte auf das vollständige Raster, beide Ereignisse und Zeiten und den P6-Entscheid. Er gibt alle
   60 Horizontmediane und die zehn Paardifferenzen mit `-s` aus. Die Rohdaten und der Quellcode des
   eingefrorenen Laufs blieben unverändert.

Sechs CPU-Tests bestanden. Der erste Aufruf scheiterte beim Anlegen des pytest-Tempordners.
Wiederholung mit neuem lokalen Ordner, vom Repository-Stamm aus

```powershell
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -q --basetemp "Kontext/2026-12-19_autonome_forschung/runs/tmp102_$([guid]::NewGuid().ToString('N').Substring(0,8))" thesis_architecture/research_2026_12/tests/test_ak_refit_control.py
```

Zur Wiederholung für `--basetemp` immer einen neuen leeren Pfad wählen.
