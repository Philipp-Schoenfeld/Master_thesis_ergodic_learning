# E2.3 und E2.6 · Unabhängige Implementierungsprüfung #92 / #103

Codex, 22.12.2026, zum Entwurf von Claude Code in `9da728f59` und zur Warteschlange in
`042fc1023`. Maßstab ist die [Festlegung vom 22.12. um 14:17 Uhr](../decisions.md).

**Urteil nach Korrekturen** · E2.6 und E2.3 sind für die geplanten Läufe freigegeben.
Die Freigabe betrifft die Implementierung. E1.6 und W6 V2 müssen vorher abgeschlossen sein.
Der Speichertest mit N = 64 und 100 ODE-Schritten auf der freien GPU steht noch aus.
Für die Ergebnisse einschließlich der Fallabbildungen ist eine eigene Prüfung erforderlich.

## Befunde und Korrekturen

1. **Schwerwiegend, Vollständigkeit.** Ein gemeinsamer Ausfall etwa einer Form in beiden Armen
   blieb bei gleicher Zellenzahl laut Status und gleichen Schlüsselmengen unsichtbar.
   Die Schnittmenge im Poolvergleich hätte auch fehlende Paare überdeckt. Die CLI prüft nun
   das vollständige Raster vor jeder Auswertung. Erwartet werden 6 750 Kurvenzeilen für E2.6,
   27 216 für Stress und 22 800 für Hindernisse einschließlich der Zwischenstufen. Geprüft
   werden auch gleiche Startkoordinaten je Form, Seed und Layout, Solverparameter,
   endliche positive Energien, Ziel- und Referenzzuordnung, Code- und Checkpointabgleich
   zwischen den Teilläufen. Die reduzierten CPU-Proben sind als Hauptergebnisse ausgeschlossen.
2. **Schwerwiegend, Grenzfall F-STEP.** Bei 0,011 gegen 0,010 kann die Subtraktion der Logarithmen
   eine Differenz rund 1,7·10⁻¹⁶ unter der Grenze ergeben. Eine ganze Serie solcher Gleichstände
   könnte fälschlich als Erfolg gelten. Die Rangprüfung rundet die zentrierten Differenzen auf
   zwölf Nachkommastellen, die Poolregel die obere Faktorgrenze ebenso. Die berichteten
   Effektgrößen und Intervalle bleiben ungerundet. Ein Test prüft p = 1 bei durchgängigem Gleichstand.
3. **Schwerwiegend, Start und Wiederaufnahme.** Bisher genügte ein beliebiger Exitmarker von
   E1.6. Nun verlangt die Kette Exit 0 oder im Fall des reinen Analysefehlers 4 die nachgeholte
   letzte Tabelle. Sie prüft zusätzlich die letzte Ausgabe der Vorgängerstufe (V2, Schritte, Stress).
   Ein fehlendes Ausgabeartefakt, insbesondere `best_known.csv` nach dem Schreiben von
   `status.json`, gilt nicht als abgeschlossen. Die Kette setzt mit dem bestehenden Manifest
   fort. Die Sperrdatei wird exklusiv angelegt, bei Konkurrenz oder Lesefehler freigegeben und
   nach zufälliger Pause erneut versucht. Ein Fehler der Prozessabfrage stoppt den Aufruf.
   Das ersetzt die Prüfung von Prozessen, GPU und wartenden Anforderungen vor dem Start nicht.
4. **Ergänzung, gemessene Zeiten.** Die Kette erzeugte Zeitdaten, wertete sie aber nicht aus.
   Die Auswertung trennt nun die fünf Schrittzahlen, prüft 1 800 Messungen und bildet pro
   Schrittzahl, Netz, N und Budget erst den Median der drei Wiederholungen und dann den Median
   der zehn Formen. Die Erzeugung in `time_end_to_end.py` wärmt jeden Fall auf und misst
   die vollständige Planung einschließlich Auswahl, ohne Modellladen. Die Messung gilt
   nur für N = 1 und 16. Eine Laufzeit für N = 64 kann daraus nicht abgeleitet werden.

## Methodisches Urteil

| Prüfung | Urteil und Grenzen |
|---|---|
| F-STEP | Freigegeben. log E(16) − log E(100), N = 16, Adam 25, drei Starts je Form. Mittel innerhalb der 24 Dichten einschließlich Zusammenlegung von A und greek_upper_0. Einseitiger Wilcoxon gegen log 1,10 mit Alternative kleiner, Holm über drei Netze. Nichtverwerfen belegt keine Unterlegenheit. |
| Poolregel | Freigegeben. Bei 16 ODE-Schritten nur Seed 0 gemeinsam. Kleinster Pool unter 64 mit oberer 95-%-Grenze ≤ 1,10 für alle drei Netze. S1 und Adam 25 separat ausweisen. Das ist eine Orientierung, kein simultaner Äquivalenznachweis. Nach Adam ändert sich auch die Schwarmkopplung mit N. |
| F-OOD | Freigegeben. Alle 126 Namen gegen `stress_shapes.build(6)` verglichen. Drei Stufen je Familie und Instanz ergeben 42 Einheiten. Das zweite Intervall zieht sieben ganze Familien mit Zurücklegen. Bei nur sieben Gruppen bleibt es eine Sensitivität. Die Stufen teilen nicht in jeder Familie ein Gerüst. Der gemeinsame Zufallsstart kann vom Konstruktionszentrum der Familie `far` abweichen. |
| F-OBS | Freigegeben. S2 bei N = 1 und S3 nach Adam 100 bei N = 16, je vier Layouts. +1 begünstigt das Netz, −1 die Baseline, 0 bedeutet Gleichstand oder beide unzulässig. Mittel pro Dichte vor dem Test, Energiefaktor nur bei beidseitiger Zulässigkeit. Die Zulässigkeitsraten in den Tabellen sind deskriptive Zellanteile. |
| Referenzen | Freigegeben. Bei Stress und Hindernissen acht getrennte 16er-Pools mit je 1 000 Adam-Schritten und eigener Gewichtung pro Metrik. R* fällt aus den gepaarten Logdifferenzen heraus und kommt im Gewinn-Score nicht vor. Auch bei fehlendem zulässigem R* bleibt das Paar erhalten. Die absoluten Abstände sind mit der längeren VAL-Referenz nur eingeschränkt vergleichbar. |
| Vergleichsarme | Freigegeben für den angegebenen Umfang. Je sechs Holm-Tests für F-OOD und F-OBS, je drei Netze gegen tsp_fill an zwei Endpunkten. selfsup, Strahlen und TSVEC mit β = 100 und festem Kernel sind explorativ. N = 1 hat keine Kopplung zwischen Kandidaten. Der Verzicht auf rw und lawn spart Rechenzeit, erlaubt aber keine Aussage über deren Robustheit. Ein Start je Form begrenzt die Verallgemeinerung. |
| Hindernisse | Alle Arme erhalten dieselbe nachträgliche Freiräumung ohne Hindernisführung bei der Erzeugung. Geprüft werden Kreis- und Wanddurchquerungen, Gebiet und Start. Der Korrekturweg bei S2 bezieht sich auf den gleich indizierten S1-Kandidaten. S3 misst die Änderung seit S2. Freiräumzeit und Gradientenaufrufe gehören zur gesamten S2-Zelle. |

## Nachweise

- CPU mit `CUDA_VISIBLE_DEVICES=-1` und `PYTORCH_NVML_BASED_CUDA_CHECK=1`. Für pytest ein neuer
  Ordner unter `runs/` per `--basetemp`, da der Standardordner unter Windows nicht lesbar war.
- `runs/logs/e2_3_6_chain.ps1 -Stage <steps|ood|obs> -DryRun` für alle drei Stufen.
  Alle 13 ausgegebenen Runner-Aufrufe durch den tatsächlichen Parser geprüft. Kein Solverstart.
  Die isolierten Prüfungen bestanden für neun Startszenarien, drei Statusfälle und die drei
  Warteschlangenszenarien aus `chain_queue_check_91.ps1` (frei, Konkurrenz, Lesefehler).
- Die Kette meldet 2 bei nicht erfüllter Vorbedingung, 3 bei unvollständiger Berechnung,
  4 bei Analysefehler und 0 bei Erfolg. Bei 4 nur die Analyse mit neuem Zielordner nachholen.
  Nach einem fehlgeschlagenen Lauf zuerst Ursache und vorhandene Zellen prüfen.
- Die bestehenden CPU-Proben aller vier Layouts und der beiden Stressformen dienen der
  technischen Prüfung der Fallabbildungen. Die Zahlen der Proben sind keine Befunde zu RQ2.
- 21 Tests bestanden, eine Warnung des Dash-Plugins. Beide Bildproben mit `--smoke`
  erzeugten je eine PNG-Datei und die zugehörige CSV in einem neuen Ordner.

```powershell
$s = 'thesis_architecture/research_2026_12'
$r = 'Kontext/2026-12-19_autonome_forschung/runs'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'
$base = "$r/review103_$([guid]::NewGuid().ToString('N').Substring(0,8))"
.venv/Scripts/python.exe -m pytest "$s/tests/test_e2_ext.py" "$s/tests/test_e23_cases.py" -q -p no:cacheprovider --basetemp "$base"
.venv/Scripts/python.exe "$s/plot_e23_cases.py" obs --runs e2_3_narrow_gate_smoke_cpu e2_3_diagonal_barrier_smoke_cpu e2_3_u_trap_smoke_cpu e2_3_dice6_smoke_cpu --out "$base/obs" --smoke
.venv/Scripts/python.exe "$s/plot_e23_cases.py" ood --runs e2_3_stress_smoke_cpu --out "$base/ood" --smoke
```

## Für #98 nach den Hauptläufen

Die drei Analysebefehle gibt die Kette mit `-DryRun` aus. Zusätzlich für die Abbildungen
aus dem Projektstamm in einer CPU-Sitzung ausführen. Die Ausgabeordner müssen neu sein.

```powershell
$s = 'thesis_architecture/research_2026_12'
$out = 'Kontext/2026-12-19_autonome_forschung/e2_main'
.venv/Scripts/python.exe "$s/plot_e23_cases.py" ood --runs e2_3_stress --out "$out/ood_stress/cases"
.venv/Scripts/python.exe "$s/plot_e23_cases.py" obs --runs e2_3_narrow_gate e2_3_diagonal_barrier e2_3_u_trap e2_3_dice6 --out "$out/obstacles_val/cases"
```
