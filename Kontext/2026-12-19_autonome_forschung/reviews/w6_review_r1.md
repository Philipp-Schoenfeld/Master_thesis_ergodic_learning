# W6 · Unabhängige Prüfung #77

22.12.2026 · Codex als Nichtautor von #71, Stand 936f25799 einschließlich der [Vorprüfung](w6_precheck_77.md). Nur CPU. Die [Entscheidungen](../decisions.md) vom 22.12. zu #71 bilden den Maßstab.

| Gegenstand | Urteil |
|---|---|
| V1-Ergebnis | **Freigegeben nach Textkorrekturen.** V1a bestanden, V1b gescheitert, V1 insgesamt für keines der drei Netze angenommen. |
| V2-Implementierung | **Freigegeben nach Korrekturen.** Für die Entscheidung auf CONF25 zählt `accept_v2` in den V2b-Zeilen. |
| V3-Implementierung | **Freigegeben nach Korrekturen.** Pro Endpunkt vier Holm-Tests. Der Mittelwert entscheidet über die 10-%-Grenze. |

Die Freigabe betrifft die vorbereiteten W6-Läufe nach E1.6. Sie ersetzt weder das Ergebnisreview zu #78 noch das eigene E1.4/E1.5-Review #80. Kein GPU-Lauf gestartet.

## V1

Die drei Befehle in [11](../11_w6_varianten.md) lieferten vor und nach den Änderungen unter `runs/review77_codex/` bzw. `verified/` alle fünf CSVs bytegleich. Zusätzlich direkt aus beiden `curves.csv` und E2.2T `timing.csv` ohne Projektstatistik nachgerechnet. Für alle zwölf Primärzeilen stimmen Faktoren, K′, obere Messpunkte, einseitige p-Werte und Holm. Überprüft wurden identische Startkoordinaten, 75 Paare, Mittel der Logverhältnisse pro Dichte (A zusammen mit greek_upper_0), 24/25 Einheiten, je drei Netze pro Familie und Panel. Der einseitige Vorzeichenrangtest verwendet log(0,8) bzw. log(1,05) als Verschiebung. Eine reine Medianinterpretation setzt symmetrische Differenzen voraus.

**Wesentlicher Befund zur Lesart.** Gemessen sind die Zeiten bei 0/25/100/500, je drei Wiederholungen und zehn VAL-Formen. Die Reihenfolge der Mediane ist Wiederholungen, dann Formen. Die Interpolation ergibt 93,52/356,44/350,49 Schritte für dit630/unet630/old500. Der Vergleich mit 100/500/500 gibt dem Einzelkandidaten 3,5/32/36 % mehr Zeit. Bei Abrundung bleiben beide U-Net-Effekte erhalten, dit630 bleibt offen. Der alte Kurztext verallgemeinerte den oberen Messpunkt. E_param gehört zum selben nach E_arclen ausgesuchten Gewinner. Bei old500 liegt die obere KI-Grenze ungerundet bei 0,998, p zweiseitig bei 0,067, am unteren Messpunkt umfasst das Intervall 1. Der explizite Hinweis auf Rundung, explorative Tests, Randverletzungen bei S1 und Kopplung bei S3 steht jetzt in 11, die Kurzfassung in 99.

## V2 und V3

- **Sampler geprüft.** Gleiche Teilchen und gleicher Seed vor der Erzeugung des latenten Rauschens wie in `run_prior_quality.generate`. CFG 1 lässt den Nullzweig aus. old500 behält CP0 bis zur Projektion, die beiden Inpainting-Modelle setzen ihn in jedem Schritt. Die Cache-Kontrolle reproduziert die Originalkurven im CPU-Test bis zur Toleranz 0,0002. Der Manifestwert cfg=2 ist die Standardeinstellung des Basisrunners. Für die Varianten gelten Methodensuffix, gehashter Wrapper, Sampler und die dem jeweiligen Netz zugeordneten Checkpoint-Hashes. CFG 2 mit Cache wertet die Zweige nacheinander aus. Ein Unterschied zum Original isoliert den Cache daher nicht vollständig.
- **V2 korrigiert.** Zuvor konnte das ausgewiesene Testurteil als Annahme trotz zu hoher Laufzeit gelesen werden. Jetzt verbindet `accept_v2` den einseitigen Holm-Test nach Abrundung mit Zeitfaktor ≤ 0,60 bei N=16 und K=0. Die sekundäre 10-%-TOST-Familie erhält eigene Holm-Werte. Die Grenzen sind symmetrisch auf der Logskala. Die Planungstabelle modelliert drei Starts. Für zehn unabhängige Starts ergeben `tost_power(sd_log / sqrt(10), 25, 0.05)` und die Stage-A-Zeilen bei 20 Schritten 47,7 und 35,4 % vor Holm. Das sind Szenarien bei wahrer Gleichheit.
- **V3 geprüft.** Der letzte Aufruf von `variant_runner.build_belief` erzeugt den live aktualisierten Missionszustand, auch nach der separaten AK-Initialisierung. `wants_target` reicht die Rundenzielkoeffizienten durch. `plan_guided` nutzt den regulären Generator, dessen Startbindung und den E1-Seed je Runde. Die Tests prüfen jetzt unveränderte Beobachtungen und AK-Parameter. Der Konfigurationsvergleich mit E1.1 ergab einschließlich aller gemeinsamen Codehashes und des dit630-Checkpoints keine Differenz. Der Term bewertet eine Modellprognose auf der ganzen Kurve. Er ist kein gemessener Informationsgewinn des gefahrenen Präfixes.
- **V3 korrigiert.** Die nicht registrierte Zusatzbedingung negativer Median entfällt. Bei vielen zensierten Paaren kann der Median trotz mittlerer Verbesserung null bleiben. Maßgeblich sind p_Holm < 0,05 und mindestens 10 % Rückgang des Dichtemittels. Zwei getrennte Familien ergeben zusammen höchstens 10 % Fehlerwahrscheinlichkeit. Die Bestätigung muss dieselbe Zelle und denselben Endpunkt treffen.
- **Vollständigkeit korrigiert.** Gleiche Zeilenzahlen konnten gemeinsam fehlende Paare verdecken. W6 prüft jetzt für V1/V2 die Form- und Seedlisten, Starts und Zeitwiederholungen, für V3 die 25 Formen mit Seeds 0–2 und jeden Horizont 0–60. Nur planmäßig zensierte Enden dürfen fehlen, wobei die Zeilen mit NaN vorliegen müssen. Verkürzte H-Mittel bleiben deskriptiv (p=1 in Holm). Gegenprobe an E1.1 erkennt die zwei kurzen AK-Missionen von old500 und keine bei dit630.
- **Ketten korrigiert.** Beide Skripte warten zwingend auf den E1.6-Exitmarker, erzeugen die Anforderung exklusiv und weichen bei konkurrierenden Anfragen aus. Bei fehlgeschlagener Prozessabfrage wird abgebrochen. Ein alter vollständiger Status reicht nach einem Fehler des Runners nicht aus. Syntax beider Dateien per PowerShell-Parser und isoliert `Test-Complete` für Zellstatus, Missionsstatus und fehlenden Status geprüft. Keine Live-Konkurrenzsimulation, keine CUDA-Messung.

## Tests

Aus der Projektwurzel mit PYTHONPATH=thesis_architecture, CUDA_VISIBLE_DEVICES=-1, OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1 und PYTEST_DISABLE_PLUGIN_AUTOLOAD=1. Für jede Wiederholung einen neuen temporären Pfad verwenden.

```powershell
$tmp = "Kontext/2026-12-19_autonome_forschung/runs/review77_codex/pytest_$([guid]::NewGuid().ToString('N').Substring(0,8))"
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp "$tmp" thesis_architecture/research_2026_12/tests/test_w6.py
```

14 bestanden in 67,21 s, Exit 0. Der erste Versuch scheiterte am nicht zugänglichen Standard-Temp-Ordner. Windows meldete in beiden Durchläufen eine native Zugriffsverletzung im DiT-Forward, die Prozesse liefen bis zur pytest-Zusammenfassung weiter. Das sporadische CPU-Problem aus der Vorprüfung bleibt offen.
