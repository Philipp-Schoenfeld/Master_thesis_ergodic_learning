# E1.8 · Unabhängiges Implementierungsreview #105

22.12.2026 · Codex prüft Claude Codes Stand `4cd696aac` gegen die Entscheidungen vom 22.12. um 18:03 und 18:15 Uhr.
**Nach Korrekturen freigegeben** für die 300 VAL-Missionen nach V3. Für die Ergebnisse steht eine eigene Prüfung aus. Keine GPU-Kette gestartet.

## Befunde und Korrekturen

1. **Startbedingungen und Fehlerbehandlung (wesentlich).** Die Existenz einer beliebigen E1.6-Exitdatei genügte, V3 war nur im Kommentar genannt. Die Kette verlangt jetzt für E1.6 und V3 jeweils Exit 0 oder 4 und die letzte Ausgabetabelle (`f1_replication.csv`, `v3_time.csv`). Exit 4 ist nur für eine nachgeholte CPU-Auswertung vorgesehen. Für V3 gilt der in #97 vereinbarte Logname `w6_v3_chain.log`. Vor dem Start bleibt die Prozessprüfung erforderlich. Exklusive Anfrage, erneute Prüfung mit zufälliger Wartezeit bei Konflikt und Freigabe in `finally` entsprechen dem Warteschlangenprotokoll. Die Prozessprüfung erfasst auch W8-Rescue. CUDA ist explizit gesetzt. Fortsetzung nur nach Zeitlimit mit Manifest, Erfolg nur bei 300 vollständigen Missionen. Exit 2 bei unerfüllter Vorbedingung, 3 bei unvollständigem Lauf, 4 bei Analysefehler.
2. **Bezugsgröße und Kompatibilität (wesentlich).** Die Zellanteile gewichteten die doppelte A-Dichte zweimal. Jetzt mittelt `share_rec90` wie die übrigen Endpunkte über 24 Einheiten. `mission_share_rec90` zeigt den Anteil über alle 75 Läufe. Der Vergleich prüft zusätzlich die registrierten 32 Richtungen und die Versionskennung. Baselines stammen ausschließlich aus E1.1, die neuen Verfahren aus E1.8. Vorabvergleich der CUDA-Konfiguration ohne Gerätezugriff gegen E1.1 erfolgreich, 27 Quelldateien einschließlich beider Erweiterungen und vier Checkpoints im neuen Fingerabdruck. Geprüft werden gemeinsame Quellen, Protokoll, Checkpoints, Auswertungseinstellungen, Referenzhash und Zuordnung der Analyse zum Lauf. Die Anzahl der Seeds und die Vollständigkeit des Rasters prüft die Auswertung separat.
3. **Lesart (wesentlich).** Ein Vorsprung gegenüber einem Netz belegt für sich keinen Vorsprung gegenüber `igreedy`. Diese Aussage erfordert den direkten Kontrast desselben Kernels und Endpunkts. Bei entgegengesetzten Befunden beide Endpunkte berichten. Fehlende Signifikanz belegt keine Gleichwertigkeit. Die vorgegebenen Testfamilien bleiben unverändert.

## Rechnerische Prüfung

- Für jedes der 32 Richtungssegmente ergibt die Dreieckslösung V die bedingte Kovarianz K − VᵀV. Zur Diagonale kommt die Rauschvarianz hinzu. Die kumulierten Logarithmen der Cholesky-Diagonale abzüglich m log σ liefern für jedes Präfix seinen gemeinsamen Informationsgewinn. Division durch m ergibt dieselbe Rangfolge wie Division durch m·ds. Die kumulative Gebietsmaske verwirft jedes Präfix mit ungültigem Zwischenpunkt. Nur die erste Zeile des gewählten Präfixes erweitert den Faktor. Das Jitter von höchstens 10⁻⁶ relativ kann nahezu gleiche Kandidaten vertauschen. Die AK-Parameter bleiben innerhalb des Plans fest und werden nach der Runde aktualisiert.
- `BeliefCapture` erfasst nach der AK-Initialisierung den tatsächlich benutzten GP. In den fünf vorhandenen CPU-Proben stimmen Start, Planer-Seed und Messrauschen nach Index mit E1.1 überein. Alle 26 geprüften GPMI-Segmente ließen sich aus den bis dahin bekannten Messungen und dem jeweiligen Kernel auf 10⁻⁶ genau rekonstruieren. Das schließt die zweite AK-Runde nach dem ersten Fit ein.
- Die zwei getrennten Holm-Familien enthalten jeweils sechs zweiseitige Vergleiche von gpmi1 mit igreedy, dit630@0 und dit630+A25 über beide Kernel. Differenzen werden pro Form und Seed gebildet, dann je Name und Dichte gemittelt. Bei fehlender anhaltender Erholung zählt 60. Bei verkürztem H-Fenster bleibt der beobachtete Mittelwert deskriptiv und der Test geht mit p = 1 in Holm ein. Alle 61 Horizonte samt zensierten Enden werden geprüft.
- Die 720 Designzeilen ergeben über zehn Starts und zwölf Runden für die Vorausschau 1/4/8/16 mittlere kumulierte Gewinne von 520,76/522,33/522,21/521,99 nats. Die 1-%-Regel wählt gpmi1. Bei gpmi4 liegen die mittleren Varianzen nach Runde 2 und 3 um 31,7 und 36,4 % niedriger als bei gpmi1. Der nachträglich ergänzte Arm ist deshalb als explorative Kontrolle vertretbar. Er bleibt außerhalb beider Familien.

## Was die Neuabtastung verändert

Einzelprobe digit_5, Seed 0, RBF, zwölf Runden. Der Kontrolllauf verwendet dieselben Start- und Planer-Seeds und plant auf seiner eigenen Messhistorie ohne die abschließende Neuabtastung der Mission. Die interne Pfadaufbereitung von igreedy bleibt erhalten. Der RBF-Gewinn hängt nur von den Orten ab.

| Verfahren | Kontrolle, Messungen / nats | Ausführung, Messungen / nats | Änderung |
|---|---:|---:|---:|
| gpmi1 | 768 / 669,21 | 745 / 654,93 | −2,13 % |
| gpmi4 | 768 / 668,40 | 748 / 657,12 | −1,69 % |
| igreedy | 760 / 584,94 | 750 / 577,90 | −1,20 % |

Die Summe der zwölf jeweils auf der **tatsächlich gefahrenen Vorgeschichte** geplanten Gewinne beträgt 709,62 und 711,55 nats für gpmi1 und gpmi4. Die realisierten Gewinne liegen rund 7,7 % darunter. Diese Plansumme beschreibt keine durchgehend fahrbare Vergleichsmission. Die Aussage „ebenso viel“ für igreedy ist zu stark. Die gemeinsame Ausführungsregel ist für einen Vergleich bei gleicher kumulierter Strecke vertretbar. GPMI optimiert die geplanten Eckpunkte, die Messorte auf der gefahrenen Kurve können abweichen. Die Prozentwerte sind keine allgemeine Korrektur. Für #106 zählen die tatsächlich gefahrenen Strecken, Messorte und Planungszeiten. Die AK-Deutung bleibt von P6 abhängig.

## Nachweis

Im Repo-Stamm mit `CUDA_VISIBLE_DEVICES=-1`, `PYTORCH_NVML_BASED_CUDA_CHECK=1` und je einem OMP-, MKL- und OpenBLAS-Thread. Die Standard-Tempablage war gesperrt. Mit einem neuen lokalen Verzeichnis bestanden alle elf Tests. Getrennt wurden die Funktionen der PowerShell-Kette per Syntaxbaum isoliert und mit simulierten Markern und Runner-Rückgaben geprüft, einschließlich Zeitlimit, Resume und Fehlerrückgabe. Die Kette selbst wurde nicht aufgerufen.

```powershell
$tmp = "Kontext/2026-12-19_autonome_forschung/runs/pytest105_$([guid]::NewGuid().ToString('N').Substring(0,8))"
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -q thesis_architecture/research_2026_12/tests/test_gpmi.py --basetemp=$tmp
.venv/Scripts/python.exe thesis_architecture/research_2026_12/check_gpmi_smoke.py
```
