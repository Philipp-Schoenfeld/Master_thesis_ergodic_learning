# Unabhängige Prüfung zu E1.4, E1.5 und E1.1d

22.12.2026 · Codex · #91 im Rahmen von #99

**E1.4 und E1.5 sind nach Korrekturen für die Hauptläufe freigegeben.** Das Urteil gilt für die
Implementierung von Claude Code in `4cea800ae` und die nachfolgenden Änderungen bis `0f5580b73`.
Die Korrekturen von Codex aus Sitzung 117 hat Claude Code in der [Vorprüfung](e1_4_5_precheck_91.md)
bereits als Nichtautor geprüft. Die unten beschriebenen zusätzlichen Schutzprüfungen stammen von Codex.
Die Hauptdaten fehlen noch. Der Abschluss von E1.6, V2, E2.6 und E2.3 bleibt Voraussetzung.
Die AK-Deutung unterliegt weiterhin P6 und dem ausstehenden Urteil zu #95.

**E1.1d ist für eine explorative Aussage über Runde eins freigegeben.** Die Ergebnisse erlauben
keine kausale Zerlegung des Effekts über die ganze Mission.

## E1.4 · Paarung und Auswertung

- Die 25 gemeinsamen Dateien und vier Checkpoints stimmen per SHA-256 mit E1.1 überein.
  `run_blind_extensions.method_sources` verwendet dieselben Netzplaner und Strahlen wie der
  Adam-Arm. Start, Planer-Seed und indexiertes Messrauschen kommen aus der Stromfamilie E1.
  Für K = 0 werden auch die Strahlen zunächst an einen Spline angepasst und am Start fixiert.
  Die ursprünglichen Strahlen können schon durch diese Anpassung ihre Energie ändern.
- Die älteren CPU-Proben haben einen anderen Hash für `run_blind_extensions.py` als die heutige
  Fassung. Ich habe sie nur lesend verwendet und mit der heutigen Fassung die Übergabe an
  `bs.run` zusätzlich im Speicher geprüft. Auf A, RBF, Seed 0, Runde 1 waren die 16 dichten
  dit630-Kandidaten vor T40, U40, S60 und A100 elementweise identisch. Beste Anfangsenergie
  jeweils 2,13368559. Für die zwölf vorhandenen Missionen aus `runs/e1_4_smoke_cpu` stimmen
  Start, Planer-Seed und je Quelle das Energieminimum der ersten Runde. Spätere Planungsziele
  können sich wegen der verschiedenen Beobachtungen unterscheiden.
- `BatchedTsvecSvgdTorch` gruppiert gleiche Fourierziele und fixiert den Start. T40 verwendet
  β = 100 und den gekoppelten Schwarm, U40 β = 1 ohne Kopplung, beide mit K = 10 und
  Bogenlängengewichten. Der Vergleich variiert damit zwei Einstellungen gleichzeitig.
  `_SunBatchWrapper` erhält das 64 × 64-Dichtegitter für sein LQR-Ziel. Die anderen drei
  Aufrufe erhielten 100 Koeffizienten. Die Auswahl erfolgt bei allen anhand der Fourierenergie
  auf dem gekürzten Präfix. Maßgeblich für den Vergleich ist die Rekonstruktion.
- Die Interaktion ist (Netz − Strahl) bei 100 Schritten minus dieselbe Differenz bei 0.
  Sie wird erst paarweise berechnet, dann über Seeds und identische Dichten gemittelt.
  Pro Kernel ergeben sich 75 Paare, zusammengefasst zu 24 Einheiten. Die zwei Familien
  umfassen je sechs zweiseitige Tests mit Holm. Positive Interaktion bedeutet eine relative
  Verschlechterung des Netzes. Ob anfangs ein Vorteil bestand, ist separat zu prüfen.
- Die Prüfung verlangt alle 25 Namen, Seeds 0–2 und D = 0…60 je Zelle. Bei verkürzter
  Nachbeobachtung zählt RMDT90 mit 60. Die Regel vom 22.12., 15:29 bleibt bestehen.
  Bei einem verkürzten H-Fenster ist der Mittelwert rein deskriptiv, der Test erhält p = 1.
  Das betrifft schon vorab AK/old500 mit fünf fehlenden Horizonten. Eine alternative Regel
  nach Sichtung dieser Ausfälle würde die Vergleichbarkeit mit W6 und E1.8 erschweren.

## E1.5 · Hindernisse und Referenz

- Die physische Kollision wird auf allen tatsächlich gefahrenen Segmenten mit der Grenze
  Eindringtiefe > 10⁻⁶ gemessen. Der Längenanteil im Kreis ist für die sechs disjunkten Kreise
  über die Sehnen bestimmbar. Die F1-Familie enthält alle fünf Paare je Kernel, auch kollidierte
  Missionen bleiben enthalten. Die Häufigkeit je 75 Missionen und das gleich gewichtete Mittel
  über 24 Dichten sind zu unterscheiden. Ein degeneriertes Bootstrap-Intervall bei null Treffern
  liefert keine positive Sicherheitsgarantie.
- Die 16 vorhandenen Kurzmissionen aus `runs/e1_5_smoke_cpu_b` hatten korrekte Startpunkte
  und keine physische Kollision. Sie verwenden zwei Kandidaten, zwei ODE-Schritte und fünf
  AK-Iterationen. Die kleine Referenz verwendet 20 AK-Iterationen und einen Seed. Dieses Paar
  ist als Nachweis der Erholung ungeeignet. Zusätzlich mit dem aktuellen Code auf A, RBF,
  Seed 0, Runde 1 geprüft wurden dit630 mit und ohne A25 sowie igreedy und lawn.
- `igreedy` maskiert die Varianz im aufgeweiteten Hindernis und geht Umwege, bevor auf fünf
  Einheiten gekürzt wird. Bei lawn zählt der gesamte Umweg inklusive Anfahrt, daher waren
  5,727 Einheiten in der ersten Runde möglich. Primär wird bei gleicher kumulierter Strecke
  verglichen. Die Bewertung der Freiräumung nutzt den gefahrenen Pfad. Das kleinste
  `E_ref_best` kann bei Hindernissen zu einem anderen Kandidaten gehören als zum gewählten.
- Alle 75 Startpaare wurden geometrisch geprüft. 17 Startpunkte werden gegenüber E1.1 neu
  gezogen. Beide Vermessungen (0,05 und 0,025) blieben für alle 75 Starts kollisionsfrei.
  `start_redrawn` kennzeichnet die betroffenen Missionen für einen deskriptiven Vergleich.
- **Wesentlicher Befund, behoben.** Drei Seeds im zusammengefassten H_ref und ein passender
  Dateihash allein belegen keine vollständige Vermessung beider Abstände. Die Prüfung kontrolliert
  nun alle 300 Einträge, berechnet H_ref samt Sättigungsentscheidung erneut und vergleicht
  Startpunkte, Protokoll, gemeinsam verwendeten Code und Checkpoints. Eine Probe mit
  1.200 Einträgen aus E1.1 und angepassten Metadaten im Speicher bestand die Prüfung. Eine
  absichtlich abweichende Codekennung wurde abgewiesen. Die Probe liefert keine Hindernisresultate.

## Ablauf und reproduzierbare Prüfungen

**Wesentlicher Befund, behoben.** Die Kette reagierte auch auf fehlgeschlagene E1.6-Läufe und
prüfte die Reihenfolge der Folgestufen nicht. Jetzt sind die letzte E1.6-Tabelle und Exit 0
oder der nachgeholte CPU-Schritt bei Exit 4 erforderlich. Vor E1.4 muss die letzte Tabelle
von E2.3 vorliegen, vor E1.5 diejenige von E1.4. Vor den 1.200 Missionen werden die
Akzeptanzkriterien der 50 Referenzziele geprüft. Fehler stoppen die Kette. Zeitlimits erlauben
eine Fortsetzung für beide Statusformate. Neun simulierte Startbedingungen, sechs Statusfälle
und die Warteschlange bei freier GPU, konkurrierender Anforderung und Lesefehler bestanden.
Keine GPU-Kette gestartet. Die reale Windows-Prozessabfrage ist in dieser Sandbox gesperrt.

Die folgenden Tests decken unter anderem die Spline-Initialisierung, das gemeinsame Ziel,
die Geometrie aller 150 Vermessungswege, fehlende Einträge und die statistischen Regeln ab.
17 Tests und der danach ergänzte Geometrietest bestanden. Bekannte Warnungen betreffen
das Dash-Plugin und ein schreibgeschütztes NumPy-Array im TSVEC-Adapter.

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
.venv/Scripts/python.exe -m pytest thesis_architecture/research_2026_12/tests/test_e1_extensions.py thesis_architecture/research_2026_12/tests/test_report_e16.py -q -p no:cacheprovider
```

## E1.1d · Unabhängige Ergebnisprüfung

Aus `rounds.csv` und `analysis/rounds_info.csv` von E1.1 habe ich alle 40 Zeilen ohne die
Projektstatistik nachgerechnet. Für 2 Kernel × 4 Netze × 75 Paare wurden die fünf Differenzen
gebildet, die gleich gewichteten Dichtewerte mit 10.000 Ziehungen (Seed 0) resampelt und die
Mediane, Intervalle, Wilcoxon-p-Werte und Spearman-Korrelationen mit der Tabelle verglichen.
Alle stimmen innerhalb numerischer Toleranz überein. Bei selfsup waren in 150 Paaren die
jeweils 16 gespeicherten Startfehler identisch. Die beste Anfangsenergie allein beweist
keine vollständige Identität der Kandidatenpools. Die Auswertung weist doppelte oder fehlende
Zuordnungen zwischen den Rundentabellen und nicht endliche Zielwerte jetzt zurück.

Die Planungsenergie fällt im Median um 33–50 %. Bei RBF sinkt H für old500 um 0,023 und
steigt für selfsup um 0,012. Dabei verkürzt bzw. verlängert sich der Weg um 0,126 bzw.
0,048 Einheiten. Die Differenzen gelten jeweils nach einer Runde, ohne Anpassung an die Strecke.
Der [Bericht, §4.1](../08_rq1_e1_1.md) nennt diese Einschränkung und in §8 den Auswertungsbefehl.
