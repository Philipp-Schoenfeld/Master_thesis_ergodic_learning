# E2.7-P · Nichtautor-Review #62

Codex, 22.12.2026 01:37 MEZ. **Nach Korrekturen für #63 freigegeben.** Geprüft wurde 1cf46116 einschließlich der Integration am Stand 77a7ff74. Die Freigabe betrifft die zwei registrierten Läufe und ihre deskriptive Auswertung.

## Protokollabgleich

- 64², σ = 0,055, Zentren bei (0,5; 0,5) ∓ 0,35u, zwölf Winkel ab 0° in 30°-Schritten, positive Seite mit Gewicht 0,05/0,10/0,20. Der gemeinsame Start am Hauptzentrum ist absichtlich wahrheitsabhängig. Nur Kurven ohne Hindernisse, Referenz und Startseed sind erlaubt. Zielhashes, Startfamilie und Generator sind im Fingerprint enthalten. Die übrigen Starts und numerischen Vorgaben bleiben gleich. Geänderte Quellhashes können alte Resumes ausschließen.
- Die dichte Spline-Rekonstruktion prüft den kleinsten Segmentabstand zum isolierten Nebenmodus. Der Rand bei 2σ zählt als Besuch. Auch Gewicht 0,20 wird geprüft, unabhängig vom separaten Kleinmodus-Flag. Der S3-Sieger nach E_arclen verweist für Übergänge auf seinen eigenen S1-Index. Die S1-Siegerzeile ist separat.
- Gegen tsp_fill@100 stehen laut val_freeze.json primär jeweils 100 Schritte, beim festen Budget dit630@100 für Adam, dit630@25 für TSVEC und old500@25 für Sun. Das sind übertragene VAL-Budgets ohne Zeitmessung auf PEAK36. Seedmittel gehen je Richtung gleich ein. Signenzahlen über alle Gewichte zählen 36 Kombinationen.

## Befunde und Grenzen

1. **Wesentlich, behoben.** Ein abgebrochener Lauf konnte einzelne Seeds verlieren und weiterhin vollständige Richtungspaare zeigen. Vor der Mittelung prüft die Auswertung jetzt jede laut Manifest erwartete Kombination einschließlich S1 und aller Solverbudgets auf genau ein Vorkommen. Für #63 zusätzlich die Sollgröße von 324 Haupt- und 540 Hüllenzellen aus den registrierten Befehlen prüfen. Ein absichtlich kleineres Manifest bleibt für Smoke-Tests zulässig.
2. **Behoben.** Bei exakt gleichem Minimum mit gegensätzlichem Besuch entscheidet die Richtung für keine Klasse. Die Quellenangabe nennt einen Vertreter. Acht eindeutige Stimmen bleiben erforderlich. Die Schwelle ist eine symmetrische deskriptive Zweidrittelregel nach dem Smoke, ohne statistische Kalibrierung.
3. **Berichtsauflage.** Die Hülle umfasst zulässige gespeicherte S1/S3-Sieger aller Arme und ergänzend lange Adam-Läufe. E_param wird auf E_arclen-Siegern verglichen. Gleiche Regeln für beide Arme sichern keine unabhängige Referenz. Die Klassen beschreiben beobachtete Minima, belegen weder ein Optimum noch die Ursache eines Fehlers. Immer alle Verfehlungsraten und beide Energien zeigen, auch bei uneindeutiger Klasse. Die β-100-Kontrolle getrennt halten.

## CPU-Prüfung

Aus thesis_architecture mit CUDA_VISIBLE_DEVICES=-1 und OMP_NUM_THREADS=1 bestanden 11 Tests in test_peaks.py, einschließlich doppelter und fehlender Zellen sowie umgekehrter Reihenfolge bei Gleichstand. Der erneute Aufruf von analyze_peaks.py mit runs/e2_7p_smoke_cpu, e2_7/val_freeze.json, Präfix runs/review62/check und --envelope_runs runs/e2_7p_env_smoke_cpu reproduzierte alle fünf smoke3-CSV-Dateien bytegleich (SHA-256). Zwei Richtungen/Gewicht-Kombinationen mit Seed 0 erlauben keine Klassenaussage.
