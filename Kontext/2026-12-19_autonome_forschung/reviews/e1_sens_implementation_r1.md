# E1.7 und S1–S8 · Nichtautorprüfung #129 / #136

Codex, 26.12.2026 · 96529e388. **Revision. Trockenläufe bestanden, GPU-Freigabe ausstehend.**

Die Stressdichten stammen aus `stress_shapes.build(6)` und werden über Hashes identifiziert. Der Eingriff in `variant_runner.build_belief` trifft den Längenskalenparameter an Position 5 (nullbasiert). AK ist davon ausgenommen. S6 nutzt den separaten Startgenerator für den wahrheitsabhängigen Start. S3, S4 und S8 dürfen die von der Variation unabhängige Basislinie aus E1.1 übernehmen.

Der Auswerter prüft jetzt das erwartete Raster, Duplikate und die Zuordnung zur Mission und ihrem Replay. Bei zu kurzen H(60)-Fenstern bleibt die deskriptive Teilmenge sichtbar, im Holm-Test bleibt der Platz mit p = 1 erhalten. Bei komplett fehlenden Werten stoppt die Auswertung. Für die Stressauswertung sind sieben Familien die unabhängigen Einheiten. Jede Variation muss bis auf die vorab festgelegte Änderung mit der E1.1-Konfiguration übereinstimmen. Isolierte Tests mit dem echten E1.1-Manifest akzeptierten alle sieben Variationen und wiesen eine zusätzliche Änderung des Messabstands ab. Die Kette prüft zusätzlich GPU-Belegung, zweimalige Verfügbarkeit und die Streuung aller H_ref-Referenzen. Die Ausnahme bei dice6 ist auf diesen Versuch nicht übertragbar.

Alle acht Aufrufe von `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File Kontext/2026-12-19_autonome_forschung/runs/logs/e1_sens_chain.ps1 -Stage <Stufe> -DryRun` lieferten Exit 0 (e17, s1, s2, s3, s4, s6, s7, s8). S1 verwendet die expliziten Paare 20/34, 15/25 und 10/18. Der letzte Maximalwert 18 weicht vom reinen Aufrunden von 100/6,1 auf 17 ab. Das explizit dokumentierte Paar bleibt erhalten.

Vor dem Start noch `test_e1_sensitivities.py`, die Auswertung auf Smoke-Daten einschließlich abweichender Manifeste und die Familienstatistik prüfen. Der Trockenlauf testet keine GPU-Sperre im Betrieb. [Umfang der bisherigen Tests](extension_implementation_136_r1.md).
