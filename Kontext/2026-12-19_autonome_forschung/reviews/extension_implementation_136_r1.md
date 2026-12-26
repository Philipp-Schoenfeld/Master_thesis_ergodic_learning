# Zusatzläufe · Nichtautorprüfung #136

Codex, 26.12.2026 · **Nach Korrekturen für die vorgesehenen lokalen Versuche freigegeben.** Auf die statische Erstprüfung folgte die unten dokumentierte CPU-Verifikation.

## E2.6 Zeitmessung

`time_e26_steps_clean.py` hatte seinen eigenen Quellstand nur informativ vermerkt. Jetzt gehen Wrapper-Hash und Streuungsgrenze in den Fingerabdruck ein. Wiederverwendete Zellen werden auf Metadaten, Wiederholungen und Iterationsraster geprüft. `analyze_e2_ext.py` prüft bei dieser neuen Messart den Audit und weist auffällige Läufe ab. Die bisherigen Ergebnisverzeichnisse bleiben unberührt. Tests und Funktionsprobe einschließlich Resume sind unten dokumentiert. [Befund zur historischen Zeitreihe](e2_6_result_review_r1.md).

## E2.8 Partikelzahl

**Blockierender Fehler behoben.** Der Cache schrieb beim zweiten Zugriff auf `selfsup` eine Schrittzahl, die dieser Planer nicht anbietet. Der Zweig ist nun getrennt. `run_particle_sensitivity.py` begrenzt die Lebensdauer lokaler Modellreferenzen, prüft die Referenz über den gemeinsamen Loader und verwendet einen erweiterten Fingerabdruck. Beim Anschluss an den Referenzloader wird die feste hindernisfreie Bedingung explizit übergeben. Die Zeitmessung las bislang das E2.6-Standardpanel statt der vorab festgelegten E2.2T-Formen ein. Nur vier der zehn Namen sind gemeinsam. Sie liest jetzt das E2.2T-Manifest mit Dichtehashes und wärmt die gesamte Pipeline pro Zelle auf. Die Zellen werden atomar geschrieben. Die Analyse prüft Vollständigkeit und Duplikate. Die Rohdiversität stammt aus S0. Eine Auswahl nach mehreren Einzelaufrufen und ein Batch mit mehreren Kandidaten sind nicht ohne Weiteres austauschbar. Tests und aufeinanderfolgende selfsup-Zellen einschließlich Resume sind unten dokumentiert. Die [P9-Hülle](p9_reference_hull_review_r1.md) wurde gesondert geprüft.

## E1.9 Vergleichsverfahren

`run_blind_smc_tsp.py` verwendet den diskreten Greedy-Planer mit Schrittweite 0,025, 32 Richtungen und K = 10 sowie `tsp_path_fn` mit Quelle phi und Füllung. `analyze_e1_smc_tsp.py` fehlten der sekundäre H(60)-Endpunkt und Teile der E1.1-Referenzen. Ergänzt wurden die 14 Vergleichsverfahren und H(60) mit Fallzahl und konservativem p = 1 bei Lücken. Die beiden primären Sechserfamilien bleiben bestehen. Tests und Abgleich mit den Smoke-Daten sind unten dokumentiert. Die räumliche Interpretation des Hauptberichts ist nicht durch diesen Codecheck abgedeckt.

## Tatsächlich ausgeführt

Im lokalen Projekt mit CPU-Maske, einem Thread und niedriger Priorität lief am 26.12. während der E1.5-Missionen ausschließlich die leichte Prüfung der vorhandenen Tabellen. Keine Solver- oder Modellimporte im Test. Der Aufruf aus dem Repository mit `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` ergab **7 passed in 0.83s**, keine übersprungenen Tests.

```powershell
.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider thesis_architecture/research_2026_12/tests/test_review_136.py
```

Die Prüfungen lesen lokale CSVs. Fehlen diese auf einem anderen Rechner, überspringt pytest die betreffenden Fälle. Der erweiterte Test rechnet auch die Einzeltests der betrachteten Hauptvergleiche und die V2b-Budgets nach. Intervalle und GPU-Pfade sind nicht abgedeckt. Zusätzlich bestanden alle 14 geänderten oder neuen Python-Dateien die Syntaxprüfung. Isoliert und ohne Import der Modellbibliotheken wurden die acht Raster, sieben Einzeländerungen, der E1.1-Replay-Abgleich, die Trennung von GMM und Glyphen sowie Cache und Referenzübergabe mit Testobjekten geprüft. Dies ersetzt keinen vollständigen Testlauf. Die [Sensitivitätskette](e1_sens_implementation_r1.md) wurde ausschließlich im Trockenlauf geprüft.

## Ergänzung zum laufenden E1.5-Versuch · fdf83719d

**Bedingtes Urteil zur Referenz.** Die Referenzdatei wurde unabhängig aus allen 300 Zeilen von `e1_0_href_val_dice6/surveys.csv` abgeglichen. Der Abgleich prüfte genau die 25 VAL-Formen, beide Kernel und beide Abstände (0,05 und 0,025) mit je drei Seeds, die Identität aller 75 Starts über Kernel und Abstände, die Mediane, die 5-%-Sättigungsentscheidung und die 10-%-Streuungsregel. Alle 50 H_ref-Werte stimmen und liegen unter H0. Auch die gemeinsamen Code- und Checkpoint-Hashes passen zu E1.1 bzw. den E1.5-Missionen.

Genau bei RBF und `rand_gmm_complex_0` übersteigt die normierte Spannweite mit 0,0230283 / (0,2729435 − 0,1048536) = 0,137 die registrierte Grenze. Der konkrete Aufruf in `e1_4_5_chain.ps1` lässt nur dieses Paar passieren. Die Python-Prüfung bildet die Referenz aus den Vermessungen neu und erzwingt weiterhin die übrigen Kriterien. Die PowerShell-Vorprüfung allein garantiert keine vollständigen Zielschlüssel. Für den geprüften Datenbestand sind sie vollständig. Die ursprüngliche Präregistrierung bleibt an einer Stelle verletzt. Der Hauptbericht muss diese vor den Missionen beschlossene Abweichung und die Sensitivität gegenüber der 15-Seed-Referenz gemeinsam zeigen. Letztere und die Missionsendpunkte wurden hier nicht geprüft. Keine Änderung der laufenden Kette.

## CPU-Verifikation vom 26.12. ab 15 Uhr

Das Zeitfenster begann nach der letzten E1.5-Mission. Die GPU war durch W8 besetzt. Die CPU-Proben dienen ausschließlich der Funktionsprüfung. Keine Aussage über die Geschwindigkeit und keine Freigabe konkurrierender Läufe.

- **E2.6.** Die erste Probe mit `--smoke` wurde wegen der unpassenden vollständigen Referenz korrekt abgewiesen. Ohne dieses Flag lief `e2_6_time_smoke_cpu_r136b` mit dit630, A und digit_5, N = 1 und 2, zwei und vier Euler-Schritten sowie zwei Wiederholungen vollständig durch (8/8 Zellen, Resume um 14:42). Der gemeinsame Code-Hashsatz stimmt mit `e2_6_steps_val` überein. Das prüft den Timer und die Wiederaufnahme. Die CPU-Probe mit abweichenden Poolgrößen prüft keine GPU-Streuung. Die Telemetrie zu Modellladungen und VRAM bezieht sich nur auf den letzten Aufruf und kann nach reinem Resume leer sein. Für den Hauptlauf die voreingestellte Grenze 2 beibehalten, nur ohne Konkurrenz messen und bei Exit 5 keine Zeitkurve übernehmen.
- **E2.8.** In `e2_8_smoke_cpu_r136` sind vier vollständige Zellen mit selfsup und dit630 für A und digit_5 gespeichert (M = 256, N = 2). Aufruf und Wiederaufnahme um 14:40 geprüft. Die Varianzmodi zeigen Sensitivitäten gegenüber den jeweiligen Ziehungen. Die unterschiedlichen Batchgrößen erlauben keine exakte additive Varianzzerlegung.
- **E1.9.** Die zwei vorhandenen Missionen auf RBF/A/Seed 0 dauern 13 Runden, erreichen beide den Horizont und verwenden 824 bzw. 791 Messungen bis zum jeweiligen Ende. Am gemeinsamen Horizont D = 60 liegt H bei 0,184 für smc und 0,172 für tsp_ucb. Die alten Werte 0,182 und 0,174 bezogen sich auf das spätere Missionsende. Der gemeinsame Code stimmt mit E1.1 überein, der Geräteunterschied ist durch die CPU-Probe bedingt. Die Tests verifizieren beide Sechserfamilien und den konservativen Ausfall bei H(60).
- **E1.7 und S1–S8** siehe [gesondertes Urteil](e1_sens_implementation_r1.md).

Der erste pytest-Aufruf hatte 103 bestandene Tests und 45 Fehler beim Öffnen des gemeinsamen Windows-Temp-Ordners. Mit einem neuen lokalen Verzeichnis bestanden **148 von 148 Tests in 504,52 s**, ohne Skips. Ein PyTorch-Hinweis zur Erstellung eines Testtensors aus einer Liste blieb bestehen. Aufruf im Repository mit einem Thread pro Bibliothek und ausgeblendeter GPU.

```powershell
$d='Kontext/2026-12-19_autonome_forschung'
$s='thesis_architecture/research_2026_12'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$files='review_136,review_136_e14,e1_truth_conf,e1_info_conf,report_e16,e26_audit_and_clean_timing,e2_ext,particle_sensitivity,smc_tsp,e1_sensitivities,w6_v2_mechanism,e23_obs_report,e23_ood_report,e14_e15_report,e16_sun,e14_mechanism,rq3_open_claims,alternative_explanations,nonfourier_and_panels,seed_stability_and_rq2_figures,w8_diagnostics,reference_hull'.Split(',') | ForEach-Object {"$s/tests/test_$_.py"}; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'; .venv/Scripts/python.exe -B -m pytest -q -rs --tb=short -p no:cacheprovider --basetemp "$d/runs/check136_$([guid]::NewGuid().ToString('N').Substring(0,8))" $files
```

Der Lauf umfasst auch die beiden unabhängigen Nachrechnungen `test_review_136*.py`. Die Tests für Zusatzanalysen ersetzen deren inhaltliche Prüfung nicht. Für die Reproduktion aus Sitzung 351 wurde [repro_136.py](repro_136.py) verwendet. Der Vergleich in diesem Review prüft zusätzlich die Bytes der erzeugten Dateien und die Anzahl der erwarteten Tabellen je Paket. Die ersten Läufe von W6 wurden durch die korrigierte Ausgabe `v2_mechanism_r3` ergänzt.
