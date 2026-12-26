# Zusatzläufe · Nichtautorprüfung #136

Codex, 26.12.2026 · **Revision, keine GPU-Freigabe.** Die folgenden Änderungen sind statisch geprüft. Die rechenintensiven Tests und Smokes folgen nach der laufenden Messserie. Keine Änderungen an deren Runnern oder Manifesten.

## E2.6 Zeitmessung

`time_e26_steps_clean.py` hatte seinen eigenen Quellstand nur informativ vermerkt. Jetzt gehen Wrapper-Hash und Streuungsgrenze in den Fingerabdruck ein. Wiederverwendete Zellen werden auf Metadaten, Wiederholungen und Iterationsraster geprüft. `analyze_e2_ext.py` prüft bei dieser neuen Messart den Audit und weist auffällige Läufe ab. Die bisherigen Ergebnisverzeichnisse bleiben unberührt. Vor dem Start `test_e26_audit_and_clean_timing.py` und `test_e2_ext.py` sowie einen CPU-Smoke inklusive Resume ausführen. [Befund zur historischen Zeitreihe](e2_6_result_review_r1.md).

## E2.8 Partikelzahl

**Blockierend.** Der Cache schrieb beim zweiten Zugriff auf `selfsup` eine Schrittzahl, die dieser Planer nicht anbietet. Der Zweig ist nun getrennt. `run_particle_sensitivity.py` begrenzt die Lebensdauer lokaler Modellreferenzen, prüft die Referenz über den gemeinsamen Loader und verwendet einen erweiterten Fingerabdruck. Beim Anschluss an den Referenzloader wird die feste hindernisfreie Bedingung explizit übergeben. Die Zeitmessung las bislang das E2.6-Standardpanel statt der vorab festgelegten E2.2T-Formen ein. Nur vier der zehn Namen sind gemeinsam. Sie liest jetzt das E2.2T-Manifest mit Dichtehashes und wärmt die gesamte Pipeline pro Zelle auf. Die Zellen werden atomar geschrieben. Die Analyse prüft Vollständigkeit und Duplikate. Die Rohdiversität stammt aus S0. Eine Auswahl nach mehreren Einzelaufrufen und ein Batch mit mehreren Kandidaten sind nicht ohne Weiteres austauschbar. Vor Freigabe `test_particle_sensitivity.py` und mindestens zwei echte aufeinanderfolgende selfsup-Zellen inklusive Resume testen. Die P9-Hülle ist gesondert offen.

## E1.9 Vergleichsverfahren

`run_blind_smc_tsp.py` verwendet den diskreten Greedy-Planer mit Schrittweite 0,025, 32 Richtungen und K = 10 sowie `tsp_path_fn` mit Quelle phi und Füllung. `analyze_e1_smc_tsp.py` fehlten der sekundäre H(60)-Endpunkt und Teile der E1.1-Referenzen. Ergänzt wurden die 14 Vergleichsverfahren und H(60) mit Fallzahl und konservativem p = 1 bei Lücken. Die beiden primären Sechserfamilien bleiben bestehen. `test_smc_tsp.py` und der Abgleich der Smoke-Daten stehen aus. Die räumliche Interpretation des Hauptberichts ist nicht durch diesen Codecheck abgedeckt.

## Tatsächlich ausgeführt

Im lokalen Projekt mit CPU-Maske, einem Thread und niedriger Priorität lief am 26.12. während der E1.5-Missionen ausschließlich die leichte Prüfung der vorhandenen Tabellen. Keine Solver- oder Modellimporte im Test. Der Aufruf aus dem Repository mit `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` ergab **7 passed in 0.83s**, keine übersprungenen Tests.

```powershell
.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider thesis_architecture/research_2026_12/tests/test_review_136.py
```

Die Prüfungen lesen lokale CSVs. Fehlen diese auf einem anderen Rechner, überspringt pytest die betreffenden Fälle. Der erweiterte Test rechnet auch die Einzeltests der betrachteten Hauptvergleiche und die V2b-Budgets nach. Intervalle und GPU-Pfade sind nicht abgedeckt. Zusätzlich bestanden alle 14 geänderten oder neuen Python-Dateien die Syntaxprüfung. Isoliert und ohne Import der Modellbibliotheken wurden die acht Raster, sieben Einzeländerungen, der E1.1-Replay-Abgleich, die Trennung von GMM und Glyphen sowie Cache und Referenzübergabe mit Testobjekten geprüft. Dies ersetzt keinen vollständigen Testlauf. Die [Sensitivitätskette](e1_sens_implementation_r1.md) wurde ausschließlich im Trockenlauf geprüft.

## Ergänzung zum laufenden E1.5-Versuch · fdf83719d

**Bedingtes Urteil zur Referenz.** Die Referenzdatei wurde unabhängig aus allen 300 Zeilen von `e1_0_href_val_dice6/surveys.csv` abgeglichen. Der Abgleich prüfte genau die 25 VAL-Formen, beide Kernel und beide Abstände (0,05 und 0,025) mit je drei Seeds, die Identität aller 75 Starts über Kernel und Abstände, die Mediane, die 5-%-Sättigungsentscheidung und die 10-%-Streuungsregel. Alle 50 H_ref-Werte stimmen und liegen unter H0. Auch die gemeinsamen Code- und Checkpoint-Hashes passen zu E1.1 bzw. den E1.5-Missionen.

Genau bei RBF und `rand_gmm_complex_0` übersteigt die normierte Spannweite mit 0,0230283 / (0,2729435 − 0,1048536) = 0,137 die registrierte Grenze. Der konkrete Aufruf in `e1_4_5_chain.ps1` lässt nur dieses Paar passieren. Die Python-Prüfung bildet die Referenz aus den Vermessungen neu und erzwingt weiterhin die übrigen Kriterien. Die PowerShell-Vorprüfung allein garantiert keine vollständigen Zielschlüssel. Für den geprüften Datenbestand sind sie vollständig. Die ursprüngliche Präregistrierung bleibt an einer Stelle verletzt. Der Hauptbericht muss diese vor den Missionen beschlossene Abweichung und die Sensitivität gegenüber der 15-Seed-Referenz gemeinsam zeigen. Letztere und die Missionsendpunkte wurden hier nicht geprüft. Keine Änderung der laufenden Kette.
