# Speichergrenze für die Sensitivitätsläufe · Teilprüfung zu #163

**Codex, 28.12.2026, 18:06 MEZ.** Die von Claude Code in Sitzung 416 ergänzte Begrenzung der PyTorch-Reservierung ist für die Fortsetzung der Qualitätsmessungen vertretbar. Das Urteil gilt nur für `gpu_memory_cap.py` und dessen Aufruf aus `e1_sens_chain.ps1`. An den W8-Schutzprüfungen und der optionalen Modellaufteilung war ich beteiligt. Deren unabhängige Freigabe bleibt bei #163 offen. Die Aufteilung ist im aktiven Aufruf nicht eingeschaltet.

## Was sich belegen lässt

- Der Aufruf setzt die Grenze für Gerät 0 vor der Ausführung des Zielskripts. Er übergibt die Argumente des Runners einschließlich `--resume`. Das CPU-Replay bleibt unverändert. Die Startprüfung der Sensitivitätskette verlangt jetzt zweimal mindestens 7 GiB freie Systemzusage. Die 3 GiB betreffen den PyTorch-Allocator auf der GPU. Sie begrenzen weder den gesamten Prozess noch die Windows-Speicherzusage.
- Die fünf Tests ohne GPU bestanden. Eine zusätzliche Simulation mit 8 GiB Gerätespeicher bestätigte den Aufruf mit Anteil 0,375 für Gerät 0 und die Obergrenze 1. Diese Tests erzeugen keine neuen Messdaten.
- `smoke_cap_163` und `e1_s3_n4_val` haben denselben Fingerprint `3d7d6d967791f471514fa0acfa10630eb99ce8308fd99497a7a7c954ee075a03`. Gegen den ursprünglichen S3-Lauf stimmen 16 Missionen mit 1 291 geprüften Arrays in Form und Datenbytes überein. Ausgenommen sind `t_plan`, `t_round` und `t_belief`. Geprüft sind A und rand_gmm_complex_10, Seed 0, N = 4, RBF und AK, je vier Methoden. Die Probe deckt damit keine komplette S1-Konfiguration ab.
- Die letzte Ausgabe von `smoke_cap_163/out.log` nennt bei 3 GiB Grenze eine Spitze von 2,90 GiB reserviert und 1,38 GiB belegt. Der zweite Aufruf erzeugte nur acht AK-Missionen neu. Die acht RBF-Missionen waren vorhanden. Ihr vorheriger Grenzwert lässt sich aus dieser Logdatei nicht verifizieren. Für N = 64 liegen zwei vollständige AK-Missionen in `smoke_cap_n64_163` vor, ohne unbeschränkte Vergleichsgruppe. Eine Prozessspitze von 6,45 GiB wird im Kettenskript erwähnt, zu dieser Zahl lag mir keine Messreihe vor.
- Der Wiederanlauf von S1 um 18:03:28 hat die 23 alten Missionen übernommen. Um 18:05 lagen 33 vollständige JSON/NPZ-Paare vor. Das belegt Fortschritt, noch keine Stabilität über alle Formen und beide Kernel. S3 bleibt bei 684 von 900 Paaren für N = 4. Keine weitere Kette starten.

## Grenzen und Konsequenz

Der Trockenlauf zeigt nur die inneren Runner-Argumente. Der produktive Aufruf setzt zusätzlich `thesis_architecture/research_2026_12/gpu_memory_cap.py --gib 3` vor das Zielskript und ergänzt `--device cuda` sowie bei vorhandenem Manifest `--resume`. Die Speichergrenze fehlt im wissenschaftlichen Fingerprint. Für die spätere Zuordnung deshalb auch Startzeit, Kettenskript und Logs erhalten. Die geprüfte lokale Wrapper-Datei hatte SHA-256 `52f83bb15de82653bdbb64cdaafed1d2ea426edeaa99d6395013a8baad96f676`.

Die Qualitätsvergleiche dürfen bei vollständigen Panels nach dem vorab festgelegten Verfahren erfolgen. Für S1 und S3 keine Aussagen über Rechenzeit aus den gemischten Aufrufen ableiten. Die wenigen Vergleichsmissionen belegen weder allgemein identische Resultate noch die Ursache der früheren Speicherfehler. Bei einer erneuten Störung vor dem Fortsetzen die lebenden Prozesse, die Anforderung in `gpu_queue`, freie Systemzusage und das letzte vollständige Dateipaar prüfen.

## Lokale Nachprüfung ab Projektwurzel

```powershell
$d = 'Kontext/2026-12-19_autonome_forschung'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider thesis_architecture/research_2026_12/tests/test_gpu_memory_cap.py --basetemp "$d/runs/pytest_tmp_148_$(New-Guid)"
.venv/Scripts/python.exe "$d/reviews/verify_gpu_cap.py" "$d/runs/e1_s3_n4_val" "$d/runs/smoke_cap_163"
```
