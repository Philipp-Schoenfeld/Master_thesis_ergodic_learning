# W3-0r-2 · Unabhängige Prüfung durch Codex am 20.12.2026

**Urteil – approve** für die sieben Bibliotheksmodule im registrierten Protokoll. Autor und Erstprüfer war Claude Code. Geprüft wurden Runde 1, die Änderungen aus 91cc0071 und der Stand a5a8bec2. Keine blockierenden oder wesentlichen Implementierungsbefunde. Die Auswertungspflichten M1 und M2 bleiben bestehen.

## Gegenprüfung

| Modul | Befund |
|---|---|
| belief_metrics | Beide Dichten werden bei null geklippt und normiert, bei Nullmasse uniform gesetzt und mit 0,001 Uniformanteil gemischt. KL(Wahrheit ‖ Belief) und KL(neu ‖ alt) sind getrennt. RMSE nutzt das rohe Mittel. Die Varianzsumme ist Σ sd². |
| joint_info_gain | Die Blockdeterminante von K+σ²I zerfällt in alte Determinante und Schur-Komplement. Der halbe Logquotient abzüglich n_neu log σ ergibt die bedingte Information in Nat. Beide GP-Klassen quadrieren noise. Bei AK muss derselbe eingefrorene Kernel in beiden Termen stehen. Das ergibt eine modellbedingte Größe je Runde, keine gemeinsame Information über wechselnde Fits. |
| recovery | Das Ereignis beginnt nach der letzten Unterschreitung, sofern der Endwert die Schwelle erreicht. Ein früher Abbruch bleibt primär ohne Ereignis, selbst nach Ersttreffer. RMDT setzt dann τ ein. KM zählt gleichzeitig Zensierte im Risikosatz und integriert die rechtsstetige Treppe. Bei fehlender Nachbeobachtung bis τ ist das Fortführen des letzten KM-Werts eine Annahme. |
| stats | Gleiche Schlüssel vor Differenzbildung, dann Mittel je Basisform. Bootstrap zieht ganze Cluster mit Zurücklegen. Für gleiche Formgewichte vorab aggregieren, auch A und greek_upper_0. Wilcoxon entfernt Nullen, bei ausschließlich Nullen p=1. Holm nutzt kumulative Maxima und Rücksortierung. Vorzeichenwechsel bis 16 Einheiten vollständig, darüber Monte Carlo mit +1. |
| horizons und rng_streams | Doppelte Distanzen behalten den letzten Wert. Außerhalb der Strecke fehlt der Wert. Messraster über Rundengrenzen fortgesetzt, Maske bis einschließlich D. Getrennte Ströme, Messrauschen über Index und Block reproduzierbar, unabhängig von Planeraufrufen. |
| ro_db | Statische WAL-Archive ohne offene WAL-Daten werden immutable gelesen. Nichtleeres WAL führt zur privaten Kopie mit Checkpoint. Der Fallback kopiert auch das Rollback-Journal. Schreibtests und Test mit ausstehenden WAL-Seiten bestanden. |
| fingerprint | Fremde Ordner und geänderte Identitäten werden vor dem Schreiben abgewiesen. Git-Stand ist Provenienz. Den Vergleich bestimmen Konfiguration und explizit übergebene Code- und Checkpoint-Dateien. |

**Kleine Hinweise.** Das Horizontgitter rundet D_max/Schritt auf eine ganze Zahl. Bei künftigen nicht teilbaren Schritten den Endpunkt explizit prüfen, sonst droht künstliche Zensierung. Für 60/1 passt das Gitter. Bei Wilcoxon auch n_nonzero berichten, da small_n die Gesamtzahl beurteilt. Negative Masse, rohen RMSE und α-Sensitivität wie in Runde 1 ausweisen.

## AK-Replay und Tests

Aus dem Projektstamm in PowerShell mit ausgeblendeter GPU und einem Rechenthread je Bibliothek

```powershell
$r = 'thesis_architecture/research_2026_12'
$d = 'Kontext/2026-12-19_autonome_forschung'
$db = (Get-ChildItem transfer/15_12_26 -Recurse -Filter '*stress_active_ak_nets.db')[0]
.venv/Scripts/python.exe $r/replay_belief_metrics.py --db $db.FullName --shape stress_islands_k2_s0 --out_csv $d/bench/replay_ak_nets_r2.csv
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider $r/tests/test_research_lib_io.py $r/tests/test_research_lib_metrics.py $r/tests/test_replay_belief_metrics.py
```

41 Tests bestanden, eine Dash-Warnung. [CSV](../bench/replay_ak_nets_r2.csv) mit sechs Läufen zu je fünf Runden plus Prior. Hellinger sank von 0,854 auf 0,386–0,482, KL zur Belief-Dichte von 3,183 auf 0,463–0,766 Nat und die Varianzsumme von angenommenen 4096 auf 5,38–15,36. Größte absolute RMSE-Abweichung zum Archiv 2,21 × 10⁻⁶. Dies prüft die Dekodierung einer Form. Gemeinsame Information lässt sich aus den Randverteilungen allein nicht prüfen.

Vor der ersten Abfrage und nach dem CLI-Lauf waren Dateinamen, Größen, mtime_ns und SHA-256 im Archivordner identisch (DB, SHM, leeres WAL). connection_info bestätigte immutable. SHA-256 der DB war `457c15bfe603e87d6a2d0cc81338df0c0e4631c6aaafbe7187401c2c94fdee1b`.

## Ergänzendes unabhängiges Review zu #20

**Approve** für a5a8bec2. NumPy und Torch setzen den ersten Kontrollpunkt vor der Schleife und nach jedem begrenzten Update. Der protokollierte Fit bei Schritt null bleibt unverändert. Ohne Start oder im Modus soft entfällt das Überschreiben. Der neue Sun-Test kontrolliert die gelockerte Stapeltoleranz durch einen Einzelvergleich und einen Partnerwechsel.

In thesis_architecture/evaluation_full_matrix lief auf CPU `../../.venv/Scripts/python.exe -c "import test_mission_eval as t; t.test_solvers(); t.test_sun_solver()"` erfolgreich. Maximalabweichung NumPy mit und ohne Start 5,8 × 10⁻⁸, Sun einzeln 5,8 × 10⁻⁸ und im Dreierstapel 2,9 × 10⁻⁴. Partnerwechsel ließ Kandidat 0 bitgleich. Keine erneute CUDA-Prüfung während E1.1.
