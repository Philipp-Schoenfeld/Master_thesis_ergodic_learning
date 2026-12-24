# 04 Aufräum- und Testprotokoll (W2a)

Stand 2026-12-19, Claude Code. Nur Testcode wurde geändert. Solver- und Modellnumerik ist unverändert; was dort
auffällt, steht unten als Befund. Ergebnisordner, DBs, `transfer/` und Checkpoints wurden nicht angefasst.
**Einzige Numerikänderung danach (20.12., #20):** harter Start-Pin in `svgd_batched.BatchedSvgd(Torch)`, siehe §4 F1
und `decisions.md`.

## 1. Werkzeug

- `pytest` fehlte in `.venv` und in allen anderen Pythons auf dem Rechner. Es wurde in `.venv` nachinstalliert
  (pytest 9.2.0). Begründung: Spec §7.4 verlangt `.venv/Scripts/python.exe -m pytest`. Die Entscheidung ist in
  `decisions.md` protokolliert.
- Aufruf immer mit `-p no:cacheprovider -p no:dash`. Das `dash`-Plugin in der venv gibt sonst eine
  Deprecation-Warnung aus, und der Cache-Provider legt `.pytest_cache/` im Repo an.

## 2. Audit der Testdateien auf Nebenwirkungen

Gesucht wurde nach `rmtree`, `os.remove`/`unlink`, `savefig`, `np.save`/`torch.save`, `sqlite3.connect`/`open_db`,
`makedirs` und festen `results/`-Pfaden in allen 46 `test_*.py` unter `thesis_architecture/`.

| Datei | Befund | Behandlung |
|---|---|---|
| `evaluation_full_matrix/test_svgd_convergence.py` (~54-78) | schrieb nach `results/selftest_dry_sun` (fester Name) und löschte den Ordner im `finally` per `rmtree`. Ein gleichnamiger echter Lauf wäre gelöscht worden. | **behoben:** Ein absoluter `--out_tag` im Temp-Ordner landet über `os.path.join(_here,'results',tag)` im Temp-Ordner. `rmtree` entfällt, Verbindung wird geschlossen. |
| `teacher_study/test_teacher_study.py` (~191-215) | schrieb nach `teacher_study/results/_selftest_<zeit>` und löschte per `rmtree`. Der Name ist eindeutig, bei einem Fehler blieb der Ordner aber liegen. | **behoben** wie oben (absoluter Temp-Tag, kein `rmtree`) |
| `evaluation_full_matrix/test_smoothness_comparison.py` (~158-178) | schrieb nach `results/_selftest_<zeit>` und räumte nie auf | **behoben** wie oben |
| `evaluation_full_matrix/test_smoothness_comparison_v2.py` (~101-117) | schrieb nach `results/_selftest_v2_<zeit>` und räumte nie auf | **behoben** wie oben |
| `evaluation_full_matrix/test_smoothness_comparison.py` (~135) | offene SQLite-Verbindung im `TemporaryDirectory` → `PermissionError` (WinError 32) beim Aufräumen unter Windows | **behoben:** `conn.close()` |
| `exploration_optimierung/policy/test_policy.py` (260, 410) | `test_richtlinien_ablage(tmp='.')` schrieb unter pytest `.pt`-Dateien ins aktuelle Verzeichnis. `test_ganze_kette(tmp)` scheiterte unter pytest (Fixture `tmp` fehlt). | **behoben:** pytest-Einstieg legt eigenen Temp-Ordner an, Rumpf in `_richtlinien_ablage`/`_ganze_kette`. `main()` unverändert im Verhalten. |
| `test_sinkhorn_metric.py` (~181) | öffnete die kanonische `ergodic_dataset_775.db` schreibbar (nur SELECT, aber kein Schutz) | **behoben:** explizit read-only per `file:...?mode=ro` (Spec 3a.12) |
| `ergodic_dataset_generator/test_*.py` (12 Dateien) | keine Tests, sondern Debug-Skripte mit Code auf Modulebene. Sie schreiben `test_korean.png`, `test_fonts2.png`, `test_lissajous.png`, `test_svgd.png`, `debug_init.png` ins aktuelle Verzeichnis. pytest würde sie beim Einsammeln ausführen. | nicht ausgeführt; Archiv-Vorschlag (§5) |
| `test_ias_logo_pipeline.py` | Experimentskript mit argparse (`--out_dir`), kein Test | nicht ausgeführt; Umbenennungs-Vorschlag (§5) |
| `evaluation_full_matrix/run_stress_test.py` | passt auf das pytest-Muster `*_test.py` und wird bei Verzeichnisaufrufen eingesammelt (Importfehler) | Hinweis: pytest nur mit expliziten Dateien aufrufen, nie mit Verzeichnis |
| alle übrigen | Ausgaben nur in `tempfile`/`mkdtemp` oder gar keine | ok |

**Altlasten, nicht gelöscht (Regel „nie Daten löschen“):** In `evaluation_full_matrix/results/` liegen 11 Ordner
`_selftest_*`/`_selftest_v2_*` (10.10.–16.12.2026) aus früheren Testläufen. Sie sind git-ignoriert und klein. Der
Nutzer kann sie löschen. Nach den Fixes entstehen keine neuen mehr; die Zahl war vor und nach dem Testlauf 11.

## 3. Testlauf

Wichtig zur Methode: Viele Tests sind als Skripte gebaut. Sie werden mit `python test_x.py` aus dem eigenen
Verzeichnis gestartet und setzen den `sys.path` selbst. `evaluation_full_matrix/` hat eine `__init__.py`. Ruft man
pytest vom Repo-Root aus auf, importiert es die Dateien deshalb als Paket, und `import mission_plane3d` scheitert. Im
selben pytest-Prozess verschmutzen sich die Dateien außerdem gegenseitig den `sys.path`: `obstacles` wird dann aus
`3D_ergodic_learning/` geladen. Deshalb lief **jede Datei in einem eigenen Prozess**, bei Bedarf mit dem
Dateiverzeichnis als Arbeitsverzeichnis, und Skript-Tests zusätzlich nativ.

| Suite / Datei | Ergebnis | Dauer | Bemerkung |
|---|---|---|---|
| `exploration/common/test_adam_svgd.py`, `test_sun_sinkhorn.py`, `test_tsvec_svgd.py` | **17/17 ok** | 96 s | pytest vom Root |
| `evaluation_full_matrix/test_mission_eval.py` | **3 von 10 Prüfungen scheitern** (F1, F2 numerisch, F3 veraltet); 7 ok inkl. der Missionen mit echtem CFM- und `selfsup`-Checkpoint | ~140 s | die 5 `tmp`-Tests nur nativ lauffähig (pytest: Fixture `tmp` fehlt) |
| `evaluation_full_matrix/test_plane3d.py` | 8/8 ok | 4 s | nur aus dem eigenen Verzeichnis |
| `evaluation_full_matrix/test_plane_obstacles.py` | 7/7 ok | 10 s | dito |
| `evaluation_full_matrix/test_surface3d.py` | 5/5 ok | 17 s | dito |
| `evaluation_full_matrix/test_smoothness_comparison.py` | 5/5 ok (vorher 1 Fehler) | 23 s | WinError-32-Fix |
| `evaluation_full_matrix/test_smoothness_comparison_v2.py` | 4/4 ok | 55 s | |
| `evaluation_full_matrix/test_svgd_convergence.py` | ok (pytest + nativ) | 15 s | Fix 3a.1 |
| `evaluation_full_matrix/test_svgd_inference.py` | nativ **ok** | – | pytest: Fixture `base` fehlt (Skript-Stil) |
| `evaluation_full_matrix/test_workspace_obstacles.py` | 12/12 ok | 150 s | allein; im gemeinsamen Prozess `sys.path`-Kollision |
| `phase01_multisolver/test_phase01_multisolver.py` | 16/16 ok | 6 s | |
| `stageA_model_probes/test_db_quality_probe.py`, `test_stageA_probes.py` | 5/5, 8/8 ok | 11 s | |
| `research_2026_12/tests` (unittest) | 4/4 ok | <5 s | |
| `teacher_study/test_teacher_study.py` | 10/10 ok | 30 s | nach Fix |
| `exploration_optimierung/policy/test_policy.py` | 11/11 ok (pytest), nativ ok | 16 s | nach Fix |
| `test_sinkhorn_metric.py` | nativ ok | – | nach Fix |

Nicht ausgeführt, weil nicht im W2a-Umfang und ohne geänderten Code: `solver_init_study/`, `exploration/test_exploration.py`,
`exploration_optimierung/test_smoke.py`, `ergodic_validation/`, `exploration_3d/`, die übrigen Root-Tests. Das holt W2b
beim Gegentest nach.

## 4. Befunde (vorbestehend, Numerik nicht angefasst)

- **F1 (wichtig für RQ2/W4-0): Gebatchtes numpy-SVGD weicht mit Start-Pin vom Einzel-Refiner ab.**
  `test_mission_eval.test_solvers`: `svgd_batched.BatchedSvgd(B).run(..., start)` gegen
  `SvgdRefiner(backend='tsvec').refine(..., start=...)` ergibt max|Δ| = 0,303 (Toleranz 1e-6). Ohne Start-Pin stimmen
  beide überein (5,8e-8). Eine der beiden Implementierungen behandelt den Start-Pin anders.
  `svgd_refine.py` wurde zuletzt am 04.11. geändert, `svgd_batched.py` am 16.12. (dort nur das
  `arclen_weights`-Flag in der Torch-TSVEC-Klasse, das betrifft `BatchedSvgd` nicht). Die Ursache ist noch offen.
  Folge: Missionen und Konvergenzläufe mit Start-Pin über den Batch-Pfad sind nicht bitgleich zum Referenz-Refiner.
  **W3-1/W4-0 dürfen keine Äquivalenz annehmen.** Die Ursache sollte vor E1.1 per Bisektion geklärt werden;
  Folgeaufgabe angelegt.
  **Geklärt und behoben (#20, 20.12.2026, Claude Code):**
  - *Ursache:* Commit `a02ef782` (04.11.2026) hat in `exploration/common/svgd_refine.py` (Zweig `tsvec`,
    Zeilen ~254-255, ~271, ~280-288) einen **harten** Start-Pin eingeführt: `init[:, 0, :] = start` und
    `svgd_engine.run_svgd_numpy(..., pin_first=start)`. Das setzt Kontrollpunkt 0 jedes Partikels vor der
    ersten Iteration und nach jedem geclippten Adam-Schritt auf den Start (`SE3_SVGD/svgd_engine.py:472-496`).
    `svgd_batched.BatchedSvgd`/`BatchedSvgdTorch` stammen vom 02.10. (`3d4ef167`) und hatten nur den weichen
    `W_START`-Strafterm. Sie wurden beim Pin-Wechsel nicht nachgezogen. Bis zum 04.11. waren beide Pfade gleich,
    der Test war damals korrekt.
  - *Nachweis:* Derselbe Batch-Loop mit hartem Pin reproduziert die Referenz auf 4,2e-14, weich auf 0,303
    (Sonde auf der CPU).
  - *Beabsichtigtes Verhalten: harter Pin.* Das ist die Projektkonvention seit dem 22.10. (`TsvecSvgd`,
    Docstring `svgd_batched.py` bei `BatchedTsvecSvgdTorch`), dem 04.11. (`SvgdRefiner`), im Datengenerator
    (`generate_dataset_adam_svgd.solve_pinned`) und in `solver_unroll.pin_first`. Ohne harten Pin driftet Punkt 0, und der harte
    Snap am Ende (`MissionSet.execute`) erzeugt einen Knick.
  - *Fix:* `BatchedSvgd(B, start_pin='hard')` und `BatchedSvgdTorch(..., start_pin='hard')`. Standard ist `'hard'`
    (wie die Referenz). `'soft'` reproduziert das alte Verhalten für die Oktober-Archive. `test_mission_eval.test_solvers`
    besteht jetzt (5,8e-8 mit und ohne Pin), dazu kommt ein neuer Test der beiden Modi.
  - *Betroffen sind nur Aufrufer von `BatchedSvgd(Torch).run` mit `start`:* `run_mission_eval.py` und
    `run_mission_eval_budget_matched.py` mit `--refiner tsvec` (und `li_se3`, das dort ebenfalls in
    `BatchedSvgdTorch` landet; vorbestehende Eigenheit, nicht geändert) sowie `teacher_study` mit Solver `gui_adam`.
    **Archivierte Ergebnisse:** Alle Läufe dieser Pfade sind älter als der 04.11.
    `results/{mission_eval_20261006, mission_active_exploration_20261020, mission_ae_test*_20261020, smoke_ae_cluster,
    smoke_active_tsvec}` stammen vom 09.–21.10., `teacher_study/results/full_20261024` vom 24.10. Sie waren zu ihrer Zeit
    gleich zur Referenz, und ihre Zahlen bleiben gültig. Ein Rerun bräuchte `start_pin='soft'`.
    `run_mission_eval` hasht `svgd_batched.py` im Code-Digest und verwendet alte Missionssätze deshalb nicht wieder.
    **Nicht betroffen:** Die Programm-Runner W3-1 (`run_blind_missions`, AdamSvgd), W4-0
    (`run_prior_quality`/`time_end_to_end`/`build_reference`: AdamSvgd, TsvecSvgd, `sun_refine.run_batch`),
    `sample_annealed_mission`, `run_exploration_comparison` und `run_phase2_pilot` (`BatchedTsvecSvgdTorch`/`BatchedSunTorch`).
    Ebenso nicht betroffen: `run_smoothness_comparison_v2`/`run_init_comparison` (`start=None`) und Datengenerator und
    Wegpunktstudien (eigene Schleife, nur `energy_grad`). Laufende E1.1-/E2.x-Ketten bleiben unberührt. `svgd_batched.py`
    steht in keinem Forschungs-Fingerprint, und die genutzten Klassen sind unverändert.
- **F2 (klein): Gebatchter Sun weicht vom Einzel-Sun um 2,85e-4 ab** (Toleranz 1e-5), auf CUDA. Wahrscheinlich
  float32-/GPU-Reihenfolge-Rauschen, möglicherweise auch eine kleine Kopplung. Gehört zur selben Klärung wie F1.
  **Geklärt (#20): float32-Rundung abhängig von der Stapelgröße, keine Kopplung.** Sonde (JAX auf der CPU, float32): Kandidat 0
  ist **bitgleich**, egal welche Partner im Stapel liegen. Ein Stapel der Größe 1 gleicht dem Einzel-Refiner
  (5,8e-8, nur der float32-Cast des Logs). Gegenüber C=3 beträgt die Abweichung schon nach Iteration 1 2,8e-6
  und schwankt danach ohne systematisches Wachstum zwischen 1e-5 und 3e-4. XLA kompiliert für verschiedene
  `vmap`-Größen verschiedene Kernel. Die Testerwartung (1e-5 gegen C=3) war zu eng. `test_sun_solver` prüft jetzt (a)
  Stapel der Größe 1 gleich Einzelaufruf < 1e-6, (b) Partnerunabhängigkeit bitgleich, (c) voller Stapel innerhalb von 1e-3. Besteht.
  Folge für Auswertungen: Sun-Ergebnisse hängen in der 4. Nachkommastelle der Kontrollpunkte von der Stapelgröße ab.
  Für gepaarte Vergleiche ist das irrelevant, solange Methoden im selben Lauf nicht unterschiedlich gestapelt werden.
- **F7 (neu, #20, vorbestehend, flaky): Nativer Absturz 0xC0000005 in `ast.parse`** in
  `run_mission_eval.code_digest()` (Zeile ~169, aufgerufen in `main` Zeile ~1100) beim Start der Test-Missionen.
  Er trat in 2 von 5 Läufen auf, jeweils in einem anderen Test, bei ~4 GB freiem RAM, während E1.1 lief. Wiederholt bestand
  jeder Test. Der Absturz liegt vor jeder SVGD-Rechnung und hat mit F1 nichts zu tun. Bei Bedarf mit `PYTHONFAULTHANDLER=1`
  diagnostizieren. Nicht geändert.
- **F3 (veralteter Test):** `test_mission_eval.test_plots` erwartet 8 Pfadbilder. `plot_mission_eval.py --paths`
  erzeugt inzwischen 12, nämlich für alle 6 bekannten Methoden (`cfm, ebm, heuristic, linear, random_walk, selfsup`)
  × 2 Bedingungen, auch wenn der Lauf nur 4 davon enthält. Entweder ist die Testerwartung veraltet, oder der Plotter
  erzeugt leere Bilder für fehlende Methoden. Nicht geändert.
- **F4 (Testinfrastruktur):** Die Testdateien sind nicht pytest-fähig vom Repo-Root aus (Paket-Import,
  `sys.path`-Kollision zwischen 2D- und 3D-`obstacles`, Skript-Funktionen mit Parametern). Vorschlag für W2b: eine
  `conftest.py` je Verzeichnis oder ein kleiner Runner `research_2026_12/run_all_tests.py`, der jede Datei in einem
  eigenen Prozess aus ihrem Verzeichnis startet. Außerdem pytest so konfigurieren, dass es nur `test_*.py` einsammelt
  (`python_files = test_*.py`).
- **F5:** `run_stress_test.py` wird von pytests Standardmuster erfasst; beim Import wird `run_exploration_comparison`
  verlangt. Harmlos, solange pytest nur mit Dateilisten läuft (siehe F4).
- **F6 (W3-0, 2026-12-19, behoben für neuen Code): `mode=ro` allein schützt WAL-Datenbanken nicht vor Beifang.**
  Gemessen mit SQLite 3.45.3: Öffnet man eine DB im WAL-Modus über `file:...?mode=ro`, legt SQLite trotzdem
  `-shm` und `-wal` neben der Datei an und lässt sie liegen. Die Haupt-DB bleibt bytegleich, aber im Archiv
  entstehen neue Dateien. In `transfer/` liegen 396 solche Dateien: 123 mit Datum 2026-12-19 (vermutlich vom
  W0a-Inventar mit dem alten `open_ro`; die `-wal` darunter sind 0 Byte), der Rest stammt vom Entpacken am
  15.12. bzw. aus November. 6 `-wal`-Dateien vom 15.12. sind **nicht leer** (je ~4,3 MB, Cluster-Shards mit noch
  nicht eingecheckten Seiten, z. B. `depletion_A_eta0_sun/shards/none_known__eid__cfm.db-wal`); diese Seiten
  gehören zu den Daten.
  - Fix: `research_2026_12/ro_db.py` erkennt WAL am Dateikopf. Ohne nicht-leere `-wal` öffnet es mit
    `mode=ro&immutable=1` (keine Beifang-Dateien). Mit nicht-leerer `-wal` kopiert es DB und `-wal` in einen
    Temp-Ordner, checkpointet dort und öffnet die Kopie read-only. `inventory_archive_dbs.open_ro` nutzt jetzt
    `ro_db`. Tests belegen für beide Fälle: Schreiben scheitert, Ordnerinhalt unverändert. Echte Prüfung am
    genannten Shard: über die Kopie gelesen, Ordner unverändert.
  - **Nicht gelöscht** (Datenregel). Die 0-Byte-`-wal` und die `-shm` vom 2026-12-19 kann der Nutzer entfernen, wenn
    er will; sie sind harmlos. Die nicht-leeren `-wal` vom 15.12. **nicht** löschen.

## 5. Vorschläge für Archiv-Verschiebungen (W2b, nur `git mv`, nichts löschen)

| Pfad (getrackt) | Grund | Vorschlag |
|---|---|---|
| `fix_all_runners.py`, `fix_bash.py`, `fix_run_str.py` (Root) | Einmal-Skripte, die per Regex Runner/Bash-Skripte umschreiben; bereits angewandt | `archive/one_off_fixes/` |
| `scratch_plot_grid.py` (Root), `thesis_architecture/ergodic_dataset_generator/scratch_organic.py` | Notizblock-Skripte | `archive/scratch/` |
| `thesis_architecture/ergodic_dataset_generator/test_{crash,drawn,fonts,fonts2,init,inverse,inverse2,lissajous_init,lqrax,pid,svgd_init,viz}.py` | Debug-Skripte ohne Asserts, Nebenwirkungen beim Import, irreführend als Tests benannt | `archive/dataset_generator_debug/` (Umbenennung in `debug_*.py` wäre die Alternative) |
| `thesis_architecture/test_ias_logo_pipeline.py` | Experiment, kein Test | umbenennen in `run_ias_logo_pipeline.py` (Imports prüfen) oder archivieren |
| `.~lock.Meeting_14_August.odp#` (Root) | LibreOffice-Lock-Datei, versehentlich getrackt | `git rm --cached` + `.gitignore`-Zeile `.~lock.*` (Datei bleibt lokal) |
| getrackte Logs: 1 364 `.log/.out/.err` (u. a. 321 in `evaluation_full_matrix/`, 197 in `evaluation_full_matrix/cluster_logs/`, 165 in `thesis_architecture/`, 86 in `3D_ergodic_learning/slurm_logs/`) | SLURM-Ausgaben im Arbeitsbaum, erschweren die Navigation | Top-Level-Logs aus `thesis_architecture/` (68 `.err`, 90 `.out`, 7 `.log`) nach `archive/slurm_logs/thesis_architecture/`; vorhandene `cluster_logs/`-Ordner lassen |
| Root: `Meeting*.pptx/.pdf/.odp`, `meeting_notes.odt` | Besprechungsunterlagen | nach `docs/meetings/` (oder lassen; geringe Priorität) |
| Root: `master_benchmark.py`, `visualize_interactive.py`, `visualize_splines.py`, `plot_coordinate_systems*.py`, `run_all_shapes.sh`, `erzeuge_*.ps1` | ältere Einstiegspunkte, Zuordnung zu einer RQ unklar | vor dem Verschieben auf Referenzen prüfen (`grep` in Bash-Skripten und Doku); im Zweifel lassen |
| Root: `character_trajectories*.json/.db`, `ergodic_dataset_improved.db`, `stein_coverage_results.db` | getrackte Daten | **nicht anfassen** (Datenregel); nur im Index erwähnen |

Einstiegspunkte je Forschungsfrage (Grundlage für `README_entry_points.md` in W2b): RQ1
`evaluation_full_matrix/sample_annealed_mission.py`, `run_exploration_comparison.py`, `phase01_multisolver/run_phase2_pilot.py`;
RQ2 `phase01_multisolver/run_phase0*/run_phase1_init_sensitivity.py`, `run_svgd_convergence.py`, `solver_init_study/`;
Glätte `run_smoothness_comparison_v2.py`; Visualisierung `visualize_checkpoint.py`; neue Arbeit
`research_2026_12/`. Die Befehle prüft W2b gegen argparse.

## 6. Durchgeführt in W2b (2026-12-19, Claude Code)

**Archiv-Verschiebungen (nur `git mv`, Begründung je Datei in `archive/README.md`):**
- `fix_all_runners.py`, `fix_bash.py`, `fix_run_str.py` → `archive/one_off_fixes/`
- `scratch_plot_grid.py`, `ergodic_dataset_generator/scratch_organic.py` → `archive/scratch/`
- die 12 Debug-Skripte `ergodic_dataset_generator/test_*.py` → `archive/dataset_generator_debug/debug_*.py`
  (umbenannt, damit pytest sie nicht mehr einsammelt und ausführt)
- `.~lock.Meeting_14_August.odp#` per `git rm --cached` aus dem Index (Datei bleibt lokal, `.gitignore` deckt sie ab)

Vor jeder Verschiebung: `grep` über `*.py`, `*.bash`, `*.sh`, `*.md` (ohne Logs) – keine Referenzen.

**Bewusst nicht verschoben** (Begründung in `decisions.md`): `test_ias_logo_pipeline.py` (unet2-Dokumente und
unet2-Worktree bearbeiten ihn → Konflikt), die SLURM-Logs in `thesis_architecture/` (ein `rsync`-Pull würde sie
wieder anlegen), Meeting-Dateien, ältere Root-Einstiege, getrackte Daten.

**Einstiegsindex:** `thesis_architecture/README_entry_points.md` – je RQ die kanonischen Skripte mit einem
Beispielbefehl. Alle Flags wurden am 2026-12-19 gegen die echte `--help`-Ausgabe der 13 Skripte geprüft.

**Test-Runner (F4):** `thesis_architecture/research_2026_12/run_all_tests.py` startet jede gepflegte Testdatei im
eigenen Prozess aus ihrem Verzeichnis. Je Datei steht im Manifest der Modus `pytest`, `native` oder `functions`. Der
Modus `functions` ruft jede `test_*`-Funktion einzeln auf, mit gemeinsamem Temp-Ordner für den Parameter `tmp`.
`known-fail` gilt nur, wenn genau die bekannte Fehlermenge scheitert. Tests: `research_2026_12/tests/test_run_all_tests.py`
(7/7). Nicht im Manifest: `exploration/test_mujoco_tex_isolated.py` (MuJoCo-GUI-Shim, kein Test) und
`test_ias_logo_pipeline.py` (Experiment).

**Neue Befunde aus dem Gesamtlauf und ihre Behebung (nur Testcode bzw. Runner-Manifest):**
- `test_solver_unroll.py`: 3 von 12 Tests scheiterten unter Windows. Ursache: `git show HEAD:<pfad>` bekam
  Backslash-Pfade (Exit 128). Behoben: Pfad mit `/` und UTF-8 beim Lesen und Schreiben. Danach 12/12 ok. Die Tests
  vergleichen den aktuellen Code mit der committeten Fassung; an der Numerik ist nichts geändert.
- `test_obstacle3d.py`, `test_dichte_dedup.py`, `test_ergodic_energy_port.py`, `test_length_freqs.py`,
  `test_obstacle_grad.py` sind Skripte ohne pytest-Funktionen. Unter pytest kommt „no tests ran“ bzw. ein
  argparse-Abbruch. Nativ bestehen alle; sie stehen jetzt als `native` im Manifest.

**Gesamtlauf** (`run_all_tests.py`, 33 Dateien; Basislauf vor den Verschiebungen, Wiederholung danach):

| Ergebnis | Dateien |
|---|---|
| ok | alle 32 übrigen, darunter die bisher nicht gelaufenen `solver_init_study` (ok), `exploration/test_exploration` (7/7), `exploration_optimierung/test_smoke` (nativ ok), `ergodic_validation`, `exploration_3d/test_obstacle3d`, `test_compare_svgd_variants`, `test_svgd_iters_reward`, `test_sinkhorn_metric` |
| known-fail | `test_mission_eval.py`: 7 bestanden, 3 gescheitert (`test_solvers` F1, `test_sun_solver` F2, `test_plots` F3), wie in W2a. **Seit #20 (20.12.): nur noch `test_plots` (F3) bekannt gescheitert; `KNOWN_FAILS` in `run_all_tests.py` angepasst** |

Nach den Verschiebungen wurden die Gruppe `fast` (25 Dateien) und `test_mission_eval` erneut ausgeführt: alles
unverändert grün bzw. bekannt. Die Gruppe `slow` (Adam/Sun/TSVEC, smoothness_v2, workspace_obstacles, test_smoke,
test_exploration) lief nur im Basislauf vor den Verschiebungen. Keine dieser Dateien importiert eine verschobene
Datei (`grep`). Damit sind gegenüber W2a keine neuen Fehler aufgetreten.

## 7. Unabhängiges Review (W2r, 2026-12-24, Antigravity)

- **Urteil:** `approve` ([reviews/w2_cleanup_review_r1.md](reviews/w2_cleanup_review_r1.md), Nichtautor von W2a/W2b).
- **Geprüft:** Keine Solver-/Modellnumerik in `b9e61336e`/`5f5e20ef5` geändert; alle 17 Archiv-Umzüge per `git mv` mit erhaltener Historie und 0 aktiven Referenzen; Lock-Datei aus dem Index ohne lokale Löschung; `ergodic_dataset_775.db` liegt im Rollback-Journal-Modus (`bytes[18:20] = (1, 1)`), sodass `mode=ro` in `test_sinkhorn_metric.py` keinen WAL-Beifang erzeugt; alle 13 Skripte in `thesis_architecture/README_entry_points.md` bestehen `--help` mit sämtlichen Beispiel-Flags; `test_run_all_tests.py` (7/7), `test_svgd_convergence.py` (1/1, Verzeichniszahl unter `evaluation_full_matrix/results/` unverändert 170), `test_policy.py` (11/11) und `test_solver_unroll.py` (12/12) bestehen.
- **Reproduktionshinweis (m3):** `test_policy.py` und `test_solver_unroll.py` arbeiten rein auf `device='cpu'`, lösen aber unter Windows-PyTorch bei gesetztem `CUDA_VISIBLE_DEVICES=-1` im CPU-Backward eine native Zugriffsverletzung (`0xC0000005`) aus; ohne Maskierung der GPU-Variable laufen beide Suiten sauber durch.
- **Nachtrag (m2):** `thesis_architecture/README_entry_points.md` wurde um die gegen `--help` geprüften neuen `research_2026_12/`-Einstiegspunkte ergänzt; das Manifest in `run_all_tests.py` (m1, Stand W2b/W3-0 mit 7 frühen `research_2026_12`-Tests) bleibt bis zum Ende der laufenden GPU-Ketten unverändert.
