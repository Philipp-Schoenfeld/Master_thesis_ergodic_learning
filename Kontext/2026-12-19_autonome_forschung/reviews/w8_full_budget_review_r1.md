# Review #49 – W8.3b Volltraining: Planer, Kette, sbatch-Option (Runde 1)

- **Prüfer:** Claude Code (Nichtautor: `w8_full_budget.py`, `test_w8_full_budget.py`, `sbatch_w8_full.bash` und `runs/logs/w8_full_chain.ps1` stammen von Codex, Sitzungen 64–69; Claude Code hat sie nur in 273577fb committet). Die Aufgabe nannte Antigravity, Relay hat sie Claude Code zugewiesen; Claude Code ist an diesen Dateien kein Autor, die Unabhängigkeit ist also gegeben.
- **Datum:** 21.12.2026, 18:00 MEZ
- **Geprüft gegen:** `06_w8_plan.md` §2 (Snapshots, Kosinus-Horizont), §4.4–4.5 (Auswahl, volle Budgets), `decisions.md` 21.12. 17:01 (#34) und 17:04 (#35); Code `w8/train_w8.py`, `w8/trainer.py` (Resume, Meilensteine, EMA), `w8/eval_w8.py` (Ausgabeordner, Fingerprint, Fortsetzen), `fingerprint.py`.
- **Urteil: freigegeben nach Korrekturen** (F1–F3 behoben, F4–F7 als Hinweise). Kein blockierender Befund an Numerik oder Auswertung.

## Geprüft und in Ordnung

| Punkt | Befund |
|---|---|
| Seed-42-Fortsetzung | `max_updates` ist weder im Fingerprint (`run_config` entfernt es) noch in der Rezeptprüfung beim Resume (`W8Trainer.resume`). Kosinus-Horizont 180 × 666 = 119 880 gilt auch im Screening. Ein Screening-Lauf (13 320) läuft daher mit `--max_updates 119880 --resume` nahtlos weiter, inklusive Optimierer-, Scheduler-, EMA- und RNG-Zustand sowie Permutation. `expected_identity` baut dieselbe Identität wie `train_w8.main`, einschließlich `analyze_e27.py` für TR1. Der End-to-End-Test mit einem echten `train_w8`-Lauf bestätigt „continue_screening“ und bei Codeänderung „fresh_after_mismatch“ in `<name>-s42-full`. |
| Fingerprints | Training: Konfiguration ohne `max_updates`, DB-SHA, alle `w8/*.py` und Modell-Dateien. Auswertung: eigener Fingerprint je Ausgabeordner mit `train_fingerprint`, Gitter-Hashes und Protokoll. Prüfung der Snapshot-SHA beim Fortsetzen (`Snapshot changed since previous evaluation`). |
| EMA-Snapshots | `Recipe.ema_snapshot_steps = (13320, 119880)`, `state('snapshot')` speichert die EMAs genau dort. `eval_w8.load_weights` bricht bei fehlender EMA ab, statt still Rohgewichte zu nehmen. Das ist getestet. |
| Trennung Screening/Voll | Die drei Endauswertungen schreiben in `eval/VAL_full_<w>_final`. Die Screening-Datei `eval/VAL_full_raw/rows.csv` (Quelle von Q) bekommt keine Zeilen von u119880. Die reduzierte Lernkurve setzt den Screening-Ordner fort (gleicher Fingerprint, fertige Zeilen werden übersprungen). |
| Vollständigkeit der Panels | `validate_panel` verlangt genau die 25 VAL-Namen, passenden Lauf, Kandidaten, Referenz, Gewichte, Snapshot 119 880, Budgets 25/200 und endliche positive Q-Werte in allen vier Spalten. `aggregate_seeds` mittelt je Form arithmetisch über alle drei Seeds, lässt unvollständige Formen sichtbar weg (nie Mittel über weniger Seeds), fasst A/greek_upper_0 gleichgewichtet zusammen und nimmt den Median über 24 Einheiten, wie in decisions.md 17:01 vereinbart. Der Seed-Parser verarbeitet `-s42-full` korrekt (getestet). |
| Auswahlvalidierung | frozen, Seeds genau 42/43/44, BB0 Pflicht, 4–5 Einträge, keine Duplikate, eine gemeinsame Referenz für Achsenvarianten, Auflösung über `candidates.resolve`. |
| Reihenfolge | Seed-major, Seed 42 zuerst, damit Teilergebnisse über die Kandidaten balanciert bleiben. |
| Fehlerweitergabe | Exit-Codes von `train_w8`: 0 fertig, 75 Zeitbudget, 130 Signal, sonst Absturz mit Fortsetzen nach 30 s (höchstens 40 Aufrufe). Fehlgeschlagene Jobs und Auswertungen erscheinen in `w8/full_status.jsonl`, die Kette endet dann mit Exit 1. `Invoke-Py` hält Python-Ausgaben aus dem Rückgabewert heraus, und ein fehlender Exit-Code wird zu −999. |
| GPU-Vorrang | Vor jedem Aufruf wartet die Kette auf `gpu_queue/*.request` und auf laufende Runner. Das Muster erfasst `w8.train` und `eval_w8`, aber nicht den eigenen `w8_full_budget`-Planeraufruf. |
| sbatch-Option | Nur `sbatch` (nie `srun bash …`), `-t 3-00:00:00`, kein `-p`, `--signal=SIGTERM@120`, `srun --unbuffered`, `%3` für das 3-GPU-Limit, VRAM-Constraint statt Typ. Trainingsbudget 4080 min lässt ≈ 4 h für die vier Auswertungen. Bei erneutem Einreichen nach dem Training läuft `--resume` ohne Updates durch, der Snapshot wird auf Gleichheit geprüft, und die Auswertungen setzen fort. Trockenlauf und `bash -n` sind getestet. |

## Befunde

**F1 (major, behoben) – Codeänderungen während der Kette.** Jede Änderung an einer fingerprinteten Quelle (`w8/*.py`, die Modell-Dateien, für die Auswertung zusätzlich `solver_adapters.py`, `model_registry.py`, `adam_svgd.py`) macht alle unfertigen Läufe unfortsetzbar (`IncompatibleResumeError` in `prepare_run_dir`). Die alte Kette hätte das als Absturz gewertet: bis zu 40 Wiederholungen, dann „failed“. Der nächste Job hätte mit dem neuen Code frisch begonnen, sodass die Seeds eines Kandidaten unbemerkt verschiedene Codestände gehabt hätten. Das Risiko ist konkret: #51 (Antigravity-Review BB4–BB8), #52 (GF4-Köpfe, `variants.py`/`formulations.py`) und #53 (TR1, `data.py`) ändern genau diese Dateien.
*Korrektur:* `w8_full_budget.py codehash` bildet einen Hash über alle Trainings- und Auswertungsquellen. Das Modul liegt außerhalb von `w8/`, sodass der Fingerprint unverändert bleibt. Die Kette nimmt den Hash einmal beim Start und hält vor jedem Trainings- und Auswertungsaufruf mit Exit 4 und Statuszeile `code_guard` an, wenn er sich geändert hat. Zwei neue Tests prüfen das.
*Folgeregel (decisions.md):* Fingerprintete W8-Quellen werden nicht geändert, solange eine W8-Trainingskette Läufe offen hat. Das gilt auch für die bereits wartende `w8_screen_chain.ps1`, die diesen Schutz nicht hat. Fixes landen vor dem Öffnen ihres Gates oder nach ihrem Ende. Zwischen Screening und Volltraining sind sie erlaubt, kosten dann aber die Seed-42-Fortsetzung: Der Planer wechselt korrekt auf `-s42-full`, also etwa 11 % mehr Rechenzeit je Kandidat.

**F2 (minor, behoben) – Exit 0 ohne Endsnapshot.** `train_w8` gibt 0 zurück, sobald `step >= stop_at` mit `stop_at = min(max_updates, horizon)`. Wäre der Horizont durch ein abweichendes Epochenmaß kürzer als 119 880, hätte die Kette den Lauf als fertig gewertet und dreimal erfolglos `--snapshots 119880` ausgewertet. Jetzt gilt der Lauf bei Exit 0 nur als fertig, wenn `snapshots/u119880.pt` existiert, sonst wird er als fehlgeschlagen gemeldet. Nachgemessen mit dem Standardrezept: 6816 Trainingszeilen × 25 Kopien / Minibatch 256 ergibt 666 Updates je Epoche, der Horizont beträgt also genau 119 880. Der Schutz greift nur bei künftigen Rezeptänderungen (`--copies`, `--mini_batch`).

**F3 (minor, behoben) – Speicherplatz.** decisions.md 17:01 verlangt eine neue Speicherrechnung vor jedem Vollstart. Die Kette prüfte das nicht: 14 Snapshots plus Checkpoint je Lauf, bei BB1 (1,75 GB Checkpoint) mehrere GB je Seed. Jetzt hält die Kette vor jedem Trainingsaufruf mit Exit 5 an, wenn weniger als 20 GB frei sind. Aktuell sind 81,7 GB frei.

**F4 (Hinweis) – Wettlauf zweier wartender Ketten.** Prüfen beide Ketten in derselben 300-s-Pause gleichzeitig „GPU frei“, können zwei Trainings starten. Die Vollkette startet erst nach eingefrorener Auswahl, also nach dem Achsen-Screening. Das Risiko ist daher gering, keine Änderung.

**F5 (Hinweis) – Cluster-Seed-42.** Die Tabelle wird lokal aufgelöst. Lautet sie `BB0-s42`, der Screening-Ordner ist aber nicht synchronisiert, beginnt der Cluster in einem gleichnamigen Ordner frisch. Das ist numerisch identisch zum frischen Lauf, nur der Name täuscht. Im Abschlussbericht beim Clusterbefehl erwähnen: Vor `sbatch` die `*-s42`-Ordner mit `rsync` übertragen, sonst die Tabelle mit `--out_root` auf einen leeren Ordner neu erzeugen.

**F6 (Hinweis) – GPU-Speicher auf dem Cluster.** `-C vram11gb|…` setzt voraus, dass der Spitzenspeicher jedes ausgewählten Kandidaten unter 11 GB liegt. Den Wert liefert der GPU-Smoke im Screening (`runs/w8_gpusmoke/`). Vor dem Einreichen mit der Auswahl abgleichen.

**F7 (Hinweis) – Laufzeit.** 40 × 120 min reichen für BB1 (≈ 43 h je Seed). Gesamtdauer der Kette: Summe der s/Update-Werte aus dem Screening × 119 880 × 3 Seeds. Die Kalenderprüfung gehört zum Einfrieren der Auswahl (#33), nicht zu diesem Review.

## Tests

Aus `thesis_architecture` mit `CUDA_VISIBLE_DEVICES=-1`, `OMP/MKL_NUM_THREADS=1`:
`../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider research_2026_12/tests/test_w8_full_budget.py` → **25 bestanden** (23 vorher + 2 neue zu `codehash`), einschließlich End-to-End-Resume-Test mit echtem `train_w8`, sbatch-Trockenlauf und `bash -n`.
Kettentrockenlauf: `w8_full_chain.ps1 -DryRun -Selection <temp sel.json>` gibt 12 Jobs seed-major mit korrekten Argumenten aus. Der PowerShell-Parser meldet 0 Fehler.
