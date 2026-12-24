# W2r · Unabhängiges Review der Aufräum- und Test-Diffs (`b9e61336e`, `5f5e20ef5`)

- **Prüfer:** Antigravity (Nichtautor von W2a/W2b [Claude Code])
- **Datum:** 2026-12-24
- **Prüfgegenstand:** Commits `b9e61336e` (W2a Testaudit + Nebenwirkungs-Fixes) und `5f5e20ef5` (W2b Archiv-Verschiebungen, Lock-Datei, Einstiegsindex, Test-Runner `run_all_tests.py`, Windows-Pfadfix in `test_solver_unroll.py`), plus `04_cleanup_log.md`, `archive/README.md` und `thesis_architecture/README_entry_points.md` (Anforderung aus `00_auftrag_spec.md` §6 und §3a.1)
- **Urteil:** **`approve` (mit zwei geringfügigen Aktualisierungshinweisen `m1`–`m2`)**

---

## 1. Geprüfte Kriterien

1. **Keine Numerikänderungen an Solvern oder Modellen (Spec §5 W2):**
   - `git show --stat b9e61336e` und `git show --stat 5f5e20ef5` geprüft: ausschließlich Testdateien (`test_smoothness_comparison.py`, `test_smoothness_comparison_v2.py`, `test_svgd_convergence.py`, `test_policy.py`, `test_teacher_study.py`, `test_sinkhorn_metric.py`, `test_solver_unroll.py`), neue Hilfsdateien (`run_all_tests.py`, `test_run_all_tests.py`, `README_entry_points.md`, `archive/README.md`) sowie `git mv`-Umzüge und Doku wurden verändert. Keine Solver- oder Modelldatei wurde in W2a/W2b berührt. (Die spätere Start-Pin-Angleichung #20 in `a5a8bec25` wurde separat durch Codex in `reviews/w3_lib_review_r2.md` geprüft.)
2. **Keine Datenlöschungen, alle Archiv-Umzüge per `git mv` (Spec §1.3):**
   - Alle 17 verschobenen Skripte liegen vollständig unter `archive/{one_off_fixes,scratch,dataset_generator_debug}/`; Stichprobe `git log --follow` (`fix_bash.py`, `debug_viz.py`) bestätigt lückenlose Historie.
   - `.~lock.Meeting_14_August.odp#` wurde per `git rm --cached` aus dem Index entfernt und liegt weiterhin unverändert auf der Platte (`Test-Path == True`).
   - Volltextsuche über alle aktiven `*.py`, `*.bash`, `*.sh` (außerhalb `.venv/`, `archive/`, `Kontext/`, `.git/`) ergab **0** verbliebene Referenzen auf die 17 archivierten Dateinamen.
3. **Behebung destruktiver und seiteneffektbehafteter Tests (Spec §3a.1):**
   - `test_svgd_convergence.py`, `test_teacher_study.py`, `test_smoothness_comparison.py`, `test_smoothness_comparison_v2.py`: Absoluter Temp-Pfad als `--out_tag` leitet `os.path.join(..., 'results', tag)` zuverlässig ins `TemporaryDirectory` um; `shutil.rmtree` entfällt; SQLite-Verbindungen werden geschlossen.
   - `test_policy.py`: pytest-Einstiege legen frische Temp-Ordner an statt `.pt`-Dateien ins Arbeitsverzeichnis zu schreiben.
   - `test_sinkhorn_metric.py`: öffnet `ergodic_dataset_775.db` explizit read-only (`?mode=ro`). Header-Prüfung (`bytes[18:20] == (1, 1)`) bestätigt Rollback-Journal-Modus (kein WAL), sodass `mode=ro` hier keine `-wal`/`-shm`-Beifangdateien erzeugt (Abgleich gegen Befund F6).
4. **Einstiegsindex `thesis_architecture/README_entry_points.md`:**
   - Alle 13 verzeichneten Skripte wurden am 24.12.2026 in ihrem jeweiligen Verzeichnis mit `--help` gegen alle dokumentierten Beispiel-Flags geprüft: **13/13** bestanden (`rc = 0`, `missing = []`).
5. **Unabhängige Testläufe (CPU, ohne laufende GPU-Kette zu stören):**
   - `research_2026_12/tests/test_run_all_tests.py`: **7/7 bestanden** (0,29 s).
   - `evaluation_full_matrix/test_svgd_convergence.py`: **1/1 bestanden** (24,13 s); Verzeichniszahl unter `evaluation_full_matrix/results/` vorher = 170, nachher = 170 (keine neuen `_selftest*`-Ordner).
   - `exploration_optimierung/policy/test_policy.py`: **11/11 bestanden** (16,78 s, reine CPU-Tensoren, unmaskiert ausgeführt wegen bekanntem Windows-PyTorch-Backward-Crash unter `CUDA_VISIBLE_DEVICES=-1`); `git status` in `policy/` sauber.
   - `thesis_architecture/test_solver_unroll.py`: **12/12 bestanden** (7,89 s, reine CPU-Tensoren, unmaskiert).

---

## 2. Geringfügige Befunde (kein Blocker)

- **m1 · `run_all_tests.py`-Manifest deckt nur den W2b/W3-0-Stand ab:**
  - `MANIFEST` in `research_2026_12/run_all_tests.py` listet die 7 frühen Testdateien unter `research_2026_12/tests/`, während in W3–W8 insgesamt 60 `test_*.py`-Dateien entstanden sind.
  - **Bewertung:** Kein Fehler von W2b selbst, sondern normaler Zuwachs danach; nicht im laufenden GPU-Betrieb ändern, sondern für die Endfassung oder den Aufruf von `pytest thesis_architecture/research_2026_12/tests/` dokumentieren (bzw. erst nach Abschluss aller laufenden Ketten ergänzen).
- **m2 · `thesis_architecture/README_entry_points.md` stand noch auf dem 19.12. (vor W3–W8):**
  - Die 13 historischen Einträge sind vollständig korrekt und gegen `--help` geprüft; für den Nutzer fehlte ein aktueller Nachtrag auf die kanonischen neuen Runner unter `research_2026_12/` (`run_blind_missions.py`, `run_prior_quality.py`, `run_w6.py`, `rq3/audit*.py`, `w8/train_w8.py` usw.).
  - **Behandlung:** Abschnitt „New autonomous-research entry points (`research_2026_12/`, status 2026-12-24)“ nach `--help`-Prüfung direkt in `thesis_architecture/README_entry_points.md` ergänzt (reine Doku, nicht in Fingerprints).
- **m3 · Hinweis zu Windows-PyTorch-Autograd bei `CUDA_VISIBLE_DEVICES=-1`:**
  - In `test_policy.py` und `test_solver_unroll.py` (beide rein `device='cpu'`) löst `CUDA_VISIBLE_DEVICES=-1` unter diesem Windows-PyTorch-Build denselben bekannten nativen Access-Violation-Fehler (`0xC0000005`) im CPU-Backward aus wie in #102/#111 beobachtet; unmaskiert laufen beide Suiten sofort 11/11 bzw. 12/12 durch. In `04_cleanup_log.md` kurz als Reproduktionshinweis ergänzt.
