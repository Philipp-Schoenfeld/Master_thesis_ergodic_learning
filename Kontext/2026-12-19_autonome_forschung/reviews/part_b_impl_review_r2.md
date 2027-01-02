# Teil B (#175 / #182) · Runde-2-Implementierungsreview der Codex-Änderungen vor GPU-Start

- **Datum:** 02.01.2027 · **Prüfer:** Antigravity (Nichtautor des Codex-Diffs aus `#181`; Hinweis zur Rollenverteilung: die Erstfassung `#175` in `5416a6463` stammt von Antigravity und wurde von Codex in [test_plan_14b_review_r1.md](test_plan_14b_review_r1.md) geprüft sowie inhaltlich nachgeschärft; hier prüft Antigravity gezielt alle Änderungen aus Codex' Diff, sodass jede Codezeile von `#175` durch einen Nichtautor geprüft ist).
- **Geprüfter Umfang:** Codex-Diff in `thesis_architecture/research_2026_12/run_part_b.py`, `thesis_architecture/research_2026_12/analyze_part_b.py`, `thesis_architecture/research_2026_12/tests/test_part_b.py` sowie `Kontext/2026-12-19_autonome_forschung/runs/logs/part_b_chain.ps1`.
- **Urteil:** **freigegeben (`approve`) für den lokalen GPU-Start von `part_b_chain.ps1` über `gpu_queue` — keine blockierenden oder wesentlichen Befunde.**

## Geprüfte Punkte im Diff

1. **Direkte Ende-zu-Ende-Zeitkontrolle (`run_part_b.validate_wall_times`):**
   - Misst nach dem Einfrieren der Schrittzahlen (`K_eq_adam`, `K_eq_sun`) auf den 12 Zeitformen in rotierender Armreihenfolge (`ARMS[i % 5:] + ARMS[:i % 5]`) den vollständigen Pfad `compute_phi_k → _build_arm_cp → rq.solve(..., record=False) → rq.choose` mit `bench_cells._sync(device)` ohne erneutes Anpassen der Schrittzahlen.
   - Determinismus & Paarung: Sowohl `rq.generate` als auch `run_w6.generate` nutzen ausschließlich das zustandslose `streams.seed_of(...)` (keine mutierenden `streams.numpy(...)`-Aufrufe); jede Wiederholung erhält somit identische Zufallsströme.
   - `times[1:]` schließt die Warm-up-Wiederholung 0 konsistent zu `compute_equal_time_budgets` aus; Zeitüberschreitung wirft `TimeoutError`, den `cmd_clock` sauber mit Exit `75` abfängt.
   - Laufzeitbudget: `cmd_clock` benötigt inkl. `validate_wall_times` auf der RTX 2070 SUPER überschlägig ~20 min und passt sicher in `--max_minutes 45`.
   - `compute_equal_time_budgets` bricht jetzt explizit mit `ValueError` ab, wenn bereits die Startkosten eines Arms das Zeitbudget überschreiten (kein stilles Zurückfallen auf 0 Schritte).
2. **Exakte Arm-Identität (`tsp_2opt`, `mix1`):**
   - `tsp_2opt` wendet vor `rq.project` exakt `rq.sa.resample_constant_speed(curves)` an und stimmt damit bitidentisch mit `rq.generate("tsp_fill")` unter gepatchtem `exact_max=0` überein (`test_paired_arms_share_mix1_and_jitter_tsp2opt` prüft `assert_array_equal`).
   - `_build_arm_cp("mix1")` zieht `n` Netzkandidaten (identisch zu `build_paired_arms`), sodass Zeitmessung und Qualitätslauf dieselbe 16er-Batch-Inferenz ausführen (`assert_allclose(..., atol=1e-6)`).
3. **Vollständigkeits- und Paarungsprüfung (`analyze_part_b._check_hold60`):**
   - Prüft bei `expect_shapes == 60` für alle Arme in `T1` (`seeds=(0, 1)`, `adam`) und `T2` (`seeds=(0,)`, `sun`) auf vollständige 60-Formen-Abdeckung, endliche identische Startkoordinaten (`≤ 1e-6`), korrekten `solver` (`none` bei `k = 0`) sowie exakte `stratum`-/`subtype`-Metadaten aus `hold60_shapes.metadata()`.
   - Endlichkeitsprüfung in `paired_ratio_contrast` und `_check_paired_starts` verhindert stilles Durchrutschen von `NaN`/`Inf`.
4. **T3-Durchsatzsymmetrie & Ketten-Sicherheit (`cmd_t3`, `part_b_chain.ps1`):**
   - GPU-T3 schließt über `_project_batch` (verifiziert gegen Einzel-`rq.project` in `test_dit630_c1_batched_matches_unbatched_euler_cached`) dieselbe Projektion/Resampling-Stufe ein wie CPU-T3 (`_build_arm_cp`); Default `workers = min(2, cpu_count)` schützt die Windows-Speicherzusage; alle Schleifen prüfen `deadline` (`exit 75`).
   - `part_b_chain.ps1` setzt `OPENBLAS/MKL/OMP_NUM_THREADS=1` und ersetzt `Write-Output` in `Invoke-PartB` durch `Write-Host` (behebt potenzielle Rückgabewert-Verschmutzung in PowerShell).
   - GPU-Koordination mit laufendem W8 (`w8_full_chain.ps1`): `part_b_chain.ps1` legt `runs/logs/gpu_queue/part_b_all.request` an, wartet in `Wait-Free` ohne GPU-Zugriff auf das Ende des aktiven 2-h-Blocks von `BB0-s42-full` (`~11:17 MEZ`), übernimmt die GPU exklusiv für `clock → t3 → t1 → t2` und gibt die Sperre im `finally`-Block sauber frei; `analyze_part_b.py` passt zudem auf das `analy[sz]e_`-Wartemuster von `w8_full_chain.ps1`.

## Tests & Trockenlauf (CPU)

- `pytest thesis_architecture/research_2026_12/tests/test_part_b.py thesis_architecture/research_2026_12/tests/test_tour_pool.py`: **15/15 bestanden** (`49,04 s`).
- `powershell.exe -NoProfile -ExecutionPolicy Bypass -File Kontext/2026-12-19_autonome_forschung/runs/logs/part_b_chain.ps1 -DryRun`: **Exit 0**, alle 5 Kommandos (`clock`, `t3`, `t1`, `t2`, `analyze`) korrekt ausgegeben.

## Kleinanmerkung (nicht blockierend, für die Auswertung von `#175`)

- Die beiden Diagrammtitel in `analyze_part_b.make_figures` verwenden den Text `"equal wall-clock time"`. Falls `end_to_end_ratios.csv` für einen Arm außerhalb der `±5 %`-Toleranz liegt, ist der jeweilige Vergleich im Ergebnisbericht und ggf. in der Bildunterschrift gemäß `decisions.md` (`02.01. 10:20`) als *kalibriertes/geschätztes Zeitbudget* zu kennzeichnen.
