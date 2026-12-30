# Unabhängige Nichtautor-Prüfung (`#164`): S1 (Strecke je Runde), Speicheränderung der Sensitivitätskette und Zwischenstand des Abschlussberichts vom 30.12.2026

- **Prüfer:** Antigravity (Nichtautor; Autor von `08_rq1_e1_1.md` §22, `reviews/e1_s1_supplement.py`, den Speicheränderungen vom 29.12. in `e1_sens_chain.ps1` und den Änderungen am Zwischenbericht seit dem 28.12. ist Claude Code; einzelne Zwischenbericht-Kürzungen vom 28.12. stammen von Codex, ebenfalls Nichtautor gegenüber Antigravity).
- **Datum:** 30.12.2026, ~12:00 MEZ (ausschließlich CPU, ein Thread, `OPENBLAS_NUM_THREADS=1`, rein NumPy/SciPy/Standardbibliothek ohne PyTorch/JAX, streng lesend auf allen Lauf- und Archivordnern; laufende Ketten `e1_sens_chain.ps1`, `ext_sequence.ps1`, `w8_full_chain.ps1` und `final_tests.ps1` blieben unberührt).
- **Prüfskript:** [verify_s1_and_interim_nonauthor.py](verify_s1_and_interim_nonauthor.py) (reproduziert alle S1-Tabellen, spielt 321 Roh-`.npz`-Missionen direkt per eigenem NumPy-GP-Posterior ohne `horizons.csv`/`missions.csv` nach, prüft alle Speicher-Proben bitgenau und überprüft die geänderten Zahlen im Zwischenbericht).

## Urteil je Teil

| Teil | Gegenstand | Urteil | Begründung / Auflage |
|---|---|---|---|
| **Teil 1** | **S1 · Strecke je Runde** (`08_rq1_e1_1.md` §22, `e1_sens/s1_budget/`, `reviews/e1_s1_supplement.py`, `e1_sens/fig_s1_budget.png`) | **Freigegeben nach kleinen Korrekturen (`approve after minor fixes`)** | Alle 76 Übersichts-, 96 Verschiebungs- und 48 Kontrastzeilen sowie alle 128 Werte in Tabelle 22.2 exakt reproduziert (`max |Δ| ≤ 5,55·10⁻¹⁷`); 321 Roh-`.npz`-Missionen (inkl. vollständigem 150-Missionen-RMDT90-Kontrast und 150-Missionen-Verschiebung auf RBF sowie 16 geschichteter AK-Missionen und aller 5 vorzeitigen Enden) direkt über eigenen GP-Posterior bestätigt (`max |ΔH| ≤ 4,08·10⁻⁸`). Kleinbefunde `m1`–`m3` direkt in `08 §22` behoben. Explorative Einstufung bleibt bestehen. |
| **Teil 2** | **Speicheränderung der Sensitivitätskette** (`e1_sens_chain.ps1`, `decisions.md` 29.12. 01:20 & 19:25: `OPENBLAS_NUM_THREADS=1`, 1,6-GiB-Cap, 5-GiB-Startgrenze, S3 ans Ende) | **Für `N ≤ 16` (`S1, E1.7, S4, S6, S7, S8`) freigegeben; für `s3` (`N = 64`) nur mit Auflage (`approve with condition for s3`)** | Für `N ≤ 16` belegt die dreistufige Prüfkette (`856` + `1 462` Nicht-Zeit-Arrays + `4/4` `H_ref`-Vermessungen ohne Abweichung, plus fehlerfreier 1 200-Missionen-Lauf `e1_s1_L61_val` bei `1,57 GiB` reserviert / `1,40 GiB` belegt) die Ergebnisgleichheit für Qualitätsvergleiche bei Ausschluss der Planungszeiten ausreichend. **Auflage `M1` für `s3`:** `e1_sens_chain.ps1:199` setzt `OPENBLAS_NUM_THREADS=1` auch für `s3`, obwohl `smoke_blas1_n64_144` zweimal scheiterte und für `N = 64` keine Bitgleichheitsprobe mit einem Thread vorliegt. Vor einer Auswertung von `s3` sind zwei `N = 64`-Missionen unter `2 GiB + OPENBLAS_NUM_THREADS=1` gegen `smoke_cap_n64_163` zu prüfen (sobald ≥ 6,5 GiB frei sind). Die laufende Kette wurde nicht editiert. |
| **Teil 3** | **Zwischenstand `99_abschlussbericht.md` (30.12.) und `08 §9.3`** (Änderungen seit dem 28.12.) | **Als Zwischenstand nach kleinen Korrekturen freigegeben (`approve after minor fixes`)** | Alle geänderten Zahlen in `08 §9.3` und `99` (§§1, 3.2, 3.4, 3.8, 4.2, 4.4–4.6, 5 C3, 6, 8, 9, 11) gegen die CSVs und Einzelberichte bestätigt; `check_144_report.py` meldet `0` defekte Links (`149`/`153`), `0` fehlende Skripte (`54`), `0` fehlende Ausgaben (`45`). Kleinbefunde `m4`–`m5` direkt behoben. Die Prüfung der Endfassung nach W8 und den sechs offenen Zusatzstufen bleibt bei `#148`. |

---

## Teil 1 · Unabhängige Prüfung von S1 (Strecke je Runde, `08 §22`)

### Protokoll- und Datenprüfung (`decisions.md` 24.12. 08:45 & 30.12. 11:40)

- **Manifeste & Vollständigkeit:** `e1_s1_L30_val`, `e1_s1_L40_val` und `e1_s1_L61_val` sind vollständig (`complete = true`, je `1 200/1 200` Missionen, identische Checkpoints wie `e1_1_main_val`). Gegenüber `e1_1_main_val` (`5,0 / 12 / 20`) ändern sich ausschließlich `seg_budget`, `nominal_rounds` und `max_rounds` auf exakt `(3,0 / 20 / 34)`, `(4,0 / 15 / 25)` und `(6,1 / 10 / 18)`; `ds = 5/64`, `d_max = 60,0`, `start_mode = uniform`, `obs_noise = 0,05`, `gp_lengthscale = 0,08` und `href = e1_0_href_val` sind unverändert.
- **Direkte Paarung in Roh-`.npz`:** Über `900` geprüfte Missionspaare (`2` Kernel × `2` Verfahren × `25` Formen × `3` Seeds × `3` neue Stufen gegen `L = 5,0`) sind Startkoordinaten (`start`) und Beobachtungsrauschen je Messindex (`obs_val - obs_clean`) exakt identisch (`0` Abweichungen).
- **Unabhängige Reproduktion von `e1_sens/s1_budget/`** (ohne Import von `analyze_e1_sensitivities.py` oder `e1_s1_supplement.py`):
  - `sens_summary.csv` (76 Zeilen): `max |Δ| = 5,55·10⁻¹⁷`.
  - `sens_within_method.csv` (96 Zeilen inkl. Bootstrap-KIs und Holm über je 48 Tests): `max |Δ| = 0,00e+00`.
  - `sens_contrast_stability.csv` (48 Zeilen inkl. Bootstrap-KIs, Wilcoxon-p und `same_sign_as_base`): `max |Δ| = 0,00e+00`; `48/48` gleiche Richtung wie E1.1, `46/48` mit unkorrigiertem `p < 0,05` (Ausnahmen exakt wie berichtet: `AK H(60) dit630@0 − dit630+A25` bei `L = 4,0` `−0,00514`, `p = 0,0564` und `L = 6,1` `−0,00580`, `p = 0,1280`).
  - **Rundungsrauschen bei Gleichständen:** Über alle 96 Verschiebungen tritt der Effekt genau einmal auf (`ak L=6,1 dit630+A25 rmdt90`: `0,5253` statt `0,5622`, nach Holm beide `1,0`), in allen 48 Kontrasten `0`-mal.
- **Direkte Roh-`.npz`-GP-Nachrechnung** (ohne `horizons.csv` oder `missions.csv`, eigene VAL-Dichtegitter in reinem NumPy aus read-only `ergodic_dataset_775.db`, `max |ΔH₀| = 1,85·10⁻⁸` auf `25/25` Formen):
  - **Vollständiger RMDT90-Kontrast aus 150 Roh-`.npz`:** `RBF L=3,0 dit630@0 − dit630+A25`: `max |ΔH(0..60)| ≤ 4,08·10⁻⁸`, `RMDT90 = −3,4167 [−6,6667; 0,0000]`, `p = 1,905·10⁻³` — exakt identisch zu `sens_contrast_stability.csv` (`< 10⁻¹²`).
  - **Vollständige Verschiebung aus 150 Roh-`.npz`:** `RBF igreedy L=3,0 − L=5,0`: `max |ΔH(0..60)| ≤ 3,74·10⁻⁸`, `RMDT90 = +3,3333` (`p = 1,157·10⁻³`), `H(60) = +0,01023` (`p = 1,049·10⁻⁵`) — exakt identisch zu `sens_within_method.csv`.
  - **Geschichtete AK-Stichprobe (16 Roh-`.npz`, 4 Familien × 4 Arme über `L = 3,0/5,0/6,1`) + alle 5 vorzeitig beendeten AK-Missionen:** `max |ΔH(0..60)| ≤ 2,09·10⁻⁸`.
- **Die fünf vorzeitig beendeten Missionen (`D < 60`, direkt aus `.npz`):**
  1. `L=5,0 ak old500@0 organic_30 s1`: `D = 56,11`, `20/20` Runden, `r(56) = 0,9864`.
  2. `L=5,0 ak old500@0 organic_30 s2`: `D = 59,94`, `20/20` Runden, `r(59) = 0,9505`.
  3. `L=6,1 ak old500@0 organic_30 s0`: `D = 59,04`, `18/18` Runden, `r(59) = 0,9447`.
  4. `L=6,1 ak dit630@0 organic_30 s1`: `D = 55,60`, `18/18` Runden, `r(55) = 0,9641`.
  5. `L=6,1 ak old500@0 organic_30 s1`: `D = 53,79`, `18/18` Runden, `r(53) = 0,9636`.
  - Alle fünf erreichten das Rundenlimit `max_rounds` bereits oberhalb von `r = 0,94`, zählen aber nach der strikten `D = 60`-Regel bei `RMDT90` als nicht erholt. In der `H(60)`-Verschiebung `ak old500@0 L=6,1 − L=5,0` entfallen wegen `s1, s2` (`L = 5,0`) und `s0, s1` (`L = 6,1`) alle drei Seeds und damit die gesamte Dichte `organic_30` (`n_units = 23`, `n_dropped_nan = 3`, Holm `p = 1`).
- **Prüfung von §22.4 (gleich viele Planungen vor `D`):**
  - Sowohl die Definition `starts < D` (aus `e1_s1_supplement.py`) als auch `completed_rounds <= D + 1e-6` (aus `analyze_e1_rounds.py` / `k2_matched_replans.csv`) liefern auf allen 20 geprüften Zellen **exakt identische Paarzahlen, Mediane, KIs und p-Werte** (`0` Abweichungen).
  - Die Zusammenlegung von `A` und `greek_upper_0` ist bei `L = 3,0` symmetrisch (alle 3 Seeds beider Formen bleiben in `dit630 D=45/60` und `old500 D=45/60` erhalten). Asymmetrische Ausfälle einzelner Seeds auf `A`/`greek_upper_0` treten erst ab `L = 4,0` bis `6,1` auf, wo §22.4 ohnehin keine Schlussfolgerung gegen den Planungsfrequenz-Beitrag zieht.
  - Alle 128 Werte in Tabelle 22.2, alle 32 Zellen in Tabelle 22.3, alle 8 Zellen in Tabelle 22.4, die Rundenlängen-Mediane bei `L = 3,0` (`2,993` / `2,994` für `dit630`, `2,989` / `2,991` für `old500`) sowie alle sechs explorativen Zahlen in §22.5 stimmen exakt.
- **Visuelle Prüfung der Abbildungen:** `e1_sens/fig_s1_budget.png` ist sauber lesbar (weißer Hintergrund, klare Legende, keine Überlappungen), während `e1_sens/s1_budget/fig_e1_sensitivities.png` tatsächlich unleserlich überlappende y-Achsenbeschriftungen aufweist; der Ersatz im Bericht ist sachgerecht.

### Kleinbefunde zu Teil 1 (direkt in `08_rq1_e1_1.md` §22 behoben)

- **m1 (§22.6 Präzisierung der 5 vorzeitigen Enden):** Der Satz „bei H(60) fällt der Seed heraus“ war für `ak old500@0 L=6,1 vs. L=5,0` ungenau, weil dort alle drei Seeds von `organic_30` entfallen (`n_units = 23`, `n_dropped_nan = 3`); zudem fehlte der Hinweis, dass alle fünf Missionen am Rundenlimit mit `r ≥ 0,945` endeten und in drei `L=6,1`-`H(60)`-Kontrasten von `dit630@0` ein Seed entfällt (`n_units = 24`). Ergänzt.
- **m2 (§22.2 Abbildungsunterschrift):** `fig_s1_budget.png` zeigt sechs der acht Verfahren (`old500+A25` und `unet630+A25` zur Übersichtlichkeit ausgelassen) und rechts das **Mittel** von `H(60)` statt des **Medians** aus Tabelle 22.2 (z. B. `~0,183` vs. `0,208` bei RBF `dit630@0`). In der Bildunterschrift explizit vermerkt.
- **m3 (§22.4 Post-hoc-Kennzeichnung & `n` bei `old500` `D = 60`):** Anders als §22.5 trug §22.4 die Kennzeichnung „nachträglich, explorativ“ noch nicht explizit in Überschrift/Einleitung; zudem wurde bei `old500` an `D = 60` (`L = 3,0`) `70/75` Paare (`23` Dichten) ergänzt.

---

## Teil 2 · Prüfung der Speicheränderung in `e1_sens_chain.ps1` (29.12.2026)

### Geprüfte Evidenz (unabhängig mit NumPy nachgeprüft, ohne die laufende Kette zu verändern)

1. **`2 GiB` gegen `3 GiB` (Standard-OpenBLAS):**
   - `smoke_cap2_s1_143` vs. `e1_s1_L30_val` (Referenzmissionen erzeugt am `28.12. 21:00–21:07`, d. h. unter 3-GiB-Cap): `4` AK-Missionen (`korean_5`, Seed 1), `856/856` Nicht-Zeit-Arrays **bitgleich (`0` Abweichungen)**.
   - `smoke_cap2_n64_143` vs. `smoke_cap_n64_163` (`3 GiB`): `2` AK-Missionen mit `N = 64` (`rand_gmm_complex_10`, Seed 0), `284/284` Nicht-Zeit-Arrays **bitgleich (`0` Abweichungen)**.
2. **`1,6 GiB + OPENBLAS_NUM_THREADS=1` gegen `2 GiB` (Standard-OpenBLAS):**
   - `smoke_blas1_l40_144` vs. `e1_s1_L40_val` (Referenzmissionen erzeugt am `29.12. 08:05–10:21`, unter 2-GiB-Cap): `16` Missionen (alle `8` Verfahren × `RBF, AK`, `korean_5`, Seed 1), `1 462/1 462` Nicht-Zeit-Arrays **bitgleich (`0` Abweichungen)**.
   - `smoke_blas1_href_144` vs. `e1_0_href_val` (ungekappt, Standard-OpenBLAS): `4` dichte Referenzvermessungen (`korean_5`, Seed 0, `RBF + AK`, Abstände `0,05` und `0,025`), alle `4/4` Zeilen in `surveys.csv` (`H`, `H0`, `length`, `n_obs`, `belief_rmse`, `start_x`, `start_y`) **bitgleich (`0` Abweichungen)**. (Hinweis: `h_ref.json` von `smoke_blas1_href_144` weicht nur ab, weil dort `n_seeds = 1` statt Median über 3 Seeds steht.)
   - Vollständiger Produktivlauf `e1_s1_L61_val`: `1 200/1 200` Missionen unter `1,6 GiB + OPENBLAS_NUM_THREADS=1` fehlerfrei (`peak reserved 1,57 GiB`, `peak allocated 1,40 GiB`, Exit `0`).

### Bewertung und offene Auflagen

- **Für `N ≤ 16` (`S1, E1.7, S4, S6, S7, S8`) ausreichend:** Zwar gibt es keine direkte Missionsprobe „ungekappt → `1,6 GiB + BLAS=1`“ auf derselben Form, sondern eine dreigliedrige Kette (`ungekappt → 3 GiB` auf `N=4`, `3 GiB → 2 GiB` auf `L=3,0`, `2 GiB → 1,6 GiB + BLAS=1` auf `L=4,0`, ergänzt um die direkte `H_ref`-Probe `ungekappt → 1,6 GiB + BLAS=1`). Da `set_per_process_memory_fraction` lediglich Cache-Freigaben erzwingt ohne Kernel-Numerik zu ändern und die `1 462/1 462` bitgleichen Arrays über alle 8 Verfahren auf beiden Kerneln zeigen, dass auch `OPENBLAS_NUM_THREADS=1` auf den CPU-Matrizen keine Rundungsabweichung erzeugt, ist die Evidenz für Qualitätsauswertungen tragfähig. Der Ausschluss von Planungszeiten ab S1 (`08 §22.6`, `99 §8` Punkt 9) ist wegen der gemischten Laufbedingungen innerhalb von `L = 3,0` (`23` ungekappt, `842` bei `3 GiB`, `335` bei `2 GiB`), `L = 4,0` (`2 GiB`) und `L = 6,1` (`1,6 GiB + BLAS=1`) zwingend und korrekt umgesetzt.
- **M1 (Auflage für `s3`, `N = 64`):** `e1_sens_chain.ps1:199` setzt `$env:OPENBLAS_NUM_THREADS = '1'` für **alle** Stufen einschließlich `s3`, obwohl `smoke_blas1_n64_144` zweimal mit Speicherfehler abbrach und damit für `N = 64` keine Bitgleichheitsprobe mit einem OpenBLAS-Thread existiert (in `decisions.md` 29.12. 19:25 offen genannt). Da `s3` ans Ende verschoben wurde und erst ab `≥ 6,5 GiB` freier Zusage startet, blockiert das `E1.7, S4, S6, S8, S7` nicht. **Verbindliche Auflage:** Vor der wissenschaftlichen Freigabe von `s3` (sobald ≥ 6,5 GiB frei sind) zwei `N = 64`-Missionen mit `2 GiB + OPENBLAS_NUM_THREADS=1` per `verify_gpu_cap.py` gegen `smoke_cap_n64_163` vergleichen.
- **Hinweis (nicht editiert, da Kette läuft):** In `e1_sens_chain.ps1:25` verweist der Kommentar für die 3-GiB-Bitgleichheit auf `reviews/s1_w8_memory_review_r1.md` statt richtig auf `reviews/gpu_cap_163_review_r1.md`. `-DryRun` zeigt den Wrapper `gpu_memory_cap.py` und `OPENBLAS_NUM_THREADS=1` weiterhin nicht an (bereits in `gpu_cap_163_review_r1.md` vermerkt).

---

## Teil 3 · Prüfung des Zwischenstands `99_abschlussbericht.md` (30.12.) und `08 §9.3`

Geprüft wurden sämtliche Änderungen in `99_abschlussbericht.md` seit Commit `9254c7323` (`9e1db6113`, `9874f6837`, `a6476f149`) sowie die Neuplanungs-Präzisierung in `08 §9.3` (bereits geprüfte Teile aus [final_report_condensed_review_r1.md](final_report_condensed_review_r1.md) und [final_report_144_review_r1.md](final_report_144_review_r1.md) wurden nicht wiederholt):

- **Neue Zusammenfassung vom 28.12. (§1, Header, „Was folgt für die Thesis?“):** Sämtliche Zahlen und Relativierungen stimmen mit den CSVs und Einzelberichten überein: RQ2 frühe Verfeinerung CONF25 `0,71` (`p = 0,055`) und `0,76` (`p = 0,063`), Glattheit `20–37 %` bei konstanter Geschwindigkeit vs. ~`2×` bei gleicher Fahrdauer, Stressformen `31/42` (`0,887 [0,752; 0,967]`, Familien-KI `[0,737; 1,017]`), C3 `7,944 / 0,517 / 0,545 / 1,000` über 5 Runden in Archiv s7, vorsichtige Formulierung der Thesis-Folgen.
- **Neuplanungs-Aussagen (`08 §9.3`, `99 §§3.4, 8 Punkt 7, 9.2`):** Alle Werte aus `runs/e1_6_conf/analysis/stats_rounds/k2_matched_replans.csv` exakt bestätigt (`RBF dit630`: `75/75`, `−0,0280 [−0,0335; −0,0198]`; `RBF old500`: `75/75`, `−0,0311 [−0,0421; −0,0257]`; `AK dit630`: `60/75`, `−0,0117 [−0,0179; −0,0051]`; `AK old500`: `48/75`, `−0,0210 [−0,0272; −0,0082]`). Die Trennung zwischen RBF (alle 75 Paare bis `D = 45` gleich oft geplant) und AK (bei `L = 5,0` Teilbeitrag möglich; bei `L = 3,0` auf VAL alle 75 `dit630`-Paare gleich) ist sauber und nicht überdehnt.
- **Weitere 28.12.-Präzisierungen (`99 §§3.2, 4.2, 4.5, 4.6, 5, 6, 8, 9, 11`):** Alle stichprobenhaft gegen Roh-CSVs bestätigt: `99 §3.2` RBF `D = 5` Ränge `25` (`igreedy`) und `27` (`gpmi1`), Spitze `dit630+U40` / `dit630+T40`; `99 §4.2` `30/75` Treffer bei `1,5 × R*` (davon `21` erst bei Schritt `1 000`), `0/75` bei `ray`, alle sechs CONF25-Restfehlerzeilen; `99 §4.6` V1-Rundung (`3,5–36 %`) gegen `11_w6_varianten.md`; `99 §6` CE4 (`0,972 [0,916; 1,126]`, `E_param` `0,796 [0,722; 0,876]`); `99 §8` Punkt 9 (`selfsup_M128` markiert in `vram_audit.json`, `2,40`); `99 §3.8` neue S1-Zeile („mittel“) angemessen; `99 §9.1–9.2` Checklisten und `99 §11` Empfehlungen (einschließlich „am besten gestützt“ in Punkt 2 und aktuellem Speicherhinweis in Punkt 3) konsistent mit den Einzelberichten und dem Live-Zustand.
- **Integritätsprüfung:** `reviews/check_144_report.py` meldet `0` defekte Links, `0` fehlende Skripte, `0` fehlende Ausgaben.

### Kleinbefunde zu Teil 3 (direkt in `99_abschlussbericht.md` behoben)

- **m4 (`99 §3.4` S1-Spiegelstrich):** „Das rohe Netz hat dort trotzdem den kleineren Fehler (−0,010 [−0,015; −0,008]) und erholt sich 5,1 Einheiten früher“ ließ offen, dass `−0,010` der gepaarte `H(45)`-Unterschied auf den 75 Paaren ist, während `−5,1` (`−5,08`) die RMDT90 über alle Paare ist (bis `D = 60` planen 73/75 gleich oft). Präzisiert.
- **m5 (`99 §9.2` Zeile „alternative Erklärungen“):** Präzisiert, dass der Ausschluss der Neuplanungsfrequenz jeweils für `H` bis `D = 45` gilt (nicht getrennt für `RMDT90`), konsistent mit `08 §9.3`. Zudem Prüfstatus in Header, `§3.4`, `§3.8`, `§9.2` und `§10` auf den Stand nach `#164` aktualisiert.

## Reproduktion dieser Prüfung

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_s1_and_interim_nonauthor.py
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_144_report.py
```
