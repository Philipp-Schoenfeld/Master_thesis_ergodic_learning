# Unabhängige Nichtautor-Ergebnisprüfung: S8 · Fester UCB-Faktor κ = 1 in RQ1 (`08_rq1_e1_1.md` §25)

- **Prüfer:** Antigravity (Nichtautor; Auswertung, `reviews/e1_s8_supplement.py`, Abbildung `e1_sens/fig_s8_kappa.png` sowie die S8-Abschnitte in `08_rq1_e1_1.md` §25 und `99_abschlussbericht.md` stammen von Claude Code, Commit `fa7450e0e`).
- **Datum:** 01.01.2027, ~14:30 MEZ (ausschließlich CPU, ein Thread, `OPENBLAS_NUM_THREADS=1`, rein NumPy/SciPy/Standardbibliothek ohne PyTorch/JAX, streng lesend auf allen Lauf- und Archivordnern; laufende Ketten `e1_sens_chain.ps1 -Stage s7`, `ext_sequence.ps1`, `e1_7_missions_chain.ps1` und `w8_full_chain.ps1` blieben unberührt).
- **Prüfskript:** [verify_s8_nonauthor.py](verify_s8_nonauthor.py) (reproduziert alle 40 Übersichts-, 24 Verschiebungs- und 16 Stabilitätszeilen ohne Import der Analyse- oder Ergänzungsskripte, prüft alle 900 Roh-`.npz`-Paare direkt auf Start-, Rausch-, κ- und Runde-1-Identität, spielt 485 Roh-`.npz`-Missionen — darunter sämtliche 300 Missionen der beiden nach Holm signifikanten `H(60)`-Verschiebungen sowie 150 für `RBF dit630@0`, 32 geschichtete AK-Missionen und die 3 vorzeitigen Enden — unabhängig per eigenem NumPy-GP-Posterior ohne `horizons.csv`/`missions.csv` nach und auditiert sämtliche Tabellen, alle 60 ganzzahligen Horizonte `D = 1..60` sowie die S8-Ergänzungen in `99_abschlussbericht.md`).

## Urteil

**Freigegeben nach drei Kleinpräzisierungen (`approve after minor fixes`).**

Alle registrierten Zahlen (`e1_sens/s8_kappa/`), alle 120 Zellen in Tabelle 25.2, alle 48 Zellen in Tabelle 25.3, die Roh-`.npz`-Paarung (Starts, Rauschen, κ-Vektor, identische erste Runde), die beiden nach Holm signifikanten `H(60)`-Verschiebungen bei RBF (`dit630+A25`, `old500+A25`), die Vergleiche mit `gpmi1`, `igreedy` und `tsp_ucb` sowie die Zusammenfassungen in `99_abschlussbericht.md` stimmen rechnerisch exakt. Die explorative Kennzeichnung (nur VAL, nur zwei κ-Einstellungen, keine Folgeläufe) und die Entscheidung, den Hauptzeitplan 3,0 → 0,3 beizubehalten, sind sauber gedeckt.

---

## Prüfergebnisse im Einzelnen

1. **Manifest, Laufprotokoll und Vollständigkeit (`e1_s8_kappa1_val` vs. `e1_1_main_val`):**
   - Der Lauf endete im ersten Durchgang ohne Wiederholung oder Fehler (`complete = true`, `900/900` neue Missionen, `skipped_existing = 0`, `resumes = []`, `423,1 min`, GPU-Limit `1,60 GiB`, Spitze `1,60 GiB` reserviert / `1,39 GiB` belegt; CPU-Analyse `5 511 s`, `max |H(D=0) - H0| = 0,00e+00`; `e1_sens_s8.log` Exit `0`).
   - Gegenüber `e1_1_main_val` unterscheiden sich im Manifest ausschließlich `kappa0` (`3,0 → 1,0`) und `kappa1` (`0,3 → 1,0`); alle vier Checkpoint-Prüfsummen und alle geteilten Code-Prüfsummen sind bitidentisch. `analysis_config.json` nutzt `e1_0_href_val` und `d_max = 60,0`; `sens_meta.json` nutzt `pair_invariant_from_base = true`, `allow_partial = false`, `duplicates = 'A=greek_upper_0'` und `n_boot = 10 000`.
2. **Direkte Paarung in Roh-`.npz` (alle 900 Missionspaare):**
   - Identische Starts in allen `900/900` Paaren (`bad_start = 0`), bitidentisches Beobachtungsrauschen je Messindex (`bad_noise = 0`, `max |Δ| = 2,22·10⁻¹⁶`), exakte κ-Vektoren (`max |κ_S8 − 1,0| = 0,00e+00`, `max |κ_E1.1 − Zeitplan| = 4,44·10⁻¹⁶`), identische Runde-1-Bahn in `900/900` Paaren (`same_r2 = 0/900`).
   - Zeitplan-Mittelwert über die zwölf Nominalrunden `0..11`: `1,6500` (Runde 9: `1,0364`, Runde 10: `0,7909`); tatsächlicher Mittelwert über alle tatsächlich ausgeführten E1.1-Runden (einschließlich Runden `≥ 13` mit `κ = 0,3`): `1,5135`.
   - Messanteil auf dem Ziel (`obs_clean > 0,05`, 24-Dichten-Mediane über alle 12 Verfahren×Kernel): in `(5, 20]` `+2,91` bis `+5,82` Prozentpunkte (`max p = 4,01·10⁻⁵`), in `(20, 45]` `+0,16` bis `+2,55` Pp., in `(45, 60]` `−11,89` bis `−5,38` Pp. (`max p = 4,02·10⁻⁵`).
3. **Unabhängige Reproduktion von `e1_sens/s8_kappa/` (ohne Import von `analyze_e1_sensitivities.py` oder `e1_s8_supplement.py`):**
   - `sens_summary.csv` (40 Zeilen): `max |Δ| = 5,55·10⁻¹⁷`; `rec90 == (r(60) >= 0,90)` über alle 1 800 Missionen (`0` Abweichungen).
   - `sens_within_method.csv` (24 Zeilen inkl. 10 000er-Bootstrap-KIs und Holm über je 12 Tests): `max |Δ| = 5,55·10⁻¹⁷`, **`0` Fließkomma-Gleichstandsauflösungen** über alle 24 Zeilen. Kleinstes `p_Holm`: `0,562500` (`RMDT90`, `RBF dit630+A25`, `p_raw = 0,046875`) bzw. `0,005158` (`H(60)`, `RBF dit630+A25`, `p_raw = 0,000430`, gefolgt von `RBF old500+A25` `p_Holm = 0,009309`, `p_raw = 0,000846`). Alle Holm-p-Werte bleiben auch ohne die konservative `NaN`-Regel für `AK old500@0` (`p_raw = 0,6634`) identisch.
   - `sens_contrast_stability.csv` (16 Zeilen inkl. `b_source`): `max |Δ| = 0,00e+00`, `16/16` gleiches Vorzeichen wie E1.1, größtes unkorrigiertes `p = 0,002088` (`0,0021`), `0` Gleichstandsfälle.
4. **Direkte Roh-`.npz`-GP-Nachrechnung (482 Missionen + 3 vorzeitige Enden ohne `horizons.csv` oder `missions.csv`, reine NumPy-Dichtegitter aus read-only `ergodic_dataset_775.db`, `max |ΔH₀| = 1,85·10⁻⁸`):**
   - Vollständige 150-Missionen-Verschiebung `RBF dit630+A25` (`max |ΔH(0..60)| ≤ 3,49·10⁻⁸`): reproduziert `H(60) = +0,01350` (`p = 4,30·10⁻⁴`) und `RMDT90 = 0,00` (`p = 0,0469`) direkt ab Rohmessungen.
   - Vollständige 150-Missionen-Verschiebung `RBF old500+A25` (`max |ΔH(0..60)| ≤ 4,18·10⁻⁸`): reproduziert `H(60) = +0,01407` (`p = 8,46·10⁻⁴`) und `RMDT90 = 0,00` (`p = 0,9844`) direkt ab Rohmessungen.
   - Vollständige 150-Missionen-Verschiebung `RBF dit630@0` (`max |ΔH(0..60)| ≤ 4,43·10⁻⁸`): reproduziert `H(60) = +0,00699` (`p = 9,58·10⁻³`) und `RMDT90 = 0,00` (`p = 0,0614`) direkt ab Rohmessungen.
   - Geschichtete AK-Stichprobe (4 Familien × 4 Verfahren × 2 κ-Stufen = 32 Missionen): `max |ΔH(0..60)| ≤ 2,69·10⁻⁸`.
5. **Die drei vorzeitig beendeten Missionen (`D < 60`, direkt aus `.npz`):**
   - `E1.1 ak old500@0 organic_30 s1`: `D = 56,1112`, `20/20` Runden, `r(56) = 0,9864`.
   - `E1.1 ak old500@0 organic_30 s2`: `D = 59,9429`, `20/20` Runden, `r(59) = 0,9505`.
   - `S8 ak old500@0 organic_30 s1`: `D = 56,1249`, `20/20` Runden, `r(56) = 0,9733` (`s2` beendet regulär `> 60`).
6. **Prüfung der Tabellen, von §25.4 und der Abbildungen:**
   - **Tabelle 25.2 (120 Zahlen) & Tabelle 25.3 (48 Zahlen):** `0` Abweichungen. Erholungsanteile (24-Dichten-Mittel) sinken bei RBF für **alle sechs** Arme (`dit630@0` `67,4 → 48,6 %`, `−18,8` Pp.; übrige fünf `−2,8` bis `−6,3` Pp.) und bei AK für fünf von sechs Armen (`−0,7` bis `−6,3` Pp.; nur `dit630@0` `86,1 → 87,5 %`).
   - **§25.4 Horizontscan (`D = 1..60`) & Baseline-Vergleiche:** Bei RBF `D = 45` liegen alle fünf Netzarme signifikant höher (`+0,0027` bis `+0,0117`, alle `p ≤ 0,0072 < 0,01`), `lin+A100` hat auf keinem der 60 Horizonte `p < 0,05`. Die Baseline-Vergleiche gegen `gpmi1`, `igreedy` und `tsp_ucb` stimmen exakt (`RBF dit630@0 − igreedy` `+3,83 [0,00; +6,67]`, `p = 0,012`; `RBF old500@0 − igreedy` `0,00 [−1,67; +5,35]`, `p = 0,16`).
   - **Abbildungen & Links:** `e1_sens/fig_s8_kappa.png` ist visuell sauber lesbar und entspricht den 24-Dichten-Mittelwerten. `reviews/check_144_report.py` meldet `0` defekte Links (`193`) und `0` fehlende Ausgaben (`48`).

---

## Kleinbefunde (direkt in `08_rq1_e1_1.md` §25 und `99_abschlussbericht.md` behoben)

- **m1 (`08 §25.4`, AK-Horizontscan über alle 60 Horizonte & `old500@0` gegen `igreedy`):** Ergänzt, dass bei AK neben `old500@0` (`D = 13..24` kleiner Vorteil bis `−0,008`, `D = 40..46` leichter Anstieg bis `+0,005`) auch `dit630@0` auf `D = 40..54` leicht höher liegt (`+0,003` bis `+0,005`, `p = 0,02–0,04`; `D = 45`: `+0,004`, `p = 0,037`) und `lin+A100` bei `D = 10..11` kurz darunter (`−0,006`/`−0,005`, `p = 0,008`/`0,034`), während alle drei `+A25`-Arme keinen einzigen Horizont mit `p < 0,05` aufweisen. Außerdem bei RBF ergänzt, dass für `old500@0` gegen `igreedy` anders als bei `dit630@0` weiterhin kein Unterschied sichtbar ist (`0,00 [−1,67; +5,35]`, `p = 0,16`).
- **m2 (`08 §25.5` & `99 §3.8`, tatsächliches κ-Mittel, Holm-Robustheit und fehlendes `tsp_ucb` in `99 §3.8`):**
  1. In `08 §25.5` präzisiert, dass das mittlere κ des Zeitplans über zwölf Nominalrunden `1,65`, über alle tatsächlich gefahrenen E1.1-Runden jedoch `1,51` beträgt (Zusatzrunden ab Runde 13 bleiben bei `0,3`).
  2. In `08 §25.5` präzisiert, dass `p_Holm = 1` bei `AK old500@0 H(60)` auch ohne die konservative `NaN`-Regel gilt (`p_raw = 0,663`).
  3. In `99 §3.8` (Zeile zu S8) ergänzt, dass neben Sun und `smc` auch **`tsp_ucb` mit κ = 1** fehlt (konsistent zu `08 §25.5`, da `tsp_ucb` dasselbe UCB-Planungsziel nutzt).
- **m3 (`08 §25.2`, Erholungsanteile über alle Arme):** Ergänzt, dass mit κ = 1 alle sechs RBF-Arme (`−2,8` bis `−18,8` Prozentpunkte) und fünf von sechs AK-Armen (`−0,7` bis `−6,3` Pp.) niedrigere Erholungsanteile zeigen.

Prüfstatus in `08_rq1_e1_1.md` §25, `99_abschlussbericht.md` (Kopfzeile, §3.8, §9.2, §10), `STATUS.md` und `decisions.md` aktualisiert.

## Reproduktion dieser Prüfung

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_s8_nonauthor.py
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_144_report.py
```
