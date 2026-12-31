# Unabhängige Nichtautor-Ergebnisprüfung: S4 · Zahl der ODE-Schritte in RQ1 (`08_rq1_e1_1.md` §23)

- **Prüfer:** Antigravity (Nichtautor; Auswertung, `reviews/e1_s4_supplement.py`, Abbildung `e1_sens/fig_s4_steps.png` sowie die S4-Abschnitte in `08_rq1_e1_1.md` §23 und `99_abschlussbericht.md` stammen von Claude Code, Commit `4b8f85796`).
- **Datum:** 31.12.2026, ~18:35 MEZ (ausschließlich CPU, ein Thread, `OPENBLAS_NUM_THREADS=1`, rein NumPy/SciPy/Standardbibliothek ohne PyTorch/JAX, streng lesend auf allen Lauf- und Archivordnern; laufende Ketten `e1_sens_chain.ps1 -Stage s6`, `ext_sequence.ps1`, `e1_7_missions_chain.ps1` und `w8_full_chain.ps1` blieben unberührt).
- **Prüfskript:** [verify_s4_nonauthor.py](verify_s4_nonauthor.py) (reproduziert alle 48 Übersichts-, 40 Verschiebungs- und 32 Stabilitätszeilen, prüft alle 1 800 Roh-`.npz`-Paare direkt, spielt 241 Roh-`.npz`-Missionen unabhängig per eigenem NumPy-GP-Posterior ohne `horizons.csv`/`missions.csv` nach und prüft alle Tabellen und Zahlen aus `08 §23` sowie die S4-Ergänzungen in `99_abschlussbericht.md`).

## Urteil

**Freigegeben nach drei Kleinpräzisierungen (`approve after minor fixes`).**

Alle registrierten Zahlen (`e1_sens/s4_steps/`), alle 60 Zellen in Tabelle 23.2, alle 24 Zellen in Tabelle 23.3, alle explorativen Zusatzrechnungen in §23.4 sowie die Zusammenfassungen in `99_abschlussbericht.md` stimmen rechnerisch exakt. Die explorative Einstufung (nur VAL, kein zusätzlicher CONF25-Lauf für 4 ODE-Schritte) und die Schlussfolgerung, dass die Antwort auf RQ1 unverändert bleibt, sind durch die Daten sauber gedeckt.

---

## Prüfergebnisse im Einzelnen

1. **Manifeste, Laufprotokoll und Vollständigkeit (`e1_s4_st4_val`, `e1_s4_st32_val` vs. `e1_1_main_val`):**
   - Beide Läufe endeten im ersten Durchgang ohne Wiederholung oder Fehler (`complete = true`, je `750/750` neue Missionen; `e1_s4_st4_val` `288,2 min`, `e1_s4_st32_val` `482,2 min`; GPU-Limit `1,60 GiB`, Spitze jeweils `1,59 GiB` reserviert / `1,39 GiB` belegt; `e1_sens_s4.log` Exit `0`).
   - Gegenüber `e1_1_main_val` unterscheidet sich im Manifest ausschließlich `planner.cfm_steps` (`4` bzw. `32` statt `16`); alle vier Checkpoint-Prüfsummen und alle 25 geteilten Code-Prüfsummen sind identisch. `analysis_config.json` nutzt `e1_0_href_val` und `d_max = 60,0`.
2. **Direkte Paarung in Roh-`.npz`:**
   - Über **alle 1 500 S4-Missionspaare** (`2` Kernel × `5` Netze × `25` Formen × `3` Seeds × `2` Stufen gegen E1.1) sowie **alle 300 Fest-Baseline-Paare** (`gpmi1` aus `e1_8_gpmi_val`, `tsp_ucb` aus `e1_9_smc_tsp_val`) sind Startkoordinaten (`start`) und Beobachtungsrauschen je Messindex (`obs_val - obs_clean`) bitidentisch (`0` Abweichungen).
3. **Unabhängige Reproduktion von `e1_sens/s4_steps/` (ohne Import von `analyze_e1_sensitivities.py` oder `e1_s4_supplement.py`):**
   - `sens_summary.csv` (48 Zeilen): `max |Δ| = 5,55·10⁻¹⁷`.
   - `sens_within_method.csv` (40 Zeilen inkl. 10 000er-Bootstrap-KIs und Holm über je 20 Tests): `max |Δ| = 0,00e+00`. Kleinstes `p_Holm`: `0,059215` (`RMDT90`, `AK old500@0 steps=4` und `RBF dit630@0 steps=4`) bzw. `0,086701` (`H(60)`, `RBF dit630@0 steps=4`).
     - **Rundungsrauschen bei Gleichständen:** Über alle 40 Verschiebungen tritt genau ein Fall auf (`rmdt90 ak steps=32 old500+A25`: `p = 0,385762` statt `0,385735`, nach Holm beide `1,0`); keine Entscheidung ändert sich.
     - **Zusatzregel bei `n_dropped_nan > 0`:** Bei `AK old500@0 H(60) steps=4 vs. 16` (`23/24` Dichten verbessert, `−0,00942 [−0,01313; −0,00783]`) beträgt der rohe p-Wert `0,0000908` und ohne die konservative `n_nan > 0 → p = 1`-Regel wäre `p_Holm = 0,001817` („rund 0,002“ in §23.2 stimmt).
   - `sens_contrast_stability.csv` (32 Zeilen): `max |Δ| = 0,00e+00`, `32/32` gleiches Vorzeichen wie E1.1, größtes unkorrigiertes `p = 0,004455 < 0,005`, `0` Rundungs-Gleichstandsfälle.
4. **Direkte Roh-`.npz`-GP-Nachrechnung (241 Missionen ohne `horizons.csv` oder `missions.csv`, eigene VAL-Dichtegitter in reinem NumPy aus read-only `ergodic_dataset_775.db`, `max |ΔH₀| = 1,85·10⁻⁸`):**
   - Vollständige 150-Missionen-Verschiebung `RBF dit630@0 steps=4 − 16`: `max |ΔH(0..60)| ≤ 5,27·10⁻⁸`, reproduziert `RMDT90 = −3,5000` (`p = 3,007·10⁻³`) und `H(60) = −0,00568` (`p = 4,335·10⁻³`) exakt.
   - Vollständiger 150-Missionen-Kontrast `RBF steps=4 dit630@0 − dit630+A25`: `max |ΔH(0..60)| ≤ 4,76·10⁻⁸`, reproduziert `RMDT90 = −11,8333` (`p = 1,816·10⁻⁵`) exakt.
   - Geschichtete AK-Stichprobe (16 Missionen über 4 Familien × 4 Zellen bei `steps=4/32`) sowie alle 3 vorzeitig beendeten AK-Missionen: `max |ΔH(0..60)| ≤ 2,42·10⁻⁸`.
5. **Die drei vorzeitig beendeten Missionen (`D < 60`, direkt aus `.npz`):**
   - `steps=16 ak old500@0 organic_30 s1`: `D = 56,1112`, `20/20` Runden, `r(56) = 0,9864`.
   - `steps=16 ak old500@0 organic_30 s2`: `D = 59,9429`, `20/20` Runden, `r(59) = 0,9505`.
   - `steps=32 ak old500@0 organic_30 s0`: `D = 54,7565`, `20/20` Runden, `r(54) = 0,9467`.
   - Bei `steps=4` endet **keine** der 750 Missionen vor `D = 60` (`0` Ausfälle).
6. **Prüfung der Tabellen und von §23.4 (nachträglich, explorativ):**
   - **Tabelle 23.2:** Alle `60/60` Werte (24-Dichten-Mittel `RMDT90` / Median `H(60)`) stimmen exakt.
   - **Runde-1-Bahnenergie:** `max |E_round1(RBF) − E_round1(AK)| = 0,000e+00` über alle 2 250 Missionen (beide Kernel teilen vor der ersten Beobachtung exakt denselben Prior, also ist das Planungsziel in Runde 1 für beide Kernel bitidentisch). Verhältnisse `steps=4 / 16` exakt bestätigt: `dit630@0` `3,746 [3,355; 4,483]` (`24/24`), `old500@0` `2,095 [1,916; 2,360]` (`24/24`), `+A25` `1,416` bis `1,521`.
   - **Rundenlängen und gleich viele Planungen:** Beide Definitionen (`starts < D` und `completed_rounds <= D + 1e-6`) liefern auf allen acht Zellen identische Paarzahlen (`75/75`, `70/75`, `60/75`, `51/75`, `49/75`, `22/75`), Mediane, KIs und p-Werte. `old500@0` mit AK fährt bei 4 Schritten im Median `4,975` statt `4,464` (`16`) bzw. `4,088` (`32`) Einheiten je Runde und plant bis `D = 60` im Mittel `1,56`-mal (`starts < D`) bzw. `1,59`-mal (`completed_rounds`) seltener.
   - **Vergleiche gegen `igreedy`, `tsp_ucb`, `gpmi1`:** Alle im Text genannten RMDT90-Abstände stimmen exakt (`RBF dit630@0 − igreedy` `−4,17 [−6,00; −1,67]`, `p = 0,0082`; `old500@0 − igreedy` `−3,33 [−4,67; +0,50]`, `p = 0,0177`; `AK` `+3,25` und `+3,83`; gegen `tsp_ucb` `+9,00 / +10,33` RBF und `+5,00 / +5,17` AK; gegen `gpmi1` `+14,17 / +15,33` RBF und `+3,33 / +3,42` AK, alle `p ≤ 0,024`).
   - **Abbildungen & Links:** `e1_sens/fig_s4_steps.png` ist visuell sauber lesbar und entspricht den 24-Dichten-Mitteln (`igreedy` `50,26 / 0,1832` RBF und `30,53 / 0,1169` AK; `tsp_ucb` `38,42 / 0,1626` RBF und `31,10 / 0,1113` AK), während `e1_sens/s4_steps/fig_e1_sensitivities.png` tatsächlich überlappende y-Achsenbeschriftungen aufweist. `reviews/check_144_report.py` meldet `0` defekte Links (`175`) und `0` fehlende Ausgaben (`46`).

---

## Kleinbefunde (direkt in `08_rq1_e1_1.md` §23 behoben)

- **m1 (§23.4, Stichprobengröße der Paargleichheit bei `old500@0` AK):** Zu den „22 von 75 Paaren“ bei `H(60)` fehlte die Angabe der verbleibenden Dichten (**10 von 24 Dichten**; bei `D = 45` sind es `49/75` Paare auf `18` Dichten). Ergänzt, damit die starke Filterung sofort sichtbar bleibt.
- **m2 (§23.4, `gpmi1`-Zahlen und `H(60)`-Abgrenzung bei AK):** Die konkreten RMDT90-Abstände zu `gpmi1` bei 4 Schritten (`+14,2` und `+15,3` bei RBF, `+3,3` und `+3,4` bei AK) ergänzt sowie präzisiert, dass bei AK mit 4 Schritten der Endfehler `H(60)` der rohen Netze nahe an `gpmi1` heranrückt (`+0,0033`, `p = 0,44` bzw. `+0,0005`, `p = 0,55`), während `tsp_ucb` und `gpmi1` bei der Erholungsstrecke `RMDT90` durchweg vorn bleiben.
- **m3 (§23.5, Einordnung der 3 vorzeitigen Enden):** Analog zu §22.6 ergänzt, dass alle drei vorzeitigen AK-Missionen von `old500@0` am 20-Runden-Limit bereits `r ≥ 0,947` erreicht hatten, während bei 4 Schritten wegen der längeren Runden keine Mission vor `D = 60` abbrach.

Prüfstatus in `08_rq1_e1_1.md` §23, `99_abschlussbericht.md` (Kopfzeile, §3.6, §9.2, §10), `STATUS.md` und `decisions.md` aktualisiert.

## Reproduktion dieser Prüfung

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_s4_nonauthor.py
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_144_report.py
```
