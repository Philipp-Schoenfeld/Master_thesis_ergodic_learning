# Unabhängige Nichtautor-Ergebnisprüfung: S6 · Startpunkt aus der wahren Dichte in RQ1 (`08_rq1_e1_1.md` §24)

- **Prüfer:** Antigravity (Nichtautor; Auswertung, `reviews/e1_s6_supplement.py`, Abbildung `e1_sens/fig_s6_start.png` sowie die S6-Abschnitte in `08_rq1_e1_1.md` §24 und `99_abschlussbericht.md` stammen von Claude Code, Commit `5155fb823`).
- **Datum:** 01.01.2027, ~06:25 MEZ (ausschließlich CPU, ein Thread, `OPENBLAS_NUM_THREADS=1`, rein NumPy/SciPy/Standardbibliothek ohne PyTorch/JAX, streng lesend auf allen Lauf- und Archivordnern; laufende Ketten `e1_sens_chain.ps1 -Stage s8`, `ext_sequence.ps1`, `e1_7_missions_chain.ps1` und `w8_full_chain.ps1` blieben unberührt).
- **Prüfskript:** [verify_s6_nonauthor.py](verify_s6_nonauthor.py) (reproduziert alle 44 Übersichts-, 32 Verschiebungs- und 16 Stabilitätszeilen ohne Import der Analyse- oder Ergänzungsskripte, prüft alle 1 200 Roh-`.npz`-Paare direkt auf Start- und Rauschidentität, spielt 332 Roh-`.npz`-Missionen unabhängig per eigenem NumPy-GP-Posterior ohne `horizons.csv`/`missions.csv` nach und auditiert sämtliche Tabellen, alle 41 ganzzahligen Horizonte `D = 20..60` sowie die S6-Ergänzungen in `99_abschlussbericht.md`).

## Urteil

**Freigegeben nach drei Kleinpräzisierungen (`approve after minor fixes`).**

Alle registrierten Zahlen (`e1_sens/s6_start/`), alle 80 Zellen in Tabelle 24.2, alle 48 Zellen in Tabelle 24.3, die Roh-`.npz`-Start-/Rauschpaarung, die Vergleiche roher Netze mit `igreedy` sowie die Zusammenfassungen in `99_abschlussbericht.md` stimmen rechnerisch exakt. Die Kennzeichnung als „nicht blind“ und explorativ (nur VAL, keine Folgeläufe) sowie die Schlussfolgerung, dass die Antwort auf RQ1 nicht an der Startregel hängt, sind durch die Daten sauber gedeckt.

---

## Prüfergebnisse im Einzelnen

1. **Manifest, Laufprotokoll und Vollständigkeit (`e1_s6_truthstart_val` vs. `e1_1_main_val`):**
   - Der Lauf endete im ersten Durchgang ohne Wiederholung oder Fehler (`complete = true`, `1 200/1 200` neue Missionen, `skipped_existing = 0`, `resumes = []`, `540,5 min`, GPU-Limit `1,60 GiB`, Spitze `1,59 GiB` reserviert / `1,39 GiB` belegt; CPU-Analyse `7 182 s`, `max |H(D=0) - H0| = 0,00e+00`; `e1_sens_s6.log` Exit `0`).
   - Gegenüber `e1_1_main_val` unterscheidet sich im Manifest ausschließlich der Block `sensitivity_extension` (`start_mode = 'truth'`, `lengthscale = 0,08`, `version = 'blind_sensitivities_v1'`); alle vier Checkpoint-Prüfsummen und alle 25 geteilten Code-Prüfsummen sind identisch. `analysis_config.json` nutzt `e1_0_href_val` und `d_max = 60,0`.
2. **Direkte Paarung in Roh-`.npz` (alle 1 200 Missionspaare):**
   - Alle acht Verfahren (`igreedy`, `dit630@0`, `old500@0`, `lin+A100`, `dit630+A25`, `old500+A25`, `unet630+A25`, `lawn`) **und** beide Kernel (`rbf`, `ak`) teilen sich je `(Form, Seed)` bitidentisch denselben Start (`bad_m = 0`, `bad_k = 0`).
   - Das Beobachtungsrauschen je Messindex (`obs_val - obs_clean`) stimmt über alle 1 200 Paare mit `e1_1_main_val` bitgenau überein (`max |Δ| = 2,22·10⁻¹⁶`).
   - Startabstand `truth` vs. `blind` über alle 75 `(Form, Seed)`-Paare: Median `0,3364` (Mittel `0,3665`, Bereich `0,0510` bis `1,0117`). Alle 75 S6-Starts liegen in `[0, 1]²`, davon `10/75` außerhalb der blinden `start_box [0,1; 0,9]²`.
   - Wahre Dichte (96×96-Gitter, Max = 1) direkt am Startpunkt: blind Median `0,2086` (`65,3 % > 0,05`, `24,0 % > 0,5`) → S6 Median `0,5599` (`97,3 % > 0,05`, `60,0 % > 0,5`). Am ersten Messpunkt von `dit630@0` (RBF, wegen `SpacedSensor` erst nach `ds = 5/64` entlang des ersten Segments): `0,2007` (`69,3 % > 0,05`) → `0,4687` (`85,3 % > 0,05`).
3. **Unabhängige Reproduktion von `e1_sens/s6_start/` (ohne Import von `analyze_e1_sensitivities.py` oder `e1_s6_supplement.py`):**
   - `sens_summary.csv` (44 Zeilen): `max |Δ| = 5,55·10⁻¹⁷`; `rec90 == (r(60) >= 0,90)` über alle 2 400 Missionen (`0` Abweichungen).
   - `sens_within_method.csv` (32 Zeilen inkl. 10 000er-Bootstrap-KIs und Holm über je 16 Tests): `max |Δ| = 5,55·10⁻¹⁷`. Kleinstes `p_Holm`: `0,129751` (`RMDT90`, `AK dit630+A25`, `p_raw = 0,00811`) bzw. `1,000000` (`H(60)`, kleinstes `p_raw = 0,10738` bei `RBF lawn`; auch ohne die konservative `NaN`-Regel für `AK old500@0` bleibt `p_Holm = 1,000`, da `p_raw = 0,9888`).
     - **Rundungsrauschen bei Gleichständen:** Fünf von 32 Zeilen zeigen kleine Verschiebungen durch Fließkomma-Gleichstandsauflösung (`AK dit630+A25`: `0,00811` vs. `0,00739`, Holm `0,1298` vs. `0,1182`; `RBF igreedy`: `0,0617` vs. `0,0726`; `AK lawn`: `0,732` vs. `0,747`; `AK igreedy` und `AK old500+A25`: `< 10⁻⁴`); keine einzige Entscheidung ändert sich.
   - `sens_contrast_stability.csv` (16 Zeilen): `max |Δ| = 0,00e+00`, `16/16` gleiches Vorzeichen wie E1.1, größtes unkorrigiertes `p = 0,000294 < 0,0003`, `0` Rundungs-Gleichstandsfälle.
4. **Direkte Roh-`.npz`-GP-Nachrechnung (332 Missionen ohne `horizons.csv` oder `missions.csv`, eigene VAL-Dichtegitter in reinem NumPy aus read-only `ergodic_dataset_775.db`, `max |ΔH₀| = 1,85·10⁻⁸`):**
   - Vollständige 150-Missionen-Verschiebung `RBF dit630@0 truth − blind`: `max |ΔH(0..60)| ≤ 4,75·10⁻⁸`, reproduziert `RMDT90 = −0,1667` (`p = 0,4327`) und `H(60) = −0,00117` (`p = 0,5088`) exakt.
   - Vollständige 150-Missionen-Verschiebung `RBF igreedy truth − blind`: `max |ΔH(0..60)| ≤ 3,74·10⁻⁸`, reproduziert `H(5) = −0,0170 [−0,0490; +0,0057]` (`p = 0,0951`) direkt ab Rohmessungen.
   - Geschichtete AK-Stichprobe (4 Familien × 4 Verfahren × 2 Startregeln = 32 Missionen) plus alle 3 vorzeitig beendeten AK-Missionen: `max |ΔH(0..60)| ≤ 2,49·10⁻⁸`.
5. **Die drei vorzeitig beendeten Missionen (`D < 60`, direkt aus `.npz`):**
   - `blind ak old500@0 organic_30 s1`: `D = 56,1112`, `20/20` Runden, `r(56) = 0,9864`.
   - `blind ak old500@0 organic_30 s2`: `D = 59,9429`, `20/20` Runden, `r(59) = 0,9505`.
   - `truth ak old500@0 organic_30 s1`: `D = 59,4998`, `20/20` Runden, `r(59) = 0,9953` (`s2` beendet hier regulär bei `D = 60,5646`, `rec90 = True`).
   - Im gepaarten `H(60)`-Vergleich entfallen deshalb `s1` und `s2` (`n_dropped_nan = 2`), während `s0` erhalten bleibt (`n_units = 24`).
6. **Prüfung der Tabellen, von §24.4 und der Abbildungen:**
   - **Tabelle 24.2 (80 Zellen) & Tabelle 24.3 (48 Zellen):** Sämtliche Zahlen stimmen exakt (ein exakter Rundungs-Mittelpunkt bei `RBF dit630+A25 truth RMDT90 = 58,250000`, im deutschen Text kaufmännisch als `58,3` gerundet). Größte Erholungsanteil-Schwankungen (24 Dichten): `RBF dit630@0` `67,4 % → 58,3 %` (`−9,0` Prozentpunkte), `AK old500+A25` `67,4 % → 75,7 %` (`+8,3` Pp.), `AK dit630@0` `86,1 % → 93,1 %` (`+6,9` Pp.).
   - **Vergleiche roher Netze gegen `igreedy` (§24.4):** Exakt bestätigt (`AK dit630@0 − igreedy` RMDT90 `+1,50 [+0,00; +8,67]`, `p = 0,010` vs. blind `+5,58 [+1,33; +8,67]`, `p = 0,0012`; `AK old500@0 − igreedy` `+5,75 [+2,67; +12,00]`, `p = 0,00037`; `RBF old500@0 − igreedy` `−2,17 [−5,33; −0,33]`, `p = 0,022`; `RBF dit630@0 − igreedy` `−0,83 [−4,00; +0,00]`, `p = 0,29`).
   - **Abbildungen & Links:** `e1_sens/fig_s6_start.png` ist visuell sauber lesbar und entspricht den 24-Dichten-Mittelwerten. `reviews/check_144_report.py` meldet `0` defekte Links (`188`) und `0` fehlende Ausgaben (`47`).

---

## Kleinbefunde (direkt in `08_rq1_e1_1.md` §24 behoben)

- **m1 (§24.1, wahre Dichte am Startpunkt selbst vs. erster Messpunkt):** Ergänzt, dass die wahre Dichte direkt am Startpunkt `start` stärker steigt (Median `0,21 → 0,56`, Anteil `> 0,05` von `65 %` auf `97 %`, `10/75` S6-Starts außerhalb der blinden `start_box [0,1; 0,9]²`), während die genannten `0,20 → 0,47` am ersten Messpunkt (`ds = 5/64` entlang des ersten Segments) gemessen werden. Das zeigt, dass der Eingriff am Startpunkt klar greift.
- **m2 (§24.4, Median vs. Mittelwert, `lawn` bei `D = 1..2` und exakte Horizontgrenze `D = 20..60`):**
  1. Klargestellt, dass die Textzahlen in §24.4 gepaarte **Mediane** über 24 Dichten sind (die Abbildung zeigt **Mittelwerte**; bei `RBF igreedy H(5)` liegt der Mittelwert bei `−0,027 [−0,052; −0,003]`, der Median bei `−0,017 [−0,049; +0,006]`, `p = 0,095`).
  2. Ergänzt, dass auch `lawn` auf `D = 1..2` sofort profitiert (Anfahrt vom Start über das Ziel: `D = 1` AK `−0,055`, `p = 0,006`, RBF `−0,026`, `p = 0,025`), dies aber schon bei `D = 5` verschwunden ist (`p ≥ 0,77`), und dass bei `igreedy` (AK) unkorrigiert noch bei `D = 11` ein kleiner Vorteil steht (`−0,010`, `p = 0,037`), bevor er ab `D = 12` verschwindet (bei `lawn` AK zudem eine kleine Delle von `−0,003` bis `−0,004` bei `D = 18..26`, im Bild erkennbar).
  3. Präzisiert, dass `< 0,007` für die vier ausgewerteten Stützpunkte `{20, 30, 45, 60}` gilt (max. `0,0064`), während über **alle** 41 ganzzahligen Horizonte `D = 20..60` zwei Zellen leicht darüber liegen (`RBF old500+A25` bei `D = 22`: `−0,0086`, `RBF unet630+A25` bei `D = 27`: `+0,0092`, beide `p = 0,074`; alle 656 Zellen `< 0,010`).
- **m3 (§24.5, Seed-Zuordnung der 3 vorzeitigen Enden und Holm-Robustheit):** Präzisiert, dass in E1.1 `s1` (`D = 56,11`) und `s2` (`D = 59,94`) und in S6 nur `s1` (`D = 59,50`) vor `D = 60` enden, weshalb in der gepaarten `H(60)`-Differenz zwei Seeds entfallen (`n_units = 24` über `s0` erhalten) und `p_Holm = 1` auch ohne die konservative `NaN`-Regel gilt (`p_raw = 0,989`).

Prüfstatus in `08_rq1_e1_1.md` §24, `99_abschlussbericht.md` (Kopfzeile, §3.8, §9.2, §10), `STATUS.md` und `decisions.md` aktualisiert.

## Reproduktion dieser Prüfung

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_s6_nonauthor.py
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_144_report.py
```
