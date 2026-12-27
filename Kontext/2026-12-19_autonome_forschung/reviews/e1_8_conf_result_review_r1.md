# E1.8-CONF (`gpmi1` auf CONF25, #150) · Unabhängige Ergebnisprüfung

**Urteil: Nach kleinen Textkorrekturen freigegeben (gültig für CONF25 bei übereinstimmendem Planungs- und Bewertungs-GP; der Test mit fehlspezifizierter Längenskala folgt in #151).**

Antigravity, 27.12.2026 · **Nichtautor der Durchführung, des Nachtrags und des Berichts** (Lauf, `reviews/e1_8_conf_supplement_150.py`, `08_rq1_e1_1.md §18.5`, `99_abschlussbericht.md`-Ergänzungen und `decisions.md`-Auswertung stammen von Claude Code, Commit `777c269af`).  
*Offenlegung:* Das Auswertungsskript `analyze_e1_gpmi_conf.py` wurde ursprünglich von Antigravity erstellt (`cea7eaac0`) und vor der ersten Mission unabhängig von Claude Code geprüft und um den erweiterten Fensterschutz ergänzt ([e1_8_conf_implementation_r1.md](e1_8_conf_implementation_r1.md), `7596b9e4a`). Sämtliche Kennzahlen, GP-Posterioren, Informationsgewinne, Erholungszeiten, `E_truth(60)`-Werte und statistischen Kontraste wurden deshalb **vollständig unabhängig direkt aus den Rohdateien** (`missions/*.npz`, `*.json`, `h_ref.json`, `e18_primary.csv`, `horizons.csv`, `rounds_info.csv`) ohne Import von `analyze_e1_gpmi_conf.py`, `e1_8_conf_supplement_150.py`, `analyze_e1_truth.py`, `analyze_e1_info.py` oder `analyze_rq1_combined.py` nachgerechnet ([verify_150_e18_conf_nonauthor.py](verify_150_e18_conf_nonauthor.py), rein CPU, ein Thread, lesend, keine laufende GPU-Kette gestört).

## 1 Unabhängig geprüfte Punkte

| Prüfpunkt | Umfang | Ergebnis |
|---|---|---|
| Manifest, Code-Hashes & Paarung mit E1.6 | `manifest.json` + alle `150` Missionen (`.json`/`.npz`) | **0 Abweichungen** bei Code-, Checkpoint-, Wahrheits- und Konfigurations-Hashes; `150/150` Missionen vollständig (`min D_final = 61,23`, `0` vorzeitige Enden, `0` konkurrierende Runden); exakte Start- (`max |Δ| = 0,0`), Abstands- (`ds = 5/64`, `max |Δ| = 0,0`) und Rauschpaarung (`max |Δ| = 2,22·10⁻¹⁶`) |
| GPU-Überlappungsfreiheit | Zeitstempel `w8_axis_chain.log`, `GF2-s42/eval`, `e1_8_conf_chain.log`, Missionsdateien | **0 s GPU-Überlappung:** `GF2-s42`-Training endete `05:37:34`, `e1_8_gpmi_conf` lief `05:39:48–06:33:43` (Dateien `05:40:06–06:33:40`), `GF2-s42 eval_w8` begann erst `06:38:41` (`+4 min 58 s` danach) |
| Eigener GP-Posterior & gemeinsamer Informationsgewinn | alle `75/75` RBF-Missionen + `15` AK-Missionen (4 Familien × 3 Seeds + alle 6 nicht erholten AK-Läufe) | **`max |H_own − horizons.csv| = 3,93·10⁻¹³`** (RBF) / **`3,28·10⁻¹³`** (AK); **`max rel IG-Fehler = 3,62·10⁻¹²`** (RBF) / **`7,07·10⁻¹³`** (AK); `max |H(mu_npz) − rounds_info| = 0,0` |
| Anhaltende Erholung (`RMDT90`, `RMDT75`, `RMRT90`) | alle `1 350` Missionen (`e1_6_conf` + `e1_8_gpmi_conf`) + `RMRT90` direkt aus `.npz`-`mu`-Gittern | **0 Abweichungen** bei `rec90/time90/rec75/time75`; `RMRT90` `7,533 [6,853; 8,227]` (RBF) und `7,547 [6,680; 8,440]` (AK) direkt aus Rohgittern bestätigt; alle 7 nicht erholten Läufe bestätigt (`1` RBF `r(60)=0,8962`, `6` AK `r(60) ∈ [0,8523; 0,8913]`, davon 4 auf `conf_ana_poly_complex_900011/900012`) |
| 12 registrierte Primärkontraste (`F-E18-CONF-RMDT90`, `F-E18-CONF-H_mean`) | 25 CONF25-Dichten, einseitiger Wilcoxon in VAL-Richtung, Holm über je 6 | **`max |ΔMed| = 4,72·10⁻¹³`**, **`max |Δp_Holm| = 0,0`**, **`max |ΔKI| = 3,90·10⁻¹³`** (KIs auch unter Bootstrap-Seed 42 identisch); alle 12 Urteile (`7 confirmed`, `1 conf_only`, `4 not_confirmed`, `0 contradicted`) und Gewinnzahlen bestätigt |
| 98 explorative Kontraste & 16 Zellzeilen | alle 7 E1.6-Gegner × 7 Endpunkte × 2 Kernel | **`max |ΔMed| = 4,87·10⁻¹³`**, **`max |Δp_two| = 0,0`**; Kurzfenster-Schutz bei `ak old500@0` (`3` Missionen auf `H_mean`/`H_late`/`H_60` → `p = 1,0`, `H_early`/`H_mid` ungeschützt) korrekt |
| Unabhängiges `E_truth(60)` aus Rohpfaden | alle `1 350` Missionen (`path_xy`, eigene `96×96`-Kosinus-Mittelpunktquadratur, Skala `300`) | **`max |ΔFaktor| = 1,17·10⁻¹²`**, **`max |Δp| = 0,0`** über alle 14 Zeilen (`rbf vs dit630@0: 2,1593 [1,8925; 2,3302]`; `ak vs dit630@0: 1,0047 [0,6357; 1,9140]`; `ak vs igreedy: 0,4763 [0,3033; 0,6971]`) |
| Phasenränge & Formfamilien | alle 9 Verfahren bei `D ∈ {5,10,15,20,30,45,60}` + 4 Familien AK `RMDT90` | RBF Rang `1/9` ab `D = 15..60` (`9/9` bei `D = 5`, `2/9` bei `D = 10`), AK nirgends Rang 1 (`9, 9, 7, 3, 2, 3, 2`); ein Zählfehler bei Polygonen gefunden (siehe Befund m1) |

## 2 Befunde und vorgenommene Korrekturen

- **Keine blockierenden oder wesentlichen Befunde.** Alle zwölf registrierten Vergleiche, Urteile, Konfidenzintervalle, `E_truth`-Faktoren, Erholungsquoten und Planungszeiten stimmen exakt.
- **m1 (korrigiert) · Fehlzählung bei Polygonen in `08_rq1_e1_1.md §18.5`:** Der Text nannte „Auf Polygonen liegt wie auf VAL meist `igreedy` vorn (5 von 7).“ Tatsächlich ist `conf_ana_poly_900008` ein exakter Gleichstand (`gpmi1 = 24,333`, `igreedy = 24,333`, `Δ = 0,000`); `igreedy` liegt auf **4 von 7** Polygonen vorn (`gpmi1` auf 2, 1 Gleichstand; Median `+4,67`). Im Nachtragsskript war nur `better 2/7` ausgegeben und still als `7 − 2 = 5` ergänzt worden. In `08 §18.5` korrigiert.
- **m2 (korrigiert) · Rundungsabweichung in der Kennzahlentabelle `08 §18.5`:** Für `AK dit630@0` stand bei `Runden (RMRT90)` `7,9 [7,2; 8,7]`; die geprüfte E1.6-Tabelle (`runs/e1_6_conf/analysis/stats_info/recovery_rounds.csv`) weist für das gemeinsame Limit `K = 12` `7,907 [7,147; 8,667]` aus, also **`[7,1; 8,7]`** (`7,213` gehört zu `rmrt_all_rounds`). Zudem wurde die Tabellenkopf-Notiz auf „H(60), Planung und Info/m als Mediane“ präzisiert.
- **m3 (korrigiert) · Vermischte `Info/m`-Definition in `99_abschlussbericht.md §3.5` (durch Quervergleich §18.2 vs. §18.5 entdeckt):** In `99 §3.5` hieß es „Über die ganze Mission erreicht `gpmi1` bei RBF 5,20 Nats je Meter, `igreedy` 4,17.“ Diese Zahlen stammen aus `08 §18.2` und sind der **Median über einzelne Runden** (`info_gain_per_m` fällt von Runde 0 bis 12 stark ab); über die gesamte Mission (Gesamtgewinn durch Gesamtstrecke) erreicht `gpmi1` bei RBF **`10,58` Nats/m** (VAL und CONF25) gegen **`9,42`/`9,38` Nats/m** für `igreedy`. In `99 §3.5` präzisiert, sodass kein Widerspruch mehr zu `08 §18.5` (`10,6` vs. `9,4`) entsteht.

## 3 Statistische Einordnung (ohne Änderungsbedarf)

- **Vorzeichen gegen einseitigen p-Wert bei `RMDT90 AK gpmi1 vs igreedy`:** Auf VAL war der Median `+0,17` (Testrichtung `greater`), auf CONF25 ist der Median `−1,67` (`13/25` besser für `gpmi1`, `11/25` schlechter, 1 Gleichstand), dennoch liegt `p_one = 0,229 < 0,5`. Ursache sind die großen positiven Differenzen auf den nicht erholten `gpmi1`-Läufen (`mean_diff = +1,60`, z. B. `+19,67` auf `conf_ana_poly_complex_900012`), die die Summe der positiven Vorzeichenränge über die Hälfte heben. Rechnerisch korrekt und stützt die vorsichtige Deutung „kein Unterschied gesichert“.
- **Nicht geprüft:** 60 der 75 AK-Missionen wurden über ihre `horizons.csv` statt per eigener AK-GP-Matrixinvertierung geprüft (alle 15 geprüften AK-Missionen, darunter sämtliche 6 nicht erholten Läufe, stimmen auf `3,3·10⁻¹³`). Die E1.6-Referenzarme gelten gemäß ihrer eigenen Prüfung ([e1_6_result_review_r1.md](e1_6_result_review_r1.md)).

## 4 Reproduktion

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
.venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_150_e18_conf_nonauthor.py
```
