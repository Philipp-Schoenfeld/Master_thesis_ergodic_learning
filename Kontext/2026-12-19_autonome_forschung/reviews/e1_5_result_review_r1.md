# E1.5 mit Hindernissen (`dice6`, VAL) · Unabhängige Ergebnisprüfung (Teil von #140)

**Urteil: Nach Korrekturen freigegeben (gültig für VAL, ein Hindernislayout; Vergleiche roher Netze und Hindernisstrafen bleiben explorativ).**

Antigravity, 26.12.2026 · **Nichtautor der Auswertung und des Berichts** (Auswertung, `08 §11`, `99`-Ergänzungen und [Vorprüfung](e1_5_precheck_140.md) stammen von Claude Code, Commits `5c9a12a82` und `b29c1036f`).  
*Offenlegung:* Das Hilfsskript `analyze_e14_e15_report.py` (für Strafen, verdeckte Masse, 15-Seed-Kontrolle und Abbildung) wurde ursprünglich von Antigravity angelegt und von Claude Code für E1.5 ausgeführt/angepasst. Sämtliche von diesem Skript sowie von den übrigen E1.5-Skripten erzeugten Kennwerte wurden deshalb **vollständig unabhängig aus den Rohdateien** (`surveys.csv`, `horizons.csv`, `missions.csv`, `rounds.csv`, `.json`/`.npz`) ohne Aufruf der Auswertungsskripte nachgerechnet ([verify_140_e15_nonauthor.py](verify_140_e15_nonauthor.py), rein CPU, ein Thread, lesend, keine laufende GPU-Kette berührt).

## 1 Nachgerechnete Punkte (alle Lücken aus der Vorprüfung geschlossen)

| Prüfpunkt | Umfang | Ergebnis |
|---|---|---|
| `H_ref` aus Rohvermessungen | alle 300 Zeilen (`e1_0_href_val_dice6/surveys.csv`) → 50 Einträge | **0 Abweichungen** (`max |Δ| ≤ 10⁻¹²`); einzige Streuungsausnahme bleibt `rbf:rand_gmm_complex_0` (`0,1370 > 0,10`); `H_ref(dice6) − H_ref(free)` im Median `+0,0267` (RBF, `23/25` höher) bzw. `+0,0139` (AK, `19/25` höher) |
| 15-Seed-Referenzkontrolle (`0,0999` statt `0,1049`) | alle 24 Missionen auf `rbf:rand_gmm_complex_0` + 10 F1-Tests | **0/24 Missionen** und **0/10 F1-Urteile** geändert; höchstes `r(60)` unter `0,0999` ist `0,8385` (weit unter `0,90`) |
| F1-Konfidenzintervalle und Wilcoxon-Methoden | alle 10 primären Vergleiche (24 Dichten, 75 Paare) | Alle 10 KIs reproduziert (`max |Δ| = 3,3·10⁻¹³`); die kleine Abweichung unkorrigierter RBF-p-Werte in der Vorprüfung rührt von Bindungen/Nulldifferenzen (exakt vs. Näherung); alle 10 Vergleiche bleiben `p_Holm ≥ 0,47` |
| `E_truth(30)` und `E_truth(60)` aus Rohpfaden | 32 geschichtete `.npz`-Pfade (2 Kernel × 4 Formen × 4 Verfahren, Seed 0) | Unabhängige NumPy-Fourier-Rechnung (`96×96`, unnormierter Kosinus, Skala `300`): **`max |ΔE30| = 1,26·10⁻¹²`**, **`max |ΔE60| = 1,27·10⁻¹²`** |
| Planungsfrequenz-Kontrollen K1 und K2 | alle 4 K1-Kontraste (Runde 12) und 4 K2-Kontraste (`D = 45`) | K1 exakt reproduziert (`ΔH`, `ΔD`, `p_Holm` identisch); K2-Achsenabschnitte im gewichteten Einheiten-OLS bestätigt (`−0,009` bis `−0,033`) |
| Freiräumlast, Notumweg, Rundenlänge | alle 1 200 rohen `.json`-Dateien (`obs_viol_ref > 10⁻⁴`, `obs_fallback`) | **`max |Δ| = 0,0`** gegen `obstacles/by_method.csv` |
| Verdeckte Zielmasse & 32 Rangkorrelationen | 25 Formen auf `64×64`-Gitter + alle 32 Spearman-Tests | **`max |Δ| = 0,0`** gegen `truth_mass.csv` (`4,8–34,9 %`, Median `16,3 %` über 25 Formen / `16,4 %` über 24 Dichten) und `e15_mass_obstruction_sensitivity.csv`; genau `1/32` unbereinigt unter `0,05` (`0,0489`) |
| AK-Beliefs außerhalb der Vorprüfung | 8 neue AK-Missionen (`cjk_10`, `cjk_20`, `rand_ana_poly_10`, `rand_gmm_10`, Seed 1) | Eigene NumPy/SciPy-Posterior-Rechnung: **`max |H − csv| = 1,23·10⁻¹³`**, 0 Zensierungsabweichungen |
| Kurzfenster-Sensitivität `organic_30` (`D = 60`) | 4 vorzeitige AK-Enden (`dit630@0` 1×, `old500@0` 3×) | Konservatives LOCF (`n = 24` Dichten) ändert keines der 6 AK-`H(60)`-Urteile (`old500@0` bleibt `p_Holm ≥ 0,38`, `dit630@0` unverändert) |
| Abbildung `fig_e1_5_obstacles.png` | visuelle Prüfung aller 4 Tafeln | Sauber im Projektstil, englische Beschriftungen, `n/a` für `igreedy`/`lawn` in Tafel (d), expliziter `H_ref`-Hinweis in Tafel (b) |

## 2 Befunde und vorgenommene Korrekturen

- **Keine blockierenden Befunde.** Protokoll, Fingerabdrücke (`fdf83719d`, 1 200/1 200 Missionen in einem Aufruf), 0 Kollisionen und sämtliche Tabellen sind konsistent.
- **M1 (korrigiert) · Duplikat-Umkehr bei RBF (`A = greek_upper_0`):** Die Kurzantwort (`08 §11` und `99 §1`) schrieb, `dit630@0` habe auf *beiden* Kerneln den höchsten Erholungsanteil (`89 %` AK, `41 %` RBF). Das gilt nur für das ungewichtete 75-Missionen-Mittel (`dit630@0` `41,3 %` / RMDT90 `54,6` gegen `old500@0` `38,7 %` / `54,6`), das die identische Dichte `A = greek_upper_0` doppelt zählt (`dit630@0` dort 5/6 erholt, `old500@0` 0/6). In der **registrierten 24-Dichten-Gewichtung** (`recovery_by_method.csv`) liegt bei RBF dagegen `old500@0` hauchdünn vorn (`40,3 %` / `54,3` gegen `39,6 %` / `54,7`). In `08 §11` (Kurzantwort und §11.2) sowie `99 §1` präzisiert.
- **M2 (korrigiert) · Übertragungsfehler in `08 §11.4`:** Für `AK: old500@0 − igreedy` (`RMDT90`) stand im Text `[−0,50; +5,50]`; im CSV (`stats_truth/contrasts.csv`) und in der Nachrechnung ist die Obergrenze **`+5,00`**. Korrigiert.
- **M3 (ergänzt) · Fehlender `n = 23`-Hinweis bei `D = 60` in `08 §11.4`:** Da bei `ak old500@0` alle drei Seeds von `organic_30` vor `D = 60` enden, beruhen dessen `H(60)`- und `E_truth(60)`-Vergleiche auf **23/24 Dichten (72/75 Paaren)** (`ak dit630@0`: 24/24 Dichten, 74/75 Paare). Ergänzt samt LOCF-Sensitivität (`n = 24`, keine Urteilsänderung).
- **m1 (präzisiert) · Definition von „vor der Freiräumung“ in `08 §11.5`:** `obs_viol_ref > 10⁻⁴` prüft den **aufgeblasenen** Radius `0,09` am bereits ausgewählten Kandidaten aus 16 Vorschlägen, wobei die Netze bereits mit Hindernisführung (`obstacle_guidance`) sampeln. Das unterscheidet sich klar von den ungeführten `S0`-Netzen in E2.3 (`98–100 %` physische Verletzung). Im Text ergänzt.
- **m2 (fachliche Einordnung zur `igreedy`-Fairness, ergänzt in `08 §11.5`):** Die direkte Auswertung der gespeicherten Beobachtungen erklärt den starken Einbruch von `igreedy` mechanisch mit: Weil `obstacle_greedy_fn` `sd` im aufgeblasenen Kreis (`r = 0,09`) auf null setzt, während `greedy_gain_path_fn` mit einer ungeschnittenen Sensorscheibe (`r = 0,06`) punktet, meidet `igreedy` den Randbereich (`r ≤ 0,11`) fast vollständig (nur **`2,5 %`** der Messungen bei RBF / **`3,3 %`** bei AK, gegenüber `10–13 %` bei den Netzen, `19 %` bei `lin+A100` und `28 %` bei `lawn`). Gleichzeitig schrumpft der freie Füllradius bei den übrigen Verfahren um `0,009–0,022`, bei `igreedy` praktisch nicht (`+0,0002` / `−0,0008`). Die Einschätzung in `08 §11.5`, dass der Befund nur für diese einfache Hindernisergänzung gilt, ist damit nicht nur angemessen, sondern direkt aus den Beobachtungsdaten belegt.

## 3 Bewertung der methodischen Deutung

- **F1 unter starker RBF-Zensierung:** Angemessen zurückhaltend formuliert (5–17 % Erholung in F1 → Nullmediane bedeuten meist „beide nicht erholt“; explizit keine Gleichwertigkeit behauptet).
- **Vier vorzeitige Enden (`organic_30`):** Konservativ als nicht erholt (`RMDT90 = 60`) gewertet, Ausschluss bei `H(60)`/`E_truth(60)` nun mit expliziter Fallzahl (`23/24` Dichten) und bestandener LOCF-Kontrolle dokumentiert.
- **Planungszeiten:** Richtigerweise nicht ausgewertet, da keine Konkurrenzfenster protokolliert sind.
- **Referenzausnahme `rbf:rand_gmm_complex_0`:** Vor den Missionen protokolliert, unabhängig aus den 300 Vermessungen geprüft und durch die 15-Seed-Kontrolle (0/24 Missionen geändert, `max r(60) = 0,8385`) vollständig abgesichert.

## 4 Reproduktion

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:CUDA_VISIBLE_DEVICES='-1'
.venv/Scripts/python.exe -u Kontext/2026-12-19_autonome_forschung/reviews/verify_140_e15_nonauthor.py
```
