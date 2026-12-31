# Unabhängiges Nichtautor-Review (#167): E1.7-Abweichung, Startdatei und angepasste Auswertung (`91ba45801`, `d0f515a86`)

- **Prüfer (Nichtautor):** Antigravity (Autor der Commits `91ba45801` und `d0f515a86`: Claude Code)
- **Datum:** 31.12.2026 · 06:35 MEZ
- **Geprüfte Unterlagen und Dateien:**
  - `Kontext/2026-12-19_autonome_forschung/decisions.md` (Einträge `31.12.2026 06:30` und `06:23 MEZ`, abgeglichen gegen die Erstregistrierung `24.12.2026 08:45 MEZ` und die 5-%-Streuungsregel `28.12.2026 05:55 MEZ`)
  - `Kontext/2026-12-19_autonome_forschung/99_abschlussbericht.md` (Änderungen in §9.2 und §11 aus `91ba45801`)
  - `Kontext/2026-12-19_autonome_forschung/runs/logs/e1_7_missions_chain.ps1` und `test_e1_7_missions_chain.ps1`
  - `thesis_architecture/research_2026_12/analyze_e17_amended.py` und `tests/test_e17_amended.py`
  - Read-only-Bestandsprüfung von `runs/e1_0_href_stress/{h_ref.json,status.json,surveys.csv}`, `runs/logs/e1_sens_e17.log` sowie `runs/e1_0_href_{val,conf}/h_ref.json`
- **Modus:** Reine CPU-/Read-only-Prüfung neben dem laufenden GPU-Job `e1_sens_s4` (`OPENBLAS_NUM_THREADS=1`, ohne `CUDA_VISIBLE_DEVICES=-1` gemäß Regel `#165`). Keine gesperrten oder fingerprinteten Module verändert (`e1_sens_chain.ps1`, `run_blind_missions.py`, `run_blind_sensitivities.py`, `as_reference.py`, `analyze_e1.py`, `analyze_e1_sensitivities.py` unverändert).

## Urteil

**`approve after minor fixes`** (Vorschlag, Startdatei und angepasste Auswertung nach Behebung zweier Kleinbefunde `m1`–`m2` in `analyze_e17_amended.py` freigegeben; E1.7-Missionen dürfen nach Ende von `ext_sequence.ps1` starten).

E1.7 start approved: yes

## 1. Unabhängige Prüfung des Referenzbefunds (vor jeder Mission)

Alle Angaben aus `decisions.md` (`31.12.2026 06:30`) und `99_abschlussbericht.md §9.2` wurden lesend direkt aus `runs/e1_0_href_stress/` und `runs/logs/e1_sens_e17.log` bestätigt:

- **Vor-Missions-Zeitpunkt gesichert:** `Kontext/2026-12-19_autonome_forschung/runs/e1_7_stress` existiert nicht (`exists = False`), `e1_sens_e17.log` endete am `31.12.2026 02:26:13` mit `exit=2`. Es liegt keine einzige der `2 016` Missionen vor. Die Änderung ist damit vollständig blind gegenüber allen Missionsergebnissen.
- **Vollständigkeit und Prüfsumme:** `status.json` meldet `total = 1512`, `complete_cells = 1512`, `complete = True`, `n_targets = 252`, `all_below_prior = True`, `n_spread_ok = 211`, `n_unsaturated = 248`. Die SHA-256-Prüfsumme von `e1_0_href_stress/h_ref.json` ist exakt `0C12C43D3374E27005BDB3075EF45AFDFB72DECF455F710A0383EF8C34A67FD1` (identisch mit `$hrefSha` in `e1_7_missions_chain.ps1`).
- **Exakte Ausnahmenzählung (`accept_spread == False`, `0` Abweichungen zur Regel `rel_spread < 0,10`):**
  - Gesamt: **`41 / 252`** (`16,3 %`, erlaubt waren `floor(0,05 · 252) = 12`) auf **`33` eindeutigen Formen** (`8` Formen verfehlen auf beiden Kerneln).
  - **AK:** **`32 / 126`** (`25,4 %`; `far` `12/18`, `rings` `9/18`, `islands` `3/18`, `strokes` `3/18`, `thin` `3/18`, `imbalance` `1/18`, `multiscale` `1/18`; `30` bei Bahnabstand `0,025`, `2` bei `0,05`). Mediane relative Spanne **`6,21 %`**, Maximum **`22,28 %`** (`stress_far_d0.3_s1`, `H0 = 0,899`, `H_ref = 0,481`, `H = [0,4805; 0,5167; 0,4234]`).
  - **RBF:** **`9 / 126`** (`7,1 %`; `far` `5/18`, `strokes` `3/18`, `islands` `1/18`, sonst `0`; alle `9` bei `0,025`). Mediane relative Spanne **`3,75 %`**, Maximum **`13,93 %`** (`stress_far_d0.15_s5`, `H0 = 0,889`, `H_ref = 0,553`, `H = [0,5239; 0,5530; 0,5706]`).
  - **Gegenprobe VAL / CONF25:** VAL `ak 3,16 %`, `rbf 2,26 %` (`0` Ausnahmen); CONF25 `ak 2,09 %`, `rbf 2,08 %` (`0` Ausnahmen).
- **Ausschluss eines technischen Fehlers (`surveys.csv`):** Alle `1 512` Zeilen haben gültige endliche `H`-Werte und reguläre Beobachtungszahlen (`0` Zeilen mit `n_obs < 400`; bei Abstand `0,025` durchgehend `n_obs ∈ [1 029; 1 052]`, Länge `40,2–41,1`). Die hohe relative Spanne auf `far`, `rings`, `thin` und `strokes` ist sachlich plausibel: Auf dünn besetzten, scharfkantigen OOD-Dichten ist `H0 − H_ref` bei festem RBF-Kernel kleiner (`≈ 0,34`) und die neuronale AK-Längenskala schwankt stärker über die drei Rausch-Seeds.

## 2. Methodische Bewertung der Abweichung (`decisions.md` 31.12. 06:30)

Der Vorschlag ist methodisch tragfähig und vor Beginn der Missionen sauber abgegrenzt:

1. **Kein Aufweichen des Tors:** Das registrierte 5-%-Streuungstor bleibt ausdrücklich **nicht bestanden** (`registered_gate_passed = false`) und wird im Bericht als gescheitert geführt.
2. **Strenge Unabhängigkeit von `H(60)`:** Durch Codeprüfung von `run_blind_missions.py` und `analyze_e1.py` (`horizon_rows`, `mission_summary`) ist gesichert, dass weder die blinden Missionen noch der Belief-Replay `H(60)` auf `h_ref.json` zugreifen.
3. **Unveränderte Holm-Familien:** Bereits in der Erstregistrierung (`24.12.2026 08:45`) und in `analyze_e1_sensitivities.py:377–419` werden `F1_ood` (`10`), `F1_raw_ood` (`4`) und `E1e_ood` (`12`) getrennt für `rmdt90` und `H_60` Holm-korrigiert. Der Wegfall der `RMDT90`-Inferenz verändert weder Familiengrößen noch Teststatistiken noch Holm-p-Werte für `H(60)`.
4. **Saubere Abstufung von `RMDT90`:** `RMDT90` bleibt rein beschreibend ohne p-Werte, getrennt je Kernel und sowohl über alle `126` Formen als auch ohne die jeweilige Ausnahmemenge (`94` bei AK, `117` bei RBF), bei unveränderter `h_ref.json`.
5. **Alternative „mehr Referenz-Seeds“ zu Recht verworfen:** Da das registrierte Kriterium die Spannweite `max − min` nutzt, kann es durch zusätzliche Seeds nicht kleiner werden.
6. **Nutzen-Kosten-Abwägung:** Die `2 016` Missionen (`~15 h` GPU, `~3,5 h` CPU) waren im Zeitplan bereits vorgesehen und schließen die einzige noch offene OOD-Zelle von RQ1 auf der §7a-Checkliste, ohne die laufende `ext_sequence.ps1` zu stören.

## 3. Code-Prüfung und Befunde

### `thesis_architecture/research_2026_12/analyze_e17_amended.py` und `tests/test_e17_amended.py`

- **Befund `m1` (Minor, direkt behoben): Spaltensemantik bei unvollständigen `H(60)`-Paaren (`n_nan > 0`).**
  - In `analyze_e1_sensitivities.py:404–419` speichert `wilcoxon_p` den unkorrigierten p-Wert auf den verbleibenden endlichen Paaren, während erst die Holm-Eingabe bei `n_dropped_nan > 0` konservativ auf `1,0` gesetzt wird (`wilcoxon_p_holm = 1,0`).
  - `analyze_e17_amended.py:75` setzte dagegen bereits `wilcoxon_p_round12` auf `1,0` und prüfte `n_nan == int(r['n_dropped_nan'])` nicht explizit. Da vorzeitige Missionsenden vor `D = 60` auf OOD-Stressformen realistisch sind (wie `3×` bei `ak old500@0` auf CONF25), wurde `h60_primary` exakt an `analyze_e1_sensitivities.py` angeglichen: `n_dropped_nan` wird mitgeprüft, `wilcoxon_p_round12` enthält den unkorrigierten gerundeten Wilcoxon-p-Wert und `wilcoxon_p_round12_holm` wendet `1,0 if n_nan else raw_p` vor `stats.holm` an.
  - Verifiziert durch den neuen Regressionstest `test_h60_primary_nan_and_round12_tie_semantics` (prüft sowohl `n_dropped_nan = 1` als auch künstliche `1e-15`-Rundungsdifferenzen bei Gleichständen).
- **Befund `m2` (Minor, direkt ergänzt):** `e17a_meta.json` enthält nun zusätzlich `n_unique_exception_shapes` (`33`), sodass die eindeutige Formzahl neben `n_exceptions` (`41`) und `exceptions_per_kernel` direkt maschinenlesbar protokolliert ist.
- **`sign_flip_p` geprüft:** Die exakten 7-Familien-Vorzeichenwechsel-p-Werte werden unverändert aus `e17_contrasts.csv` übernommen; `stats.sign_flip_test` enthält bereits eine Toleranz von `1e-12` (`stats >= obs - 1e-12`) und ist damit gegen Gleitkomma-Rauschen unempfindlich.
- **Testlauf (`pytest` auf CPU mit `OPENBLAS_NUM_THREADS=1`, ohne `CUDA_VISIBLE_DEVICES=-1`):** **`4/4` Tests in `tests/test_e17_amended.py` bestanden.**

### `Kontext/2026-12-19_autonome_forschung/runs/logs/e1_7_missions_chain.ps1` und `test_e1_7_missions_chain.ps1`

- **Keine blockierenden oder wesentlichen Befunde.**
  - PowerShell-AST fehlerfrei (`0` Parserfehler).
  - `test_e1_7_missions_chain.ps1`: **`14/14` Prüfungen bestanden (`0 failed`)**, einschließlich zeichengleicher Übereinstimmung der Missions-, Replay- und `e17`-Auswertungsbefehle mit dem registrierten `e1_sens_chain.ps1 -Stage e17`.
  - Freigabe- und Integritätstor (`Get-Problem`) prüft das exakte Einzelvorkommen der Freigabezeile, den SHA-256-Hash von `h_ref.json` sowie `complete`, `complete_cells == 1512`, `n_targets == 252` und `all_below_prior` sowohl beim Start als auch erneut nach dem Warten auf `ext_sequence.ps1`.
  - Kompatibilität mit `w8_full_chain.ps1` geprüft: Alle drei Nachverarbeitungsschritte in `$post` (`run_blind_sensitivities.py analyze`, `analyze_e1_sensitivities.py e17`, `analyze_e17_amended.py`) treffen das `$pattern` in `w8_full_chain.ps1` (`run_blind` bzw. `research_2026_12[\\/.]analy[sz]e_`), sodass `w8_full_chain.ps1` während der CPU-Auswertung nicht startet.
  - Kompatibilität mit `ext_sequence.ps1` geprüft: Das Live-Skript läuft als `-File Kontext/2026-12-19_autonome_forschung/runs/logs/ext_sequence.ps1` (trifft `'-File \S*ext_sequence\.ps1'`), `ext_sequence.log.exitcode` existiert noch nicht.
  - Live-`-DryRun` gegen diese Review-Datei bestanden (`Exit 0`, `prerequisites: met`).

## 4. Berichtsauflagen für die spätere E1.7-Auswertung (Minor)

1. **Verbindliche Abweichungskennzeichnung:** Der E1.7-Abschnitt in `08_rq1_e1_1.md` und `99_abschlussbericht.md` nennt das gescheiterte registrierte Streuungstor (`41/252`, AK `32`, RBF `9`, `33` Formen, erlaubt `12`) an erster Stelle und kennzeichnet die `H(60)`-Auswertung ausdrücklich als vor den Missionen beschlossene Protokollabweichung.
2. **Keine `RMDT90`-p-Werte zitieren:** Da `analyze_e1_sensitivities.py e17` unverändert bleibt, schreibt es weiterhin p-Werte für `rmdt90` in `e17_contrasts.csv`. Maßgeblich sind ausschließlich die Tabellen unter `e17_stress/amended/e17a_*`; `RMDT90` wird ohne p-Werte und mit beiden Teilmengen (`all` und `without_exceptions`, getrennt je Kernel) berichtet.
3. **Familien-Unwucht in `without_exceptions` ausweisen:** Bei AK fallen `12/18` Formen in `far` (`min_units_per_family = 6`) und `9/18` in `rings` weg. Im ungewichteten Formmedian (`median_diff`) sind diese beiden schwierigen Familien daher gegenüber `all` untergewichtet; `mean_fam_diff` (gleiches `1/7`-Familiengewicht) ist stets daneben anzugeben.
4. **Eigene `H(60)`-Abbildung ergänzen:** `fig_e17_stress_ood.png` aus `analyze_e1_sensitivities.py` stellt `RMDT90` dar. Für den Bericht ist eine reproduzierbare Familien-Abbildung für `H(60)` aus `e17_by_family.csv` zu ergänzen.
5. **Planungszeiten ausschließen:** Wie bei allen Läufen mit `OPENBLAS_NUM_THREADS=1` und `1,6 GiB`-Limit ab S1 (`decisions.md 29.12.`) werden E1.7-Planungszeiten nicht gegen E1.1 verglichen.
