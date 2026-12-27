# Unabhängiges Ergebnisreview E1.9 (`smc` und `tsp_ucb` auf VAL, `#143/#144`)

- **Prüfer:** Antigravity (Nichtautor). Autor der Auswertung (`e19_supplement.py`, Erweiterung `analyze_rq1_combined.py`, `08_rq1_e1_1.md §19–20`, `99_abschlussbericht.md`) ist Claude Code (Commit `e52b6c8a6`).
- **Datum:** 27.12.2026 (CPU-only, ein Thread, lesend auf allen Laufdaten).
- **Urteil:** nach drei kleinen Textpräzisierungen **freigegeben (`approve`)** für VAL (`smc` registriert, `tsp_ucb` und Nachvergleiche mit `gpmi1`/Sun explorativ).

## Unabhängige Nachrechnung aus Rohdaten

Ohne Aufruf der Auswertungsmodule von Claude Code wurden alle Kennzahlen direkt aus `runs/{e1_1_main_val,e1_4_factorial_val,e1_8_gpmi_val,e1_9_smc_tsp_val}/analysis/{missions,horizons,rounds_info}.csv`, `runs/e1_0_href_val/h_ref.json` sowie allen 300 rohen `.npz`-Pfaden von `e1_9_smc_tsp_val` neu berechnet ([verify_e19_and_conf_nonauthor.py](verify_e19_and_conf_nonauthor.py)):

| Prüfung | Umfang | Ergebnis |
|---|---|---|
| Protokoll, Checkpoints, Code-Hashes, `H_ref` | `e1_9_smc_tsp_val` vs. `e1_1_main_val` | `0` Abweichungen, `extension = smc_tsp_v1` exakt, `300/300` Missionen, `0` vorzeitig beendet, `0` konkurrierend |
| GPU-Überlappung | `ext_e28.log`, `ext_e19.log`, `w8_full_chain.log` | **`0 s` Überlappung**: `ext_e28` endete `16:04:23`, `ext_e19`-GPU lief `16:05:46–17:54:07` (`+83 s` Abstand), `w8_full_chain` (`BB0-s42-full`) startete `17:59:19` (`+312 s` Abstand) |
| Registrierte `smc`-Tests (`F-E19-RMDT90`, `F-E19-H_mean`) | 12 Tests (24 Dichten, `A`/`greek_upper_0` gemittelt, Holm-6) | `max |Δ| = 3,66e-13` gegen `e19_primary.csv` und `recheck.csv`; `11/12` nach Holm signifikant |
| Ergänzung `vs_best.csv` | 120 Kontraste (`RMDT90`, `H_10`–`H_60`) | `max |Δ| = 0,000e+00` (Mediane, `n_pairs`, `n_negative`, `p_uncorrected`) |
| Formfamilien `families.csv` | 48 Zeilen (4 Familien × 2 Kernel × 2 × 3) | `max |Δ| = 0,000e+00`; AK `tsp_ucb` `6` nicht erholte Läufe (`4` GMM, `2` Glyph `cjk_0`) bestätigt |
| Zeiten & Info-Raten `rates.csv` | 14 Zeilen | `max |Δ| = 0,000e+00` |
| `E_truth(60)` direkt aus rohen `.npz` | 300 Rohpfade + 28 Kontraste | `max |Δ| = 0,000e+00` gegen `e_truth.csv` und `e_truth_contrasts.csv` |
| Kombinierte Rangliste `rq1_combined_e19/` | 28 Verfahren (`recovery_distance`, `best_per_horizon` `D ∈ {5,10,15,20,30,45,60}`, `recovery_rounds` `K = 12`) | `max |Δ| = 0,000e+00` |
| Abbildung `rq1_combined_e19/fig_rq1_combined.png` | Visuelle Prüfung | Sauberer `CLAUDE.md`-Stil, alle 9 Kurven und KI-Bänder klar lesbar, konsistent mit den Tabellen |
| Unit-Tests & Link-/Datei-Audit | `test_e19_supplement`, `test_rq1_combined`, `test_smc_tsp`, `check_144_report.py` | Alle Tests bestanden; `0` kaputte Links (`82`), `0` fehlende Skripte (`50`), `0` fehlende Ausgaben (`39`) |

## Befunde (alle direkt behoben)

- **m1 (RBF `D = 45` und `60`, marginaler vs. gepaarter Median in `08 §19` und `99 §3.2`):** In `rq1_combined_e19/best_per_horizon.csv` hat `tsp_ucb` bei RBF `D = 45` (`0,1957` vs. `0,1996`) und `D = 60` (`0,1833` vs. `0,1856`) zwar den minimal kleineren **marginalen** Median, die **gepaarte** Dichtedifferenz `tsp_ucb − gpmi1` ist dort aber positiv (`+0,0083 [−0,0003; +0,0136]` bzw. `+0,0051 [−0,0024; +0,0173]`, `gpmi1` auf `16/24` Dichten besser). Ohne diesen Hinweis wirkte „ab 45 gleichauf mit `tsp_ucb`“ (`99 §3.2`) widersprüchlich zu `08 §20.2`. In `08 §19` und `99 §3.2` präzisiert.
- **m2 (`n = 74` Paare bei `AK H(60)` gegen `dit630+S60` in `08 §20.2` und `99 §3.2`):** Da eine `ak dit630+S60`-Mission bei `D = 59,54` endete, beruht der `AK H(60)`-Kontrast `tsp_ucb − dit630+S60` (`−0,010 [−0,018; −0,002]`) auf `74` von `75` Paaren (weiterhin `24/24` Dichten). Als Fußnote in `08 §20.2` und Klammerzusatz in `99 §3.2` ergänzt.
- **m3 (Nicht-Unterlegenheits-Formulierung in `99 §1`):** „und mindestens so früh wie `dit630` mit Sun“ schloss bei AK (`−1,0 [−3,7; +0,7]`, `p = 0,39`) eine Gleichwertigkeit/Nicht-Unterlegenheit zu stark ein. Auf „und bei RBF auch früher als `dit630` mit Sun (−2,8 Einheiten; bei AK −1,0 [−3,7; +0,7], kein Unterschied nachweisbar)“ präzisiert, im Einklang mit `08 §20.2`.

## Bewertung der Hauptaussage

Die Änderung der Hauptaussage für RQ1 ist durch die VAL-Daten gedeckt: Im hindernisfreien 2D-Active-Sensing liegt die einfache, nicht-ergodische Belief-Tour `tsp_ucb` (0,29 s/Runde) auf beiden Kerneln klar vor `dit630@0` (`23/24` RBF, `21/24` AK), während der klassische ergodische Regler `smc` hinter `dit630@0` und `igreedy` zurückbleibt (`11/12` registrierte Tests nach Holm signifikant). Die Einordnung bleibt korrekt als **VAL-only / explorativ für `tsp_ucb`** markiert; die unabhängige Bestätigung auf CONF25 (`E1.9-CONF`) ist parallel freigegeben ([e1_9_conf_implementation_r1.md](e1_9_conf_implementation_r1.md)).

## Reproduktion

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'; $env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_e19_and_conf_nonauthor.py
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_144_report.py
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_e19_supplement.py thesis_architecture/research_2026_12/tests/test_rq1_combined.py thesis_architecture/research_2026_12/tests/test_smc_tsp.py
```
