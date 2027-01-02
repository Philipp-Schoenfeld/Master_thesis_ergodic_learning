# #179 · Nichtautor-Review des explorativen Nachtrags (Formebene, Dreierkriterien & Sensitivitäten)

- **Datum:** 02.01.2027 · **Prüfer:** Antigravity (Nichtautor von `phase2_joint.py` und dem Nachtrag in `codex_phase2/brief.md`)
- **Geprüfter Umfang:** `thesis_architecture/research_2026_12/phase2_joint.py`, `thesis_architecture/research_2026_12/tests/test_phase2_joint.py`, `Kontext/2026-12-19_autonome_forschung/codex_phase2/shape_intervals.csv`, `Kontext/2026-12-19_autonome_forschung/codex_phase2/brief.md` sowie `reviews/codex_phase2_review_r1.md`.
- **Urteil:** **freigegeben (`approve`) als explorativer Nachtrag zu CONF25 (`N = 1`, gleiche Adam-Schrittzahl) — keine blockierenden oder wesentlichen Befunde.**

## Unabhängige Nachrechnung & Tests (CPU, Read-only)

1. **Testsuite:** `pytest thesis_architecture/research_2026_12/tests/test_phase2_joint.py` — **7/7 bestanden** (`1,93 s`).
2. **Skript-Reproduktion:** `phase2_joint.py --out <temp>/shape_intervals_repro.csv` stimmte **zeilen- und byteidentisch** mit `codex_phase2/shape_intervals.csv` überein (`33/33` Zeilen inkl. Kopfzeile).
3. **Unabhängige Neuberechnung direkt aus `runs/e2_5_curves_conf/curves.csv` (ohne `phase2_joint.py`):**
   - Über alle `32` Zeilen (`2` Budgets × `2` Baselines × `4` Netze × `{2, 3}` Kriterien): **`0` Zählabweichungen** (`wins`, `losses`, `mixed`), **`max |Δ net_mean| = 0,00`**, **`max |Δ p| = 0,00`**, **`max |Δ p_holm_32| = 0,00`**.
   - Über alle `64` Sensitivitätszeilen (`param`: `E_param` + `jerk_constant`; `unit_speed`: `E_arclen` + `jerk_constant / length³`, je für 2 und 3 Kriterien): **`0` Zählabweichungen**.
   - Sämtliche `900` Zeilen haben identische Startkoordinaten (`atol = 0`), `feasible = True`, `layout = none`, `length > 0`, `ties_in_mixed = 0`.

## Methodische & textliche Prüfung (`codex_phase2/brief.md`)

- **Clusterung & Statistik:** Pro Form werden zuerst die drei gepaarten Wertungen `(+1, −1, 0)` gemittelt; Bootstrap (`n_boot = 10 000`, Seed `0`) zieht ganze Formen (keine Pseudoreplikation über Starts), Wilcoxon testet die von null verschiedenen Formmittel zweiseitig, und Holm korrigiert konservativ über die gesamte 32er-Familie (`4 Netze × 2 Gegner × 2 Budgets × 2 Kriterienlisten`).
- **Ehrliche Einordnung:** Alle 6 hervorgehobenen Tabellenzeilen, alle 16 `ray`-Kontraste (`p_holm ≤ 0,0093`), die drei signifikanten `tsp_fill`-Siege bei `1 000` Schritten mit Längenforderung (`unet630` `0,0205`, `old500` `0,0083`, `selfsup` `0,0083`), die `dit630`-Sensitivitäten (`36/9/30` bei Einheitstempo, `28/11/36` bei `E_param`) sowie die klare Abgrenzung (gleiche Schrittzahl, `N = 1`, kein Zeitvorteil, kein Active-Sensing-Schluss, punktweises KI vs. Holm-p) stimmen exakt mit `shape_intervals.csv` überein.
- **Keine Änderung an den gesperrten Originaldaten (`joint.csv`, `runs/e2_5_curves_conf/`).**
