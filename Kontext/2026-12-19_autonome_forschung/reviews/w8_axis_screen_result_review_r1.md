# Unabhängiges Nichtautor-Ergebnisreview: W8 Achsen-Screening, Volltrainings-Auswahl und Checkpoint-Bereinigung `#145` (Commit `4eeaa64cb`)

- **Datum:** 27.12.2026, 16:15 MEZ
- **Prüfer:** Antigravity (Nichtautor von Commit `4eeaa64cb`, `w8_axis.py`, `w8_screen_summary.py`, `07_architecture_study.md` §„Achsen-Screening auf BB2“ sowie der Ausführung von `#142` und `#145`; Autor: Claude Code)
- **Geprüfter Umfang:**
  - `Kontext/2026-12-19_autonome_forschung/07_architecture_study.md` (Abschnitt „Achsen-Screening auf BB2“ samt Hypothesentabelle, GF2-Few-Step, Auswahl für die Volltrainings, Cluster-Befehl und Reproduktion)
  - `Kontext/2026-12-19_autonome_forschung/w8/{axis_vs_R.csv,axis_summary.json,axis_status.jsonl,full_budget_selection.json,w8_full_table.tsv}`
  - `Kontext/2026-12-19_autonome_forschung/w8/screen_all/{screen_table.csv,learning_curves.csv,selection.json}`
  - `Kontext/2026-12-19_autonome_forschung/w8/axis_report/{axis_full_table.csv,axis_family_breakdown.csv,gf2_few_step_comparison.csv,axis_diagnostics.json,tr1_late_tries.json,fig_w8_axis_overview.png,fig_w8_gf2_fewstep.png}`
  - `Kontext/2026-12-19_autonome_forschung/decisions.md` (27.12. 12:05 und 15:38 MEZ), `speicher_kandidaten.md` (`#145`) und `runs/logs/prune_145_report.csv`
- **Urteil:** **approve (nach Textkorrekturen für Befund M1 und m2)** für das Achsen-Screening auf `BB2` (explorativ, 1 Seed, VAL), das Einfrieren der Volltrainings-Auswahl (`BB0`, `CE1`, `CE4`, `BB2`, `GF2`) und die `#145`-Speicherbereinigung (`26,07 GiB`). *Hinweis:* Dies prüft das Screening und die Auswahl; das abschließende Ergebnisreview der Architekturentscheidung (`reviews/w8_result_review_r1.md`) folgt erst nach Volltrainings (`#34`) und CONF25-Bestätigung (`#35`).

## 1. Unabhängige Nachrechnung direkt aus den Rohläufen

Das eigenständige Prüfskript [verify_w8_axis_nonauthor.py](verify_w8_axis_nonauthor.py) liest ausschließlich die rohen Evaluierungsdateien (`runs/w8/*/eval/VAL_{full,reduced}_raw/rows.csv`, `VAL_full_raw_steps{1,2,4}/rows.csv`, `runs/w8_rescue/*`, `manifest.json`, `summaries.jsonl`) sowie `runs/logs/prune_145_report.csv` auf einem CPU-Thread, ohne `w8_axis.py`, `w8_screen_summary.py` oder `analyze_w8_axis_report.py` zu importieren:

| Prüfpunkt | Ergebnis |
|---|---|
| Manifeste & Vollständigkeit (`23` Hauptläufe + `3` Rettungsläufe `BB7/CE4/GF5`) | **bestanden:** alle `75` Voll- und `150` Kurzzeilen vorhanden; alle 14 Achsenläufe auf `reference = BB2`, `lr = 1e-4` (Rettungen `3e-5`), `seed = 42` (`TR3a`: `43`) |
| Rettungsauslösung bei Update `3 996` (`q_e_arc_it25 / BB2 > 1,5`) | **exakt bestätigt:** ausschließlich `CE4` (`1,594594`) und `GF5` (`5,979194`) überschreiten `1,5` (`CE2` `1,496920`, `GF3` `1,469755` knapp darunter). Rettung ersetzt `GF5` (`0,191929 < 0,304919`), nicht `CE4` (`0,144553 > 0,101233`) |
| `axis_vs_R.csv` & `axis_full_table.csv` (`Q`, `Q_param`, Verhältnisse, Wilcoxon-p, Siege, Bootstrap-KIs) | **byte-/maschinengenau bestätigt:** `max |ΔQ, ΔQ_param| = 0,0`, `max |Δratio| = 0,0`, `max |Δp| = 0,0`, `max |ΔKI| = 0,0000`, `0/28` Siegdifferenzen |
| `SYS1`-Auslöser (`q_hi < 1,0`) | **bestätigt:** leer (`[]`) → `SYS1` entfällt planmäßig |
| `gf2_few_step_comparison.csv` (`24/24` Zeilen, `steps ∈ {1, 2, 4, 16}`) | **maschinengenau bestätigt:** `max |ΔMed| = 0,0`, `max |Δratio| = 0,0`, `max |Δp| = 0,0` |
| `axis_family_breakdown.csv` (Glyphen-Hypothesen `CE1/CE2/CE5`, `n = 7`) | **maschinengenau bestätigt:** `max |Δ| = 0,0` (`0,9944`, `1,0183`, `1,0839`) |
| Auswahlregel `06_w8_plan.md §4.4` nach `Q` und `Q_param` | **bestätigt:** nach `Q` exakt `BB0, CE1, CE4, BB2, GF2` (identisch mit/ohne `GF5`-Rettung); nach `Q_param` exakt `BB0, BB6, CE3, BB4, TR3b` (`TR3b/BB4 = 1,0450 [0,9299; 1,1039]`, enthält `1`) |
| `#145`-Bereinigung (`prune_145_report.csv`) & Seed-42-Integrität | **bestanden:** `233` Dateien (`26,07 GiB`: `163` `pytest_tmp` `3,51 GiB`, `46` `w8_gpusmoke` `12,18 GiB`, `24` `w8_smoke` `10,38 GiB`), `0` fremde Pfade, `0` Fehler; alle fünf eingefrorenen Seed-42-Läufe behalten `checkpoint_last.pt` und `snapshots/u013320.pt` |
| GPU-Überlappungsfreiheit (`w8_axis_chain`, `w8_rescue_{ce4,gf5}`, `ext_e26t`, `ext_e28`) | **bestanden:** `0 s` Überlappung (`GF5 → rescue CE4` `+108 s`, `TR2 → rescue GF5` `+82 s`, `axis → ext_e26t` `+95 s`, `ext_e26t → prune → ext_e28` sauber getrennt) |

## 2. Befunde

### M1 (Major — sachlich falsche Sensitivitätsbehauptung zur `BB2`/`GF2`-Reihenfolge in `decisions.md`; ändert die eingefrorene Auswahl nicht)

- **Stelle:** `decisions.md` (27.12.2026 12:05 und 15:38 MEZ): *„Die knappe Reihenfolge `BB2`/`GF2` ist ohne Folge. Beide sind in der Auswahl.“*
- **Befund:** Die Behauptung ist bei der implementierten Regel (`w8_screen_summary.select`) **nicht richtig**. `BB2` (`141,87 ms`) schlägt `GF2` (`142,21 ms`) im 5-%-Gleichstand um Platz 3 nur um **`0,34 ms`** — deutlich unter der im Bericht selbst dokumentierten Lauf-zu-Lauf-Streuung (`15–30 ms`). Tauscht man die Reihenfolge (`GF2` um `0,4 ms` schneller als `BB2`), belegen die ersten drei Plätze `{CE1, CE4, GF2}` die Familien `{CE, GF}` (es fehlen `BB` und `TR`). Für Platz 4 prüft `select()` die restliche nach `Q` sortierte Liste **ohne** Inferenzzeit-Tie-Break — dort steht **`BB1` (`Q = 0,1017`, `771 ms`, Familie `BB`) vor `BB2` (`Q = 0,1046`)**. Das gepaarte Verhältnis **`BB1 / GF2`** beträgt **`0,9223 [0,7932; 1,0107]`** (`p = 0,074`, `16/24` Siege; das KI enthält `1`), sodass Platz 4 an **`BB1`** fiele (`['BB0', 'CE1', 'CE4', 'GF2', 'BB1']`) und **`BB2` aus der Auswahl herausfiele**.
- **Folge & Korrektur:** Unter den deterministisch gemessenen, im Protokoll gespeicherten Inferenzzeiten (`141,87 < 142,21 ms`) erfüllt die eingefrorene Auswahl `BB0, CE1, CE4, BB2, GF2` die vorab registrierte Regel exakt und bleibt unverändert (kein Neustart von `w8_full_chain.ps1`; `BB1` ist ohnehin als Cluster-Option in `06_w8_plan.md §7` dokumentiert). Die falsche Aussage „ohne Folge“ wird jedoch in `decisions.md` per Nachtrag korrigiert und die `0,34 ms`-Tie-Sensitivität (`BB2` vs. `BB1`) offen in `07_architecture_study.md` benannt.

### m1 (Minor — Etikettenüberlappung in `fig_w8_axis_overview.png` Panel C)

- **Stelle:** `w8/axis_report/fig_w8_axis_overview.png`, Panel C (`Warm Inference Latency vs Q`).
- **Befund:** Durch die linksbündige Spaltenanordnung in `_label_points` liegt die Beschriftung `CE2` direkt über dem Datenpunkt von `CE5` (`139 ms, 0,112`). Panel A, B, D und `fig_w8_gf2_fewstep.png` sind sauber lesbar. Kein numerischer Einfluss; als kosmetischer Hinweis dokumentiert.

### m2 (Minor — kleine Konsistenz- und Statuslücken)

1. `w8/screen_all/selection.json` trägt weiterhin `"full_budget_status": "provisional"`, weil `w8_screen_summary.select()` diesen String hart kodiert; verbindlich eingefroren ist `w8/full_budget_selection.json` (`"frozen": true`). In `07_architecture_study.md` klargestellt.
2. In `07_architecture_study.md` §„Achsen-Screening auf BB2“ steht für `TR3a` bei Inferenz „wie BB2“; der eigene Messwert liegt bei `143 ms` (`142,68 ms` vs. `141,87 ms`) — präzisiert auf `143 (wie BB2)`.
3. `99_abschlussbericht.md` §6 (W8) und §11.3 (Speicherplatz `48 GiB` / `#145` noch im Futur) wurden im Commit `4eeaa64cb` nicht mitgezogen — im Zuge dieses Reviews aktualisiert.

## 3. Reproduktion der unabhängigen Prüfung

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK='1'; $env:OMP_NUM_THREADS='1'
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_w8_axis_nonauthor.py
```
