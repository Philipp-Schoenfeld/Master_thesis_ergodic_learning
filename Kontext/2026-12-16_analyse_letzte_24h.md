# Kontext: Was in den letzten 24 h passiert ist (2026-12-15 ~11:00 bis 2026-12-16 ~11:00)

Geschrieben von Claude Code am 2026-12-16 auf Philipps Auftrag: "pushe alle ergebnisse inklusive einer analyse".

Gearbeitet haben zwei Agenten:
- **Antigravity** war 2026-12-15 Hauptautor: Analysen, Pläne und die Schritte A0–A3.
- **Claude Code** hat gegen-reviewt, Abstürze behoben, nach der Stop-Hook-Review (2026-12-16) die Referenz von Phase 1 korrigiert und Phase 0/1 neu gerechnet.

Gerechnet wurde nur **lokal auf der RTX 2070 SUPER**, es gab keine Cluster-Jobs.

Die Arbeitsdokumente beider Agenten liegen sonst im git-ignorierten `.collab/`. Sie sind deshalb nach
`Kontext/2026-12-15_collab_docs/` kopiert (Englisch, unverändert).

---

## 1. Ablauf

| Zeit | Wer | Was |
|---|---|---|
| 12-15 vormittags | Antigravity | Projektstatus-Analyse (`analysis_..._project_status_and_levers.md`). Was funktioniert, was nicht, fünf Ursachen. Wichtigste: Planung in Parameterzeit, Ausführung in Bogenlänge. |
| 12-15 nachmittags | Antigravity | Auswertung des Cluster-Archivs `transfer/15_12_26` (401 DBs, >18 000 Läufe; `analysis_..._transfer_15_12_26.md`). Pläne: Gesamtplan, Multi-Solver-Roadmap, Thesis-Completion-Roadmap mit Modell- und Solver-Freeze. |
| 12-15 abends | Antigravity | Technischer Deep-Dive in die gelernten Modelle (`analysis_..._learning_models_deep_dive.md`). Befunde: E_param/E_arclen-Diskrepanz in Loss und Metrik, U-Net-Zeit-Embedding ohne ×1000-Skalierung, aufgeblähter Bottleneck. |
| 12-15 ~23:00 | Antigravity (+ Claude-Review) | **A0** Code-Fixes, siehe Abschnitt 2. Plan und Diff von Claude freigegeben. |
| 12-15 23:00–00:30 | Antigravity | **A1** Phase 0 (Few-Step-Sweep), **A2a/A2b** Phase 1 (statische Init-Sensitivität, Hindernisse, OOD) lokal auf der GPU. |
| 12-16 09:19–10:29 | Antigravity | **A3** Phase 2: Active Sensing, 25 Formen, 3 Solver, 2 Kernel, gleiche Fahrstrecke. |
| 12-16 ~09:30 | Claude | Doppelstart von A3 entdeckt: zwei Antigravity-Chats schrieben in denselben Ordner. Der spätere Lauf wurde gestoppt (mit Philipps OK). |
| 12-16 10:17 | Antigravity (Stop-Hook-Review) → Claude | Review der gesamten uncommitteten Arbeit, 3 major, 4 minor. Fixes siehe Abschnitt 2. Die Phase-1-Referenz war falsch, deshalb wird Phase 1 neu gerechnet. |
| 12-16 10:29–11:00 | Claude (Hintergrundjob) | Phase 0 neu gerechnet (gepaarte Seeds). Phase 1 läuft gerade neu, siehe Abschnitt 4. |

Parallel dazu hat Claude im separaten Repo `AI_coding_setup` die Relay-Komponente gehärtet. Relay ist die
Multi-Session-Übergabe zwischen den Agenten mit Dashboard. Das gehört nicht zur Thesis; dokumentiert ist es dort in
`docs/reviews/2026-12-15_claude-review-of-relay.md`.

## 2. Code-Änderungen (alle im Commit)

**Fehler, die frühere Ergebnisse betreffen konnten:**
- `flow_matching_cond_particles_start.py`: Bei direkten `generate_particle_trajectories`-Aufrufen ohne
  `inpaint_start=True` wurde das Start-Inpainting der Modelle ignoriert. Betroffen waren direkte
  `model_zoo.generate`/`visualise_set`-Aufrufer wie `evaluate_models.py` und `visualize_checkpoint.py`.
  **Nicht** betroffen sind die `CfmPlanner`-Benchmarks (Explorationsvergleich, Stress-Tests, phase01). Jetzt wird das
  Inpainting automatisch über `model.start_inpaint` erkannt; ein Test ist dabei.
- `run_phase1_init_sensitivity.py`: Die „unabhängige Referenz“ (Spalten `>2xRef` in 1.2, alle OOD-Abstände in 1.4)
  lief mit TSVEC bei beta=1. Dort diffundiert TSVEC nach ~50 Iterationen wieder nach oben (siehe Docstring
  `tsvec_svgd.py`). Ein Check auf 4 Holdout-Formen mit den Strahl- und Random-Walk-Starts ergab für das beste E_arclen:

  | Referenz-Löser | E_arclen |
  |---|---|
  | TSVEC b1@250 | 0,65–1,82 |
  | TSVEC b100@250 | 0,53–1,09 |
  | TSVEC b100@600 | 0,48–0,80, nicht monoton |
  | Adam b100@300 | 0,13–0,28 |
  | Adam b100@1000 | 0,03–0,11 |

  Die Referenz ist jetzt **Adam, beta=100, 1000 Iterationen**. Damit liegt sie auf dem Niveau „Adam von gelernten
  Starts“ (0,02–0,10), und der Fehlschlag-Test „> 2× Referenz“ sagt wieder etwas aus.

**Neue Optionen (Standard = altes Verhalten):**
- `tsvec_svgd.py`, `adam_svgd.py`, `svgd_batched.py`: `arclen_weights` als Opt-in. Fourier-Koeffizienten nach
  Bogenlänge gewichtet (Mittelpunktquadratur), damit Planung und Ausführung dasselbe Maß nutzen.
- `sample_annealed_mission.py`: `seg_budget` (feste Fahrstrecke pro Runde), `select_arclen` und `select_prefix`.
  Mit `select_prefix` wird bei gesetztem Budget nach dem gekürzten, tatsächlich gefahrenen Stück bewertet. Phase 2
  nutzt das; die alten budget5-DBs bleiben über den Standard reproduzierbar.
- `run_exploration_comparison.py`: `--seg_budget` und `--select_prefix`, jeweils mit eigenem DB- und Ordner-Suffix.

**Neues Paket `evaluation_full_matrix/phase01_multisolver/`:**
- `model_registry.py`: einheitliches Laden von `dit630`, `old500`, `unet630` und `selfsup`.
- `solver_adapters.py`: TSVEC, Adam und Sun hinter einer Schnittstelle, mit synchronisierter Zeitmessung.
- `run_phase0_fewstep.py`, `run_phase1_init_sensitivity.py`, `run_phase2_pilot.py` (mit `--resume`).
- `build_phase01_report.py` (Standard jetzt `--mode local_gpu`) und `build_wp1_thesis_stats.py` (Wilcoxon + Holm
  über die Transfer-DBs, Thesis-Figuren 2/3/4/7).
- 16 Unit-Tests in `test_phase01_multisolver.py`, alle grün.

**Kleinere Korrekturen aus den Reviews:**
- Lawnmower-Absturz in Phase 2 ohne Hindernisse.
- CUDA-Generator-Fehler beim Partikel-Sampling.
- Phase 0 nutzt jetzt gepaarte Seeds pro Form und eine CUDA-Synchronisation vor der Zeitmessung.
- In WP1 ist ein Verbindungs-Leck behoben, und `lintsvec_b10` ist in Fig. 2 aufgenommen.
- Der Report-Builder bricht bei leeren Gruppen nicht mehr ab.

## 3. Ergebnisse

### 3.1 Phase 0: Wie viele ODE-Schritte braucht ein Netz? (neu gerechnet 2026-12-16)

`results/phase0_fewstep_local_gpu/`: 25 Holdout-Formen × 16 Kandidaten, RTX 2070 SUPER, dieselbe Anfangsstreuung für
alle Schrittzahlen einer Form.

| Modell | Schritte | Zeit (16 Kand.) | Hellinger | E_arclen (Mittel / bester) |
|---|---:|---:|---:|---:|
| `dit630` | 16 | 338 ms | 0,303 | 1,56 / 0,83 |
| `dit630` | 100 | 2094 ms | 0,294 | 1,43 / 0,74 |
| `unet630` | 16 | 814 ms | 0,323 | 1,91 / 0,94 |
| `unet630` | 100 | 5062 ms | 0,317 | 1,76 / 0,80 |
| `old500` | 16 | 806 ms | 0,353 | 2,75 / 1,40 |
| `old500` | 100 | 5066 ms | 0,331 | 2,51 / 1,27 |
| `selfsup` | 1 | 56 ms | 0,346 | 1,19 / 0,82 (Startfehler 0,41) |

Was daraus folgt:
- **16 Schritte reichen.** Bei `dit630` kosten sie gegenüber 100 Schritten +9 % E_arclen und sparen 6,2× Zeit.
  Ab 25 Schritten ändert sich bei `dit630` (−1,4 %) und `unet630` (+0,7 %) nichts mehr. `old500` wird von 25 auf
  100 Schritte noch um 5 % (Mittel) bzw. 10 % (bester) besser.
- `dit630` ist bei gleicher Schrittzahl gut 2× schneller als die U-Netze und besser. `old500` ist in dieser Messung
  das schwächste Flow-Modell.
- `selfsup` ist in einem Schritt am schnellsten und hat den besten mittleren E_arclen. Es **ignoriert aber den Start**
  (Startfehler 0,41). Im Pareto-Plot `fewstep_pareto.png` ist das nicht markiert; der Stern wirkt dort
  dominierend.

### 3.2 Phase 2: Active Sensing bei gleicher Fahrstrecke (A3, fertig 2026-12-16 10:29)

`results/phase2_pilot_local_gpu/`:
- 25 Formen × 1 Variante, 5 Runden, Budget 4,0 pro Runde, also 20 insgesamt.
- 10 Kandidaten, 16 CFM-Schritte. Solver-Iterationen: TSVEC 40, Adam 100, Sun 60.
- Auswahl nach Bogenlänge auf dem gefahrenen Präfix.

Die Strecken sind im Zellmittel gleich (98,2–99,8 % des Budgets; 98 % aller Läufe ≥ 19,0). Einzelne kompakte Formen
liegen tiefer: `organic_30` mit AK/Sun 17,0 (85 %) bei `old500` und `selfsup`, gegenüber 19,4 bei `linear`.

Kennzahlen am Missionsende:
- **E_truth** (Ergodik gegen die wahre Dichte, kleiner ist besser);
- **belief_rmse** (Fehler der geschätzten Dichte, kleiner ist besser);
- **swept06** (überstrichener Flächenanteil, größer ist besser).

Alle drei sind laut WP1-Konvention gleichrangig. Verglichen wird gepaart pro Form gegen die lineare Init (`linear`)
desselben Solvers: Wilcoxon, Holm-korrigiert pro Kennzahl über 18 Vergleiche (2 Kernel × 3 Solver × 3 Modelle).
Nachgerechnet aus `phase2_pilot.csv`. Antigravitys `phase01_local_gpu_final_report.md` rechnet dieselben Tests,
korrigiert aber pro Modell über 18 Zelle×Kennzahl-Tests, kommt also zu leicht anderen p-Werten.

**E_truth.** Δ = Median der Differenz zum linearen Start, dazu Bootstrap-95-%-KI und die Zahl der Formen, auf denen
das Netz besser ist:

| Kernel | Solver | `dit630` Δ [KI], Siege | `selfsup` Δ [KI], Siege | `old500` Δ [KI], Siege |
|---|---|---|---|---|
| AK | TSVEC | −0,12 [−0,41; +0,61], 13/25 | −0,32 [−1,00; +0,56], 16/25 | **+0,81** [+0,25; +2,04], 4/25 (schlechter, Holm sig.) |
| AK | Adam | −0,50 [−0,70; −0,07], 18/25 | −0,82 [−1,33; −0,17], 19/25 | +0,31 [+0,05; +0,91], 8/25 |
| AK | Sun | **−2,31** [−3,48; −1,05], 22/25 (Holm sig.) | −0,52 [−3,09; +0,91], 15/25 | **−1,06** [−2,73; −0,51], 20/25 (Holm sig.) |
| RBF | TSVEC | −0,63 [−1,49; +0,76], 16/25 | −0,91 [−2,97; +0,45], 14/25 | **+1,81** [+0,66; +2,36], 4/25 (schlechter, Holm sig.) |
| RBF | Adam | −0,70 [−1,37; −0,24], 18/25 | −1,49 [−2,66; −0,32], 19/25 (Holm p=0,097) | **+1,73** [+0,92; +2,49], 5/25 (schlechter, Holm sig.) |
| RBF | Sun | **−1,47** [−2,23; −0,66], 20/25 (Holm sig.) | −0,58 [−2,66; +2,50], 14/25 | −1,05 [−1,66; +1,28], 15/25 |

**swept06 und belief_rmse.** Mittel des Netzes gegenüber `linear`, dazu Formen, auf denen das Netz besser ist:

| Kernel | Solver | `dit630` swept06 | `dit630` belief_rmse | `selfsup` belief_rmse |
|---|---|---|---|---|
| AK | TSVEC | **0,988 vs 0,976**, 19/25 (Holm sig.) | **0,079 vs 0,090**, 22/25 (Holm sig.) | 0,102 vs 0,090, 10/25 |
| AK | Adam | **0,989 vs 0,974**, 18/25 (Holm sig.) | 0,081 vs 0,086, 15/25 | 0,093 vs 0,086, 13/25 |
| AK | Sun | **0,992 vs 0,983**, 21/25 (Holm sig.) | 0,076 vs 0,084, 18/25 | 0,104 vs 0,084, 10/25 |
| RBF | TSVEC | **0,984 vs 0,970**, 20/25 (Holm sig.) | 0,135 vs 0,150, 15/25 | 0,159 vs 0,150, 7/25 |
| RBF | Adam | **0,988 vs 0,974**, 19/25 (Holm sig.) | 0,131 vs 0,148, 17/25 | 0,161 vs 0,148, 8/25 |
| RBF | Sun | **0,992 vs 0,982**, 20/25 (Holm sig.) | 0,133 vs 0,137, 13/25 | 0,164 vs 0,137, 7/25 (Holm p=0,053) |

Zum Vergleich: Rasenmäher (`lawn`) erreicht E_truth 18,9 im Mittel.

Was daraus folgt:
1. **`dit630` ist der einzige durchgehend bessere Start.**
   - swept06: in allen 6 Zellen signifikant mehr Abdeckung. Der Effekt ist absolut klein (+1,0 bis +1,4
     Prozentpunkte), weil alle Methoden schon bei 97–99 % liegen.
   - belief_rmse: im Mittel in 6/6 Zellen besser, signifikant aber nur bei AK/TSVEC.
   - E_truth: bei Sun deutlich und signifikant besser, bei TSVEC und Adam in der Tendenz (Adam-KI unter null),
     nach Holm aber nicht signifikant.
2. **`selfsup` hat das beste E_truth-Mittel** (AK 3,95, RBF 6,22, jeweils mit TSVEC). Dafür **verschlechtert es
   belief_rmse** im Mittel in allen 6 Zellen gegenüber `linear`, nach Holm nirgends signifikant (knapp bei RBF/Sun).
   Es senkt die Ergodik-Fehler, schätzt die Dichte aber schlechter; außerdem ignoriert es den Startpunkt. Als
   „bestes Modell“ taugt es deshalb nicht ohne Vorbehalt.
3. **`old500` ist bei E_truth signifikant schlechter als `linear`** (TSVEC in beiden Kerneln, Adam RBF), bei
   swept06 und belief_rmse nicht signifikant verschieden. Es ist auch das langsamste Modell (t_init 2,7 s pro Mission gegenüber 1,2 s
   bei `dit630` und 0,17 s bei `selfsup`).
   - Das widerspricht der aktuellen Festlegung „`old500` = primäres U-Net“ (Memory, `plan_..._local_gpu_eval.md`).
   - Es passt zur Roadmap vom 2026-12-15, die `old500` zugunsten von `unet630` aussortiert.
   - Phase 2 lief nur mit `old500` als U-Net; `unet630` ist hier nicht gemessen.
   - **Diese Modellwahl sollte Philipp noch einmal ansehen.** Das ist eine Beobachtung, keine Entscheidung.
4. Auch der Sun-Solver profitiert am stärksten von gelernten Starts. Das passt zu „Sun ist stark init-abhängig“.

Vorbehalte:
- Nur 1 Variante und 1 Seed pro Form. Die KI sind breit, und mehrere Vergleiche liegen knapp an der Schwelle.
- Die Iterationszahlen sind kurz gewählt (40/100/60).
- **Die Zeitmessungen sind teilweise verfälscht.** Zwei Blöcke liefen gleichzeitig mit anderer GPU-Last: RBF-Formen
  `A`…`a_lc` mit dem doppelt gestarteten A3-Lauf um 09:30, und AK-Formen `organic_20`…`cjk_0`. Zum Beispiel braucht
  RBF/`korean_5`/Sun/`linear` 15,1 s Refine statt ~6,6 s. Zeitvergleiche aus dieser CSV also nur über Mediane oder
  nach einem Neulauf auf freier GPU.
- Die CSV stammt aus dem Code vor der `select_prefix`-Umbenennung. Das Verhalten ist gleich (Präfix-Auswahl war
  über `select_arclen=True` aktiv), es fehlt nur die Spalte `select_prefix`. Der Resume-Fingerabdruck hat jetzt eine
  Schema-Version, alte Checkpoints werden also nicht mehr mit neuen Zeilen gemischt.
- `phase2_holdout_panels_*.png` legen alle 4 Methoden übereinander und sind dadurch kaum lesbar. Es fehlen
  Startmarker und Kennzahlen, und die Colormap ist gegenüber Phase 1 invertiert. Für die Thesis neu gestalten
  (siehe Offen).

### 3.3 Phase 1: statische Init-Sensitivität, Hindernisse, OOD (neu gerechnet, Auswertung offen)

Der Neulauf mit der korrigierten Referenz (Adam, beta=100, 1000 Iterationen) lief von 10:43 bis 11:47 fehlerfrei durch.
Die Rohergebnisse in `phase1_init_sensitivity_local_gpu_arclen/` und `_legacy/` sind jetzt im Repo, eine
**inhaltliche Auswertung steht noch aus**. Sie gehört zu Schritt A4 (Report mit `build_phase01_report.py --mode
local_gpu`, danach Ergebnis-Review). Antigravitys `phase01_local_gpu_final_report.md` von 10:43 beruht noch auf der
alten Referenz und ist deshalb nicht im Repo.

Aus dem alten Lauf gelten unabhängig von der Referenz weiter (geprüft gegen die alten CSVs):
- **1.1:** E_param und das physikalisch richtige E_arclen korrelieren innerhalb einer Form kaum (Spearman 0,03–0,25).
  Wer nach E_param auswählt, wählt oft den falschen Kandidaten.
- **1.2, mittleres E_arclen mit Bogenlängen-Gewichtung.** Beste Baseline jeweils fett:

  | Solver | `dit630` | `old500` | `selfsup` | `linear` | `linear_L35` | `random_walk` |
  |---|---:|---:|---:|---:|---:|---:|
  | Adam (beta=100, 300 It.) | 0,118 | 0,147 | 0,134 | 0,765 | 0,827 | **0,677** |
  | TSVEC (beta=1, 150 It.) | 1,016 | 1,097 | 0,784 | **2,549** | 2,958 | 3,071 |
  | Sun (300 It.) | 1,304 | 1,727 | 3,066 | **9,269** | 12,777 | 13,755 |

  Bei Adam und Sun liegen die gelernten Starts klar vorn. Der TSVEC-Abstand ist überzeichnet: TSVEC bei beta=1 ist
  nach 150 Iterationen schon wieder von seinem Minimum nach oben diffundiert. Bei den gelernten Starts liegt das
  Minimum bei Iteration 20–40 (0,46–0,70) und steigt bis 150 auf 0,78–1,10; `linear` fällt noch bis Iteration 100.
- **1.2b, Wirkung der Bogenlängen-Gewichtung (ohne → mit), nach Solver getrennt:**
  - **Adam:** Gelernte Starts werden 7–9× besser (`dit630` 1,089 → 0,118, `old500` 1,143 → 0,147, `selfsup`
    0,948 → 0,134), Baselines nur 2,2–2,5×.
  - **TSVEC:** Gelernte Starts werden nur 1,3–1,9× besser (`dit630` 1,334 → 1,016, `selfsup` 1,519 → 0,784). Alle
    Baselines werden **schlechter**: `linear` 1,717 → 2,549 (+48 %), `linear_L35` +69 %, `random_walk` +77 %.
  - Ohne Gewichtung schlagen die gelernten Starts `linear` bei TSVEC also nur um 1,1–1,3×. Der große TSVEC-Abstand in
    1.2 ist zum Teil ein Effekt der Gewichtung, nicht der Starts.
- **1.3 Hindernisse, Anteil zulässiger Kandidaten (200 It.):**

  | Szenario | Solver | `dit630` | `old500` | `selfsup` | `linear` | `linear_L35` |
  |---|---|---:|---:|---:|---:|---:|
  | `narrow_gate` | Adam | 100 % | 100 % | 100 % | 60 % | 90 % |
  | `narrow_gate` | TSVEC | 95 % | 100 % | 60 % | 20 % | 95 % |
  | `diagonal_barrier` | Adam | 95 % | 100 % | 45 % | 90 % | 100 % |
  | `diagonal_barrier` | TSVEC | **25 %** | **5 %** | 70 % | 35 % | 60 % |
  | `u_trap` | Adam | 0 % | 0 % | 0 % | 80 % | 95 % |
  | `u_trap` | TSVEC | 0 % | 0 % | 0 % | 0 % | 90 % |

  Nur `narrow_gate` ist ein klarer Vorteil für gelernte Starts. Bei `diagonal_barrier` mit TSVEC kreuzen `dit630`
  (35 %) und `old500` (65 %) die Wand oft; dort sind sie schlechter als die geraden Baselines. `u_trap` ist ein
  ehrlicher Fehlschlag für alle gelernten Starts.

**Nicht mehr gültig** sind alle alten Spalten „Mean/Best > 2× Ref“ und alle OOD-Abstände in 1.4 (Referenz zu schwach).

### 3.4 WP1-Statistik über das Cluster-Archiv

`results/wp1_thesis_stats/` (von Antigravity): gepaarte Wilcoxon-Tests mit Holm-Korrektur über die Transfer-DBs, dazu
die Thesis-Figuren 2, 3, 4 und 7. Sie sind unverändert übernommen. Die Spaltenbeschriftung `n_iters` ist jetzt als
Lauf-Budget gekennzeichnet, und `lintsvec_b10` steht in Fig. 2.

## 4. Offen

1. **Phase-1-Neulauf auswerten** (fertig 11:47, Rohdaten im Repo, Logs in `results/logs_local/*_rerun.log`).
2. **A4 (Antigravity):** `build_phase01_report.py --mode local_gpu` erst nach dem Neulauf, dann `review-result`
   durch Claude. In der Resume-Datei steht ein Warnhinweis.
3. **Modellwahl `old500` gegen `unet630`** (siehe 3.2, Punkt 3). Klären, bevor Thesis-Figuren mit `old500` entstehen.
4. Phase 2 statistisch absichern: mehr Varianten und Seeds, Sun eventuell mit mehr Iterationen. Zeiten auf
   freier GPU neu messen.
5. Plots für die Thesis überarbeiten. `phase2_holdout_panels_*`: eine Spalte pro Methode, Startmarker, Kennzahlen
   je Panel. Eine gemeinsame `WHITE_INFERNO`-Funktion für Phase 1 und 2. In `fewstep_pareto.png`: Labels entzerren
   und `selfsup` mit „ignoriert Start“ markieren.
6. Nachtrag ins Repo: Auch ältere, bisher uncommittete Ergebnisse vom 2026-11-16 bis 11-24 (Explorationsvergleich
   `extended`, budget5, Analysen zu lintsvec/Hindernissen/3D) sind jetzt mit gepusht, in einem eigenen Commit.
   Die 42-MB-DB `exploration_comparison_budget5.db` bleibt wie die anderen Auswertungs-DBs ausgeschlossen.
7. Aus der Codex-Review des Merges (2026-12-16 abends), nicht in diesem Merge geändert, weil der Code aus dem
   Cluster-Commit `bc14586e` stammt: `solver_init_study/run_study.py` hängt beim `commit` erst Zeilen und Traces an und
   markiert den Task danach als fertig. Ein Abbruch dazwischen führt beim Resume zu doppelten Zeilen. Außerdem prüft
   das Resume nur die `done_*.txt`-Marker, nicht die zugehörigen Daten. Vorschlag: pro Task atomare Dateien oder
   Duplikate beim Laden entfernen, dazu ein Test. Rolle `coding` (Codex).
