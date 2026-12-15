# Abschlussanalyse: Inventar aller Ergebnisse und vorbereitete Tests (2026-12-14)

Ausgangsfrage: Stimmt „der Prior umgeht die lokalen Minima und schlägt den Solver“? Die Solver-Studien zeigen eine
starke Init-Abhängigkeit, die gelernten Inits helfen im Active-Sensing-Benchmark aber kaum. Dieses Dokument fasst
(1) den Stand aller Ergebnisordner zusammen, (2) beschreibt die für die Abschlussanalyse vorbereiteten Tests und
(3) hält die ersten lokal gewonnenen Ergebnisse fest. Cluster-Jobs sind **vorbereitet, nicht eingereicht**.

## 1. Inventar (Kernaussagen je Ergebnisquelle)

**Solver-Ebene (solver_init_study, 7.920 W1-Läufe).**
- Init-Anteil der Varianz (η²):
  - 0,73–0,95 bei kernel_erg, mmd, fourier_gd, svgd, sun_stein, ce;
  - TSVEC 0,60 (worst/best 1,17, 0 % Fails);
  - fourier_gn 0,47, sun_sinkhorn 0,38.
- Lokale Metriken verpassen ferne Moden (W2).
- TSVEC zahlt eine schlechte Init nur in Iterationen (W3).
- Informierte tsp-Init ist für GN/TSVEC nicht die beste.

**Bekanntes Ziel (eigenes Setting, nicht der Benchmark).**
- Stress-Plan-Ebene (TSVEC β1), E(Strahlen)/E(Netz) @1000:
  - G1 1,04, G2 1,10, G3 2,68, G4 1,59;
  - „stuck“ (Ratio > 1,5): G3 85 %, G4 56 %.
- Bekannte Missionen vs. lintsvec_full: 1,6–4,3× je Gruppe.
- Holdout: 1,2–1,7×.
- Szenario-Screen bekannt:
  - s6/s7 (≤25 its): Netz ≈ 2× besser als tsp_fill;
  - s9 (500 its) und gleiche Pfadlänge (s10–s12): Gleichstand.

**Refiner-Varianten (stress, bekannt).**
- unet630 driven @1000: β1 3,02, β10 2,39, β100 2,40, GN 2,65, Adam 2,33.
- lintsvec: β1 4,82, GN 2,72.
- β1-Nachverfeinerung verschlechtert unet630 driven von 2,39 (@25) auf 3,02 (@1000).

**Active Sensing (Benchmark).**
- lintsvec ist #1 im Rang in 2D, 2D mit Hindernissen und stress_active.
- 3D eben: kein Netz signifikant besser.
- gpgoal hat das niedrigste E_truth.
- Screen s0–s4: kein Netzvorteil.
- Gepaart (sweep.db, AK):
  - unet630@0 vs. lintsvec@1000: 1,007 [0,90; 1,12];
  - unet630@1000 1,18× schlechter.
- Netze planen besser (E_ref 0,19 vs. 0,27), fahren aber kürzer (5,0 vs. 6,8 pro Runde).
- Innerhalb einer Form gilt Spearman(seg_len, E_truth) ≈ −0,3.

**Ältere / andere Quellen.**
- mission_eval_20261006 (Sun, 1500 its): cfm = linear.
- svgd_convergence_20261001 (Adam-Typ, bekannt): CFM spart 3–4× Iterationen.
- cfm_models / lm_model_eval: chord-Init ist nach 25 LM-its besser als jede Netz-Init.
- svgd_variants (selfsup): mit GN-Solvern landet der Prior in einem leicht schlechteren Becken; klar hilfreich nur unter Adam.
- 3D Active Sensing (Nov., Sinkhorn-Footprint, 150 its, 30 Kandidaten): Netze ~33 % besser. Unter der Fourier-Metrik des späteren Ebenen-Benchmarks verschwindet das → metrik- und setup-abhängig.
- 3D-DiT-S auf verfeinerter DB: roh 2× besser, im Active Sensing nicht.

**Kosten (RTX 3090, 8 Kandidaten).**
- Init: unet630 1,48 s, dit630 0,93 s, selfsup 0,009 s, Strahlen 0,002 s.
- TSVEC 1,67 ms/Iteration; lintsvec plateaut nach ~25 its (0,04 s).
- RQ6 λ₀: warm = kalt (Median 9 ALM-Iterationen).

## 2. Vorbereitete Tests

Alle neuen Funktionen sind Opt-in, die Defaults sind unverändert. Für `TsvecSvgd` ist die Bit-Identität geprüft. Alles ist in `thesis_architecture/evaluation_full_matrix/`, Code und Task-DBs sind auf den Cluster gesynct.

### A. Kontrafaktische Runden-Studie (Kern, Cluster) — `round_target_study.py`

**Idee.** Die Planungssituation einer Runde wird eingefroren und von allen Inits und Solvern neu geplant:
- Belief-Ziel, Start und die bisher gefahrenen Segmente stammen aus einer gespeicherten lintsvec-Mission.
- Damit entfällt das Confounding des Benchmarks: Jede Methode erzeugt dort ihre eigenen Ziele.

**Inits** (je 8 Kandidaten):
- `rays` (Benchmark-Strahlen);
- `tsp` (tsp_fill auf dem Rundenziel, je NMS-Radius 0,06–0,24 → divers, k̄ ≈ 0,14; informiert, nicht gelernt);
- `unet630`, `dit630` (Benchmark-Seeds, Cutoff, CFG);
- `mix` (4 unet630 + 4 Strahlen).
- Post-hoc kommen Portfolios dazu: unet630+rays, tsp+rays, unet630+tsp.

**Solver:**
- `b1` (Benchmark);
- `gn` (ohne Schwarm-Kopplung);
- `gn_arc` (Opt-in, konstante Geschwindigkeit, siehe E).

**Gespeichert** je Checkpoint (0…500) und Kandidat:
- E_plan (Solver-Ziel);
- E_exec (wie gefahren, Bogenlänge);
- kontrafaktisches E_truth der Mission nach dieser Runde;
- swept06, seg_len;
- k̄ (Schwarmdiversität) und Zeiten.

**Daten:** 3.240 Runden.

| Quelle | Runden |
|---|---|
| stress_active | 2.032 |
| groups_active | 592 |
| val2d (Varianten 0–2) | 616 |

- Runde 0 ist gleichförmig und wird nur für 8 Missionen je Kernel genommen.
- Task-DBs: `results/round_target_study/tasks_*.db`, lokal extrahiert.

**Reproduktionscheck** (eingebaut): Strahlen + b1 nach 500 its = gespeicherte Benchmark-Runde. Lokal getestet: |Δ| ≤ 0,1 %, einmal 1,8 % (float16-Ziel).

**Analyse** (`analyze_round_target_study.py`, lokal nach dem Pull):
- Vorteil je Zielgruppe (G0–G4), Runde, Solver, Auswahlregel (plan vs. exec) und Checkpoint;
- Wall-Clock-Achse;
- Diversität vs. Rohqualität;
- Bootstrap über Missionen.

**Aufwand:** Schätzung ~17 s/Runde auf RTX → ~15 GPU-h. Das Job-Array hat 14 Shards à ~1,2 h.

### B. Zielgruppen der Belief-Ziele (lokal, erledigt) — `classify_round_targets.py`

Ergebnis in `results/round_targets/`.

**Klassifikator:**
- G0 „diffus“ ist neu: Träger ≥ 50 % der Fläche (keine Stress-Form ist größer als 0,45).
- G1–G4 per Entscheidungsbaum (Tiefe 3) auf den 162 Stress-Formen, interpretierbar:
  - `m_out > 0,246` → G3;
  - `elong ≤ 1,75` → G1;
  - `area > 0,166` → G4;
  - sonst G2.
- Trainingsgenauigkeit 92,6 %, Leave-one-family-out 56 % (ehrlich schwach, weil die Gruppen familienweise vergeben sind).

### C. Solver-Dimension der Gruppenanalyse (lokal, erledigt)

`analyze_target_groups.py --solver_plan_dirs …`, Ausgabe `results/target_groups/solver_groups.csv` und `fig_solver_groups.png`. Bekanntes Ziel, Stress-Plan-DBs; die bestehenden Ausgaben sind unverändert.

### D. Gleiche Pfadlänge im Active Sensing (Cluster) — `run_job_scenario_screen.bash`, GROUP=5

Konfigurationen (Benchmark-Setting ohne Vorwissen, `--seg_budget = --walk_len = L` für alle Methoden):
- `s13_as_L40` (L = 4,0);
- `s14_as_L50` (L = 5,0);
- `s15_as_L40_it25` (L = 4,0, 25 its).

Methoden: dit630, unet630, lintsvec, linadam, gpgoal, tsp_fill, smc, cgreedy. `KERNELS=ak` ist optional (Default rbf wie die übrigen Screens). Auswertung mit dem bestehenden `analyze_scenario_screen.py`.

### E. Opt-in-Zielfunktion mit konstanter Geschwindigkeit — `TsvecSvgd(time_param='arclength')`

**Was sich ändert:**
- Der Ergodik-, Rand- und Hindernisterm wird auf der Bogenlängen-Abtastung der Kurve ausgewertet. Das ist exakt das, was die Mission fährt (`resample_arclength`).
- Glattheit und Kernel bleiben auf der B-Spline-Parametrisierung.
- Lagged Gauss-Newton: Die Abtastgewichte werden je Schritt neu bestimmt und für den Jacobian festgehalten.
- Durchgereicht über `BatchedTsvecSvgdTorch(time_param=…)`.

**Smoke-Test** (3 Stress-Runden): Ohne Kopplung (`gn_arc`) sinkt der gefahrene Fehler stetig auf ~1–2,5. Mit β1-Kopplung (`b1_arc`) stagniert er bei ~6–7.

**Status:** Modellierungsentscheidung. Im Benchmark ist sie nicht aktiv, nur als Refiner in Test A.

### F. Anytime / Wall-Clock (lokal, erledigt) — `analyze_anytime_wallclock.py`

Ergebnis in `results/anytime_wallclock/`. Kostenmodell kalibriert auf RTX 3090 (`timing_components.csv`), Daten aus `sweep.db` (AK, 25 Validierungsformen).

### G. Metrik-Robustheit

In A integriert (swept06 neben E_truth je Kandidat). Kein eigener Job.

## 3. Erste Ergebnisse (lokal, vorhandene Daten)

**B — Belief-Ziele sind lange diffus.** Anteil G0 bei lintsvec in den Runden 0–4:

| Quelle | Runde 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| val2d | 100 % | 100 % | 93 % | 64 % | 39 % |
| stress | 100 % | 90 % | 65 % | 7 % | 0 % |
| groups | 100 % | 100 % | 86 % | 30 % | 15 % |

- Erst in den Runden 3–4 entstehen G3-Ziele (stress ~72 %) bzw. G4-Ziele (val2d ~59 %).
- Netze und Strahlen sehen dieselbe Gruppenverteilung.
- Folgerung: 52–79 % aller Planungsrunden (je nach Quelle) planen auf ein diffuses Ziel, für das es keinen informierten Prior geben kann.

**C — Der bekannte-Ziel-Vorteil ist solverabhängig.** E(Strahlen)/E(unet630), gefahren @1000, gleicher Refiner:

| Gruppe | b1 | b10 | b100 | gn | adam |
|---|---|---|---|---|---|
| G1 | 1,01 | 1,03 | 0,88 | 1,03 | 0,98 |
| G2 | 1,29 | 1,59 | 1,55 | 1,52 | 1,27 |
| G3 | 2,18 | 2,08 | 2,00 | **1,09** | 1,30 |
| G4 (nur Ringe 0,40, n = 6) | 5,16 | 4,82 | 2,76 | **1,40** | 0,84 |

- Der große Vorteil in G3/G4 ist zum guten Teil ein Effekt der gekoppelten β1-Dynamik: Sie lässt die Strahlen hängen. Mit ungekoppeltem GN holen die Strahlen fast auf.
- Robust bleibt nur G2 (Linien/Risse, ×1,3–1,6).
- dit630 und unroll630 zeigen dasselbe Muster.

**F — Bei gleicher Rechenzeit gewinnt kein Netz.**
- Bezogen auf lintsvec bei gleicher Rechenzeit (gepaart, Kurve interpoliert):
  - unet630@0: 1,00 [0,91; 1,10];
  - unet630@25: 0,84;
  - dit630@25: 0,80;
  - selfsup@25: 0,77 (> 1 heißt Netz besser).
- Die Netz-Init kostet so viel wie ~900 TSVEC-Iterationen der Strahlen, deren Kurve nach ~25 Iterationen flach ist.

**A — Smoke-Test (CPU, 4 Runden, 30 its, nicht belastbar).** unet630 ist roh wie gefahren schon gut: E_exec 1,8 vs. Strahlen 10,8 bei E_plan 7,8. Die Nachverfeinerung auf E_plan verbessert E_exec kaum. Das ist ein Hinweis auf den Plan/Fahrt-Mismatch als Mechanismus; die Studie quantifiziert ihn.

## 4. Einreichung (nach Freigabe)

```bash
cd ~/Master_thesis/thesis_architecture/evaluation_full_matrix
sbatch --qos=scavenger run_job_round_target_study.bash              # Test A, 14 Shards
GROUP=5 sbatch -t 08:00:00 run_job_scenario_screen.bash             # Test D (rbf)
GROUP=5 KERNELS=ak sbatch -t 10:00:00 run_job_scenario_screen.bash  # Test D (ak), optional
```

**Danach** (lokal):
- Ergebnisse pullen: `results/round_target_study/*__lintsvec/` und `plots/exploration_comparison_screen_s1[3-5]*`.
- Auswerten:
  - `python analyze_round_target_study.py`
  - `python analyze_scenario_screen.py`

Ohne die Bogenlängen-Variante: `REFINERS=b1,gn sbatch …`. Sie lässt sich später mit `REFINERS=gn_arc` nachreichen; die gespeicherten Inits werden dann wiederverwendet.

## 5. Ergebnisse der Cluster-Läufe (eingereicht 2026-12-14, Jobs 272878 und 272879)

### A. Runden-Studie (3.240 von 3.240 Runden, 15 Kombinationen je Runde)

Ausgabe in `results/round_target_study/analysis/`. Reproduktion des Benchmarks: Median |Δ E_truth| 0,03 %, 95. Perzentil 1,6 %.

**Gegen den Benchmark (Strahlen + TSVEC β1, 500 its), alle Gruppen, Auswahl nach Plan-Fehler.** Lesart:
- „Fahrt“ = E_exec-Verhältnis, Fehler der gefahrenen Bahn gegen das Rundenziel (> 1: besser).
- „Mission“ = kontrafaktische Änderung des Missionsfehlers nach der Runde (> 0: besser; klein, weil die Vorgeschichte geteilt ist).

| Konfiguration | Fahrt | Mission | Gewinnrate |
|---|---|---|---|
| unet630 ohne Solver | 1,17 | −5,5 % | 32 % |
| unet630 + β1, 500 its | 1,21 | −3,7 % | 36 % |
| unet630 + GN, 500 its | 1,47 | −6,3 % | 22 % |
| Strahlen + GN, 500 its | 1,34 | −5,7 % | 26 % |
| **Strahlen + gn_arc, 500 its** | **2,34** | **+2,3 % [1,9; 2,6]** | **64 %** |
| unet630 + gn_arc, 25 its | 2,66 | +0,2 % (n.s.) | 55 % |
| unet630 + gn_arc, 500 its | 2,90 | +1,5 % | 61 % |
| tsp (informiert) + β1, 500 its | 1,08 | −2,9 % | 38 % |

**Netz gegen Strahlen, gleicher Solver und gleiche Iterationszahl, je Zielgruppe** (Missionsänderung; unet630, dit630 analog):

| Gruppe (Runden) | β1 @25 | β1 @500 | GN @25 | gn_arc @25 | gn_arc @500 |
|---|---|---|---|---|---|
| G0 diffus (1.642) | −6,2 % | −5,3 % | −0,8 % | −1,0 % | −1,2 % |
| G1 kompakt (26) | −2,5 % | −1,4 % | +2,2 % | +2,7 % | 0,0 % |
| G2 Linien (63) | −1,2 % | −1,1 % | +1,3 % | +2,5 % | −0,6 % |
| G3 getrennt (989) | −1,4 % | −1,4 % | +1,8 % | +2,4 % | −0,2 % |
| G4 groß (520) | −1,6 % | −2,5 % | +1,9 % | +2,9 % | −0,5 % |

Gegen das Rundenziel ist das Netz in allen Gruppen besser: Fahrt-Verhältnis bei 25 its 1,3–3,2×, bei 500 its noch 1,0–1,4×.

**Folgerungen:**
1. Das gelernte Init hilft im Active Sensing nur als Anytime-Vorteil: bei kleinem Budget (~25 its), mit nicht gekoppeltem Solver (GN / gn_arc) und nur in nicht-diffusen Runden (G1–G4, +1,3 bis +2,9 % je Runde). Bei Konvergenz (500 its) verschwindet er in jeder Gruppe.
2. In G0 (51 % aller Runden) hilft es nie.
3. Mit der Benchmark-Dynamik β1 ist das Netz in jeder Gruppe und bei jedem Budget im Missionsfehler schlechter, obwohl es das Rundenziel besser trifft. Der Grund sind die kürzeren Bahnen (z. B. 6,2 vs. 7,1 je Runde bei 500 its).
4. Der größte Hebel ist die Zielfunktion mit konstanter Geschwindigkeit (gn_arc). Sie ist der einzige Solver, der den Benchmark im Missionsfehler schlägt, und wirkt vor allem in G1–G4 (Abbildung `fig_truth_by_group_gn_arc.png`).
5. Bei gleicher Rechenzeit (eine Netz-Init kostet ~850 Iterationen) liegt Strahlen + gn_arc @500 (+2,3 %) vor unet630 + gn_arc @25 (+0,2 %).
6. Die informierte TSP-Init ist überall schlechter als das Netz und meist auch schlechter als die Strahlen. Die Mischung (4 Netz + 4 Strahlen) ist mit β1 die robusteste Variante: gleichauf mit dem Benchmark bei 500 its.

### D. Gleiche Pfadlänge im Active Sensing (rbf, 25 Formen × 2 Varianten)

Ausgabe in `results/scenario_screen_stage3/`. E_truth(lintsvec)/E_truth(Netz), gepaart, > 1 heißt Netz besser:

| Konfiguration | unet630 | dit630 |
|---|---|---|
| s0_ref (Benchmark, Netz fährt 6,0 vs. lintsvec 6,9 je Runde) | 0,88 [0,82; 0,93] | 0,80 [0,75; 0,86] |
| s1_bud (Deckel 6,1) | 0,90 [0,83; 0,97] | 0,83 [0,77; 0,89] |
| **s13 L = 4,0** | 1,05 [0,91; 1,23] | 0,96 [0,77; 1,20] |
| s14 L = 5,0 | 0,91 [0,83; 0,99] | 0,91 [0,84; 1,00] |
| **s15 L = 4,0, 25 its** | 1,06 [0,93; 1,22] | **1,12 [1,01; 1,27]** |

Bei gleicher Pfadlänge verschwindet der signifikante Nachteil der Netze. Bei L = 4,0 ist es Gleichstand, mit 25 Iterationen ist dit630 knapp signifikant besser. Bei L = 5,0 bleibt ein Nachteil von 9 %. tsp_fill schlägt bei L = 4,0 beide Netze (0,75–0,82).
