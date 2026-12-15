# Kontext: Zielgruppen – wo und wie hilft eine gelernte Initialisierung? (Session 2026-12-07)

Auftrag (Philipp): alle Arten von Zielverteilungen aus den vorhandenen Tests in 3–4 Gruppen einteilen, die
Aussagen erlauben, *wo* und *wie* eine gelernte Initialisierung hilft (Beispiele: großflächige Buchstaben,
scharfkantige Risse, getrennte Zielbereiche). Vorhandene Ergebnisse nutzen, fehlende Tests vorbereiten.

**Status (2026-12-08):** alle 5 Zusatzjobs fertig (261322 Plan groups L4, 261323/261324 Active groups
RBF/AK, 261325 Plan stress L6, 261326 Plan groups L6), gepullt und ausgewertet; Ergebnisse in Abschnitt
„Ergebnisse der Zusatztests" unten. `results/target_groups/` (L4, alle Quellen) und
`results/target_groups_L60/` (Plan-Ebene mit Pfadbudget 6,0).

## Ergebnisse der Zusatztests (2026-12-08)

Plan-Ebene, bekanntes Ziel, E(Gerade+TSVEC)/E(Netz+TSVEC) nach 1000 Its. (hängt fest), Budget 4,0 → 6,0:
| Familie | Stufen | x@1000 (hängt fest), L4 | L6 |
|---|---|---|---|
| letters | 0,30 / 0,55 / 0,80 | 1,02 (0 %) / 1,14 (0 %) / **1,59 (67 %)** | 1,00 / 1,09 / **2,11 (83 %)** |
| cracks | 0 / 2 / 5 Zweige | 1,08 / 1,08 / 0,88 (alle 0 %) | 1,24 / 0,99 / 1,30 (0–33 %) |
| rings 0,40 (Vergleich) | | 7,15 (100 %) | 18,6 (100 %) |
| G3 gesamt | | 2,68 (85 %) | 2,73 (80 %) |
| G1 / G2 gesamt | | 1,04 / 1,10 (5 % / 4 %) | 1,02 / 1,09 (12 % / 19 %) |

- **Risse bleiben G2**, auch mit 5 Verzweigungen: Sackgassen machen sie nicht zu G3. Am Anfang ×47–91 besser,
  nach 1000 Its. gleich auf.
- **Großflächig (G4) erst ab Ausdehnung ≈ Arbeitsraum:** Buchstabe 0,30 verhält sich wie G1, 0,55 wie G1/G2,
  erst 0,80 bleibt die Gerade dauerhaft schlechter (1,6×, 67 %). Grenze passt zur Merkmalsanalyse
  (Trägheitsradius ≈ 0,3: letters 0,80 = 0,31, rings 0,40 = 0,39; letters 0,55 = 0,21, rings 0,28 = 0,27).
  Die a-priori-Zuordnung letters 0,55 → G4 ist damit falsch; im Mapping belassen (vorab festgelegt), Gruppe
  G4 aber als „Ausdehnung ≳ 0,3" lesen.
- **Budget ist nicht die Ursache:** mit lockererem Budget (6,0) bleibt G3 gleich (2,7×) und G4 wird stärker
  (rings 0,40 18,6×, letters 0,80 2,1×). Ausreißer: far 0,45 bei L6 6,1× (50 % hängen) – Gerade „verläuft" sich
  mit mehr Pfadlänge.
- **Active Sensing:** auch auf den neuen Familien kein Vorteil gegen Gerade + TSVEC (cracks 0,94–1,03,
  letters 0,30/0,55 0,85–0,94); bei **letters 0,80 ist das Netz klar schlechter (0,70 AK / 0,81 RBF)** – absolut
  aber kleine Fehler (E 3,4 vs. 2,4 AK), weil jede flächige Bahn den großen Buchstaben gut abdeckt;
  lintsvec ist dort die beste Methode. gpgoal ist bei Rissen und kleinen/mittleren Buchstaben mit Abstand
  am besten (Faktor 1,5–4 vor allen anderen). Gruppenweise jetzt (RBF/AK, unet630): G1 0,96/0,97,
  G2 0,94/0,97, G3 0,96/0,95, G4 0,91/0,84.
- Spearman (jetzt 162 Stressformen): Ausdehnung 0,78 mit log-Vorteil nach 1000 Its., 0,79 mit „hängt fest";
  Zahl getrennter Regionen 0,60 / 0,73.

## Die vier Gruppen (Zuordnung nach Geometrie, festgelegt vor dem Blick auf die Ergebnisse)

| Gruppe | Was | Stressfamilien (Stufe) | Holdout-Formen |
|---|---|---|---|
| G1 kompakt | ein zusammenhängender, kompakter Bereich, auch weit vom Start | far (alle), imbalance 0.03/0.1, multiscale 0.1, *neu: letters 0.30* | keine (alle Holdout-Formen füllen den Arbeitsraum) |
| G2 Linien/Risse | ein zusammenhängender, dünner Bereich: Risse, Polygonzüge, kleine Konturen | thin (alle), rings 0.15/0.28, *neu: cracks 0/2/5* | rand_ana_poly(_complex), organic |
| G3 getrennt | mehrere getrennte Bereiche mit nennenswerter Masse | islands, strokes, imbalance 0.3, multiscale 0.25/0.5 | rand_gmm(_complex), cjk, korean |
| G4 großräumig/umschließend | ein zusammenhängender Bereich, der den Start weiträumig umgibt bzw. eine große Fläche überspannt | rings 0.40, *neu: letters 0.55/0.80* | A, a_lc, greek_upper_0, digit_5 |

Mapping im Code: `STRESS_GROUP`, `HOLDOUT_GROUP` in `analyze_target_groups.py` (leicht änderbar).

## Belege (Zahlen aus `results/target_groups/group_summary.csv`)

**Solver-Ebene, bekanntes Ziel** (`stress_test_L40/plans.db`; Netz-Init + TSVEC vs. gerade Strahlen + TSVEC,
gleicher Solver, 8 Kandidaten, 1000 Its.; Verhältnis E(Gerade)/E(gelernt), Median pro Form;
„hängt fest" = nach 1000 Its. noch > 1,5× schlechter):

| | Its. 0 | 25 | 100 | 250 | 1000 | hängt fest |
|---|---|---|---|---|---|---|
| G1 kompakt (n=36) | 43× | 35× | 5,5× | 1,4× | **1,06×** | 6 % |
| G2 Linien/Risse (n=30) | 77× | 29× | 3,4× | 1,4× | **1,11×** | 7 % |
| G3 getrennt (n=54) | 18× | 8,6× | 4,1× | 3,1× | **2,7×** | **85 %** |
| G4 großräumig (n=6, nur rings 0.40) | 29× | 32× | 13× | 9,8× | **7,1×** | **100 %** |

**Holdout, bekanntes Ziel** (`init_comparison_20261019`, volle Verfeinerung, E(lineare Init)/E(CFM-Init),
geom. Mittel): TSVEC G2 1,17 / G3 1,72 / G4 1,43; Adam-SVGD G2 1,51 / G3 1,36 / G4 1,65.

**Missionen, bekanntes Ziel** (`stress_test_L40`, Budget 25 Its. × 2 Kand.): gegen lintsvec_full
(500 Its. × 8 Kand. = 80× Rechenaufwand) G1 4,25 [2,5; 7,3] (Sonderfall `far`: TSVEC verschlechtert den
Netzplan, s. u.), G2 1,69 [1,39; 2,04], G3 1,57 [1,39; 1,77], G4 2,34 [1,63; 3,46].

**Active Sensing (Benchmark)** (`stress_active_rbf/_ak`, 5 Runden, 500 Its. × 8 Kand.): gegen
Gerade + TSVEC **in keiner Gruppe ein Vorteil**: unet630 0,92–1,04, dit630 0,88–0,99, old500 0,90–1,03
(RBF/AK; < 1 = Netz minimal schlechter). Auch pro Runde nicht (Runde 0–4: 0,87–1,05; der Belief wird
informativ, der Vorteil kommt trotzdem nicht). Gegen Gerade + Adam-SVGD +2–11 % (G2 am deutlichsten:
1,09–1,11, G3 am wenigsten: 1,02–1,05).

**Validierung über Formmerkmale** (Spearman mit log-Vorteil nach 1000 Its. / „hängt fest", 126 Stressformen):
Ausdehnung der Masse (Trägheitsradius) 0,83 / 0,80; Zahl getrennter Regionen mit ≥ 10 % Masse 0,61 / 0,73;
Abstand zum Start 0,56 / 0,61; Umschließung 0,48 / 0,42; Fläche 0,30 / 0,19. Bei Iteration 0 sind dieselben
Merkmale *negativ* korreliert (−0,6): der Anfangsvorsprung ist bei kompakten Einzelzielen am größten, weil
die Gerade sie ganz verfehlt. → **Dünnheit/Scharfkantigkeit allein erzeugt keinen bleibenden Vorteil; die
räumliche Verteilung der Masse (getrennt oder weiträumig) schon.**

## Aussagen (wo / wie)

- **G1 + G2: Vorteil = Zeit.** Größter Anfangsvorsprung (bei Linien/Rissen ×77), aber TSVEC findet von der
  Geraden aus nach ~250 Iterationen dasselbe Minimum. Die gelernte Init spart ~100–250 TSVEC-Iterationen
  (Anytime, Replanning mit kleinem Budget), verbessert das Endergebnis bei vollem Budget nicht.
- **G3: Vorteil = Endqualität.** Die Gerade bleibt in 85 % der Formen in einem schlechteren lokalen Minimum
  (falsche Besuchsreihenfolge/Zeitaufteilung zwischen Regionen), auch mit 8 Kandidaten und 1000 Its.
- **G4: Vorteil = Endqualität, am stärksten** – aber nur mit einer Stressstufe (6 Formen) und 4
  Holdout-Buchstaben belegt → neue Familie `letters` vorbereitet.
- **Solverabhängigkeit:** Für lokale Metriken (Kernel-Ergodik, MMD, Sun-Stein) wird schon G1 „fern" zum
  Endqualitätsproblem (verlorene Moden, `solver_init_study` W2); für TSVEC nicht.
- **Active Sensing:** die Gruppenaussagen gelten für die Planung gegen eine *bekannte* Dichte. Im Benchmark
  verschwindet der Vorteil gegenüber Gerade + TSVEC in allen Gruppen. Hypothese: geplant wird gegen den
  GP-Belief/Akquisitions-Target, der getrennte/dünne Strukturen glättet → der Planer sieht effektiv
  G1-artige Ziele. (Noch nicht geprüft; dafür müssten Belief-Merkmale pro Runde geloggt werden.)

Nebenbefunde: `far`: TSVEC *verschlechtert* den Netzplan (planned 0,03 bei 25 Its. → 1,35 bei 1000), die
Gerade konvergiert auf dasselbe Niveau → TSVEC-Optimum ≠ E_truth-Optimum. Gerade + Adam-SVGD (1000 Its.)
schlägt Netz + TSVEC in G1/G2 deutlich (adam_x@1000 0,07–0,12) – Solver-, kein Init-Effekt.

## Vorbereitete Tests (gesynct, nicht abgeschickt)

Neu, opt-in (Default-Verhalten bit-identisch geprüft: DB-Inhalt und Stress-Auswertungstabellen):
- `stress_shapes.py --set groups` → `stress_shapes/stress_groups.db` (36 Formen) + Vorschau
  `stress_groups_preview.png`:
  - `letters` (G1→G4): derselbe fette Buchstabe (A, B, R, S, G, M, …) zentriert am Start, Größe 0,30/0,55/0,80,
    Unschärfe mitskaliert → nur die Ausdehnung variiert.
  - `cracks` (G2, Grenze zu G3): scharfkantiger Riss (3 Knicke 40–110°, Länge 1,0–1,4, σ 0,015) mit 0/2/5
    Verzweigungen (verschachtelt) → testet, ob Verzweigung (Sackgassen) Risse in Richtung G3 schiebt.
- `run_job_stress_test.bash`: Plan-Teil nimmt jetzt `TRUTH_DB`/`NAME` (Default-Pfad unverändert).
- `run_job_stress_active.bash`: opt-in `TRUTH_DB`/`NAME` (Default unverändert).
- `run_stress_test.py`: Analyse kennt die neuen Familien (`ss.ALL_FAMILIES`).
- Lokaler Smoke-Test (CPU, 2 Formen, 20 Its.) lief durch.

Befehle (aus `~/Master_thesis/thesis_architecture/evaluation_full_matrix`):
```
# 1) Solver-Ebene, bekanntes Ziel (~15 min)
PART=plan L=4.0 TRUTH_DB=stress_shapes/stress_groups.db NAME=groups sbatch run_job_stress_test.bash
# 2) Active Sensing (Benchmark), ~1 h bzw. ~3 h
KERNEL=rbf GROUP=all TRUTH_DB=stress_shapes/stress_groups.db NAME=groups_active sbatch -t 04:00:00 run_job_stress_active.bash
KERNEL=ak  GROUP=all TRUTH_DB=stress_shapes/stress_groups.db NAME=groups_active sbatch -t 08:00:00 run_job_stress_active.bash
# 3) optional: Budget-Enge als Ursache von G3/G4? (Plan-Ebene mit lockererem Pfadbudget, ~45 + 15 min)
PART=plan L=6.0 sbatch run_job_stress_test.bash
PART=plan L=6.0 TRUTH_DB=stress_shapes/stress_groups.db NAME=groups sbatch run_job_stress_test.bash
```
Danach lokal: Ergebnisse pullen, `python run_stress_test.py --parts analysis --truth_db stress_shapes/stress_groups.db --out_dir results/stress_test_groups_L40`
(bzw. mit `--kernel rbf|ak --mission_db ...` für die Active-Läufe, Ausgabe `results/groups_active_<k>/`),
dann `python analyze_target_groups.py` (liest alle Quellen automatisch; für L=6.0:
`--plan_dirs results/stress_test_L60,results/stress_test_groups_L60 --out_dir results/target_groups_L60`).

## Dateien
- `evaluation_full_matrix/analyze_target_groups.py` (neu), Ausgabe `results/target_groups/`:
  `fig_target_groups.png`, `group_summary.csv`, `cell_table.csv`, `shape_features.csv`,
  `feature_validation.csv`, `holdout_shapes.csv`
- geändert: `stress_shapes.py`, `run_stress_test.py`, `run_job_stress_test.bash`, `run_job_stress_active.bash`
- neu: `stress_shapes/stress_groups.db`, `stress_shapes/stress_groups_preview.png`
