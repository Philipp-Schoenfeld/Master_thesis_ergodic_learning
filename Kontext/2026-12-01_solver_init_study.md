# Kontext: Systematische Solver-Initialisierungsstudie (Session 2026-12-01)

Auftrag (Philipp): die vorhandenen Tests der Ergodik-Solver (ohne gelerntes Netz; verschiedene,
auch extreme Initialisierungen und Zielverteilungen) systematisch aufarbeiten, sinnvoll
strukturieren und belegen, **dass die Initialisierung wichtig ist und schlechte Ergebnisse zum Teil
auf schlechte Initialisierungen zurückgehen**. Vorlage: Philipps Solver-Liste (SMC, Fourier-TO,
Kernel-Ergodik, SVGD/SVES, TSVEC, Sun FM; empfohlen HEDAC, MMD, CE/stochastische TO) und
Schwächenkatalog W1–W8. Vorhandenes nutzen, wo sinnvoll, und erweitern.

**Status (2026-12-02):** Studie `thesis_architecture/solver_init_study/` fertig gerechnet (Job 253255,
alle 2128 Tasks) und lokal ausgewertet — **Ergebnisse in Abschnitt 4a**. Timing-Test 253227 lief
vorher (Abschnitt 4). Logs in `solver_init_study/cluster_logs/`.

## 1. Argumentationslinie (Gliederungsvorschlag für das Kapitel)

1. *Warum überhaupt optimieren?* Feedback-Regler (SMC, HEDAC) brauchen keine Init, sind aber bei
   endlichem Horizont deutlich schlechter und unglatter (W8) und bleiben an Symmetriepunkten stehen
   bzw. laufen nur auf Symmetrieachsen (W7). → Man braucht Trajektorienoptimierung.
2. *Optimierung braucht eine Init, und das Ergebnis hängt davon ab* (W1): gleiches Problem, 11 Inits
   × 10 Seeds × 9 Optimierer; Varianzanteil der Init (η²), schlechteste/beste Init, Rangkorrelation
   Init → Ergebnis.
3. *Mechanismus: entfernte Moden ziehen nicht* (W2), genau die Behauptung aus Li et al. (Ayvali 2017).
4. *Mehr Iterationen sind teuer bzw. helfen nicht* (W3), *Hyperparameter retten eine schlechte Init
   nicht* (W6), *Glattheit verschärft die Init-Abhängigkeit* (W5).
5. *Im Replanning ist der vorherige Plan keine gute Init*, wenn sich der Belief abrupt ändert (W4).
   → Motivation für einen zielkonditionierten, gelernten Warmstart (Grundprinzip der Arbeit).

## 2. Bestandsaufnahme: was es schon gab (vor dieser Session)

### Solver im Repo
| Solver | Datei | Rolle |
|---|---|---|
| TSVEC (Li 2026), 2D-Reimplementierung | `exploration/common/tsvec_svgd.py` | Haupt-Downstream-Solver |
| Adam-SVGD nach Liu & Wang / Lee 2024 (SVES) | `exploration/common/adam_svgd.py` | Partikel-Baseline |
| GUI-Adam-SVGD (`BatchedSvgdTorch`) | `evaluation_full_matrix/svgd_batched.py` | Philipps altes Setup |
| Sun FM Stein / Sinkhorn | `exploration/common/sun_refine.py`, `sun_sinkhorn.py` | Datengenerierung, Referenz |
| Levenberg-Marquardt auf TSVEC-Energie (= Li's GN-Baseline) | `teacher_study/pipeline.py` | Teacher-Studie |
| "smc" als diskreter Greedy-Schritt | `evaluation_full_matrix/mission_baselines.py` (`greedy_ergodic_path_fn`) | Missions-Baseline (kein echtes SMC-Gesetz) |
| CE (STOEC/Dubins), LB, SigKernel-CMA, OT-CFM | Wurzelordner `CE_Ergodic/` etc. | Einzelskripte, fest verdrahtete Pfade, nicht angebunden (`src/methods/*` sind **leere** Dateien) |

Fehlten: echtes SMC-Feedbackgesetz, HEDAC, Kernel-Ergodik (Sun T-RO), MMD (Hughes), Fourier-TO
erster Ordnung als eigene Variante, CE in der gemeinsamen Pipeline.

### Vorhandene Belege, zugeordnet zu W1–W8
| W | Quelle | Befund (Zahlen aus den vorhandenen Ergebnissen) |
|---|---|---|
| W1 | `teacher_study/results/full_20261024` (25 Holdout-Formen, 30 Sehnen-Inits je Form, LM deterministisch, kein Schwarm → Streuung = reiner Init-Effekt) | schlechteste/beste Sehne im finalen Fourier-Fehler (Median über Formen): LM w5 2.33×, w15 2.57×, w50 2.70×, Ruck 2.91×; TSVEC 2.69×, Adam 1.97×, Sun-Sinkhorn 2.19×. Hellinger nur 1.2–1.3× (Untergrenze komprimiert) |
| W1 | `evaluation_full_matrix/results/init_comparison_20261019` (25 Formen, Inits linear/random_walk/heuristic + Netze, TSVEC- und Adam-SVGD) | Adam-SVGD: random_walk 1.84× schlechter als heuristic (25/25 Formen), linear 1.34× (23/25). TSVEC: im Median robust (0.98–1.09×), aber schwere Ausreißer (max. 4.1× bzw. 6.9×) |
| W1/W3 | `rq_experiments` RQ1/RQ2, `results/all_rq_20261007` (100 zufällige 3-GMMs nach Suns Protokoll) | Sun FM vom eigenen Geraden-Kaltstart: Median-E nach 600 Its. 0.0020 vs. 0.0007 mit Heuristik-Init (2.9×); der Kaltstart braucht ~400 Its., um das Startniveau der Heuristik (0.0033) zu erreichen; Tail max. 0.0295 vs. 0.0041 |
| W1 | `ergodic_dataset_generator/ergodic_solver.py` | unsere eigene Ground-Truth-Erzeugung nutzt für Sun eine formbewusste Heuristik-Init (`_generate_initial_trajectory`) statt Suns Kaltstart |
| W2 | `ergodic_validation/results/final_v5` | Sun-Stein auf `blobs_75_25`: 61 % statt 75 % Zeit im schweren Blob (Stein-Score innerhalb einer Mode unabhängig vom Modusgewicht → Masse zwischen Moden wird nicht umverteilt) |
| W5 | Teacher-Studie, Kalibrierung | LM-Ruck w = 2 bleibt auf den Sehnen stecken; TSVEC-Ruck ≥ 0.03 kollabiert (Hellinger 0.57–0.81); Init-Abhängigkeit wächst mit dem Glattheitsgewicht (s. W1-Zeile) |
| W6 | `tsvec_svgd.py`-Docstring (Fixes 2026-10-10/11) | TSVEC mit Paper-Gewichten (3.0/5.0): ergodischer Fehler steigt 23 → 35; β = 1: nicht-monotone Verläufe, Endfehler 0.2–3.6; β = 100 nötig. `sweep_modes.py`: K = 16/24 bringt kaum etwas |
| W3/W4 | `mission_eval_budget_sweep_*`, `convergence_tests_main*`, `2026-10-08_budget_matched_mission_eval.md` | unter knappem Budget entscheidet die Glattheit der Rohinit: linear ≈ CFM ≫ random_walk |
| W8 | `mission_baselines.greedy_ergodic_path_fn`, `best_ray_path_fn` | Greedy-Ergodik und "beste Gerade ohne Suche" als Missionsbaselines (nur Missionskontext) |
| Lit. | Li et al. 2026, Tab. I + Text (PDF in `papers/Papers`) | GN "frequently becomes trapped in local minima", Buchstaben unkenntlich; TSVEC ohne Abbruchkriterium, feste 1000 Its., 138–145 s je Szenario; Init = Gerade zwischen den zwei entferntesten Punktwolken + Rauschen (Var. 0.005) |
| Lit. | Suns Tutorial (`ergodic_validation/reference_sun_check.py`) | Init = x0 mit Geschwindigkeit zur Mitte, Steuerung 0 → Gerade x0 → 1 − x0 |

**Lücken im Bestand:** keine extremen Inits; keine Solver außer TSVEC/Adam/Sun/LM; kein
kontrolliertes Mode-Abstand-Experiment; keine Feedback-Regler mit echtem Gesetz; keine
Konvergenzkurven je Init; kein Replanning-Experiment mit Warm-vs-Kalt-Init; keine Symmetrietests.

## 3. Neue Studie `thesis_architecture/solver_init_study/` (Details: README.md dort)

- `common.py` (Konventionen, gebatchte TSVEC-Energie), `targets.py` (8 W1-Ziele, farmode-Familie,
  W4-Belief-Updates, W7-Symmetrieziele, Regionen je Mode), `inits.py` (11 Inits in 4 Gruppen:
  Literatur `line_sun`/`line_li`, generisch, informiert-nicht-gelernt `tsp`, extrem
  `point`/`corner`/`far_line`), `solvers.py` (9 Optimierer + SMC + HEDAC, eine Schnittstelle,
  Traces mit GPU-Wandzeit), `metrics.py` (erg_k10 **und** solver-unabhängiger Hellinger, Moden-
  Verhältnisse), `experiments.py` (W1–W8 als 2128 Tasks / 15249 Seed-Läufe), `run_study.py`
  (resumierbar, Worker-Dateien, SIGTERM-fest), `analyze_study.py` (Tabellen, Abbildungen, report.md),
  `test_solver_init_study.py` (11 Tests), zwei sbatch-Skripte.
- Neu implementiert: SMC (Mathew & Mezić, Gesetz erster Ordnung), HEDAC (Ivić, DCT-Neumann-Löser,
  per Test gegen den diskreten Operator geprüft), Kernel-Ergodik (Sun T-RO-Metrik), MMD (Hughes),
  CE, Fourier-TO mit Adam.
- Einzige Änderung an bestehendem Code: `teacher_study/pipeline._levenberg_marquardt(callback=None)`
  (opt-in; Test zeigt bit-identisches Ergebnis; `test_teacher_study.py` weiter grün).

### Entscheidungen (von mir getroffen, bei Bedarf ändern)
- Alle B-Spline-Optimierer auf 25 CPs (Thesis-Repräsentation), 1000 Its., gleiche Energie/Gewichte.
- Startpunkt gehört zum Problem: jede Init startet in x0 (synthetische Ziele: Suns x0 = (0.1, 0.2),
  Holdout: x0 aus der DB).
- Schwarm-Löser: 16 Partikel, Ergebnis = bester Partikel nach erg_k10 (Median zusätzlich gespeichert).
- Kalibrierung Kernel/MMD einmalig (README "Calibration"): w = 0.2; Bandbreite 0.02 bzw. 0.05.
- Zielkriterium W3: Hellinger ≤ i.i.d.-Untergrenze + 0.1.
- GPU-Typ für alle Worker gleich (`-C rtx3090`), weil W3 Zeiten über Solver vergleicht.

## 4a. ERGEBNISSE Hauptlauf (Job 253255, RTX 3090 gn04, 2128/2128 Tasks, 334 min, fertig 2026-12-01 22:50)
Daten: `solver_init_study/results/main/` (rows 23 556, traces 379 224), Auswertung lokal:
`results/main/analysis/{report.md, tables/, fig_*.png}`. Hellinger-Untergrenze i.i.d. 0.14–0.33;
"nicht ergodisch" = Hellinger > Untergrenze + 0.1.

**W1 (8 Ziele × 11 Inits × 9 Optimierer × 10 Seeds = 7920 Läufe).** Median über Ziele:
| Optimierer | η² Init (Hellinger) | schlechteste/beste Init: Hellinger / Fourier | Spearman Init→Ende | nicht ergodisch |
|---|---|---|---|---|
| Kernel-Ergodik | 0.94 | 3.36 / 169 | 0.83 | 65 % |
| MMD | 0.95 | 2.99 / 235 | 0.68 | 29 % |
| Fourier-TO (Adam) | 0.90 | 1.60 / 8.7 | 0.75 | 16 % |
| SVGD (SVES) | 0.83 | 1.51 / 5.9 | 0.68 | 8.5 % |
| Sun-Stein | 0.80 | 1.91 / 13.4 | 0.59 | 35 % |
| CE | 0.73 | 1.86 / 23 | 0.66 | 16 % |
| TSVEC | 0.60 | 1.17 / 1.7 | −0.17 | 0 % |
| Fourier-TO (GN) | 0.47 | 1.19 / 1.6 | −0.22 | 0 % |
| Sun-Sinkhorn | 0.38 | 1.13 / 1.7 | 0.22 | 0.1 % |
Nicht ergodisch nach Init-Gruppe (Literatur / generisch / informiert / extrem): Kernel 72/50/24/100 %,
Sun-Stein 48/21/13/56 %, MMD 14/5/0/87 %, Fourier-Adam 2/2/0/54 %, CE 1/3/0/55 %, SVGD 0/1/0/30 %;
TSVEC, GN, Sinkhorn überall ~0 %. Verpasste Moden (multimodale Ziele, extreme Init): Kernel 52 %,
MMD 32 %, Sun-Stein 29 % (Sun-Stein auch von Literatur-Geraden 18 %).
→ **Bei 6 von 9 Optimierern erklärt die Init 73–95 % der Ergebnisvarianz; Sun-Stein (unser
Datengenerator-Kern) ist von den Literatur-Geraden in 48 % der Läufe nicht ergodisch** (passt zur
Heuristik-Init im Generator). Robust im *Endergebnis*: die GN-vorkonditionierten Verfahren (TSVEC,
Fourier-GN) und Sinkhorn (globaler Transport).

**Nuance (wichtig):** die informierte `tsp`-Init ist für GN/TSVEC NICHT die beste — bei GN auf 5/8
Zielen sogar die schlechteste (aber nur ≤ 15 % schlechter): eine zielbewusst *aussehende* Init kann
in einem flachen lokalen Minimum (kurze Tour) liegen. Ein guter Warmstart muss *für den Solver* gut
sein → Argument für einen Prior, der aus konvergierten Solver-Bahnen gelernt ist.

**W2 (ferne Mode, Init `near_line`).** Kernel, MMD und Sun-Stein verlieren die ferne Mode ab Abstand
0.3 in 70–100 % der Läufe (ab 0.45: 80–100 %); alle anderen Optimierer nie. Genau die Behauptung aus
Li et al./Ayvali — gilt für lokale Metriken (Kernel, MMD) und den Stein-Score, nicht für die
Fourier-Metrik (global über niedrige Moden) und nicht für Sinkhorn.

**W3 (Kosten bis ε = Untergrenze + 0.1).** Erreicht / Median-Its. (extrem vs. informiert):
Fourier-Adam 46 % / 800 vs. 100 % / 150; SVGD 70 % / 650 vs. 100 % / 150; CE 45 % / 1000 vs.
100 % / 75; Sun-Stein 44 % / 650 vs. 88 % / 75; Kernel 0 % vs. 78 % / 150. Auch die robusten
Verfahren zahlen: TSVEC 50 vs. 20 Its., GN 15 vs. 5, Sinkhorn 150 vs. 100 → **die Init bestimmt die
Iterationszahl, auch wo sie das Endergebnis nicht bestimmt.** Skalierung: Zeit/Iteration fast
unabhängig von K (5–24), nxi und Partikelzahl (GPU-gebunden); K = 5 und nxi = 12 deutlich schlechter.

**W4 (Replanning).** Bei kleinem Budget (10 Its.) ist der Kaltstart viel schlechter (Hellinger
0.51–0.79 vs. warm 0.20–0.52; Ausnahme Fourier-GN, nach 10 Its. schon fast konvergiert: 0.24–0.30);
nach 1000 Its. gleichen sich fast alle an. Abrupte neue Mode:
**Sun-Stein verpasst sie in 97 % (kalt) bzw. 100 % (warm) der Läufe, mit `tsp`-Init in 0 %**; Kernel
warm 47 %, MMD warm 40 %. Der vorherige Plan ist also bei abrupten Belief-Änderungen eine schlechte
Init (bleibt im alten Minimum), bei gradueller Drift eine gute.

**W5 (Glattheit).** Pareto-Front Hellinger vs. Ruck wie erwartet (GN: Ruck-RMS 30 000 → 1 200 kostet
Hellinger 0.22 → 0.31). **Die Hypothese "mehr Glattheit → mehr Init-Abhängigkeit" wird NICHT klar
gestützt:** schlechteste/beste Init steigt nur leicht bei SVGD (1.06 → 1.22) und GN (1.09 → 1.26),
bleibt bei TSVEC ~1.2 und fällt bei Kernel (1.45 → 1.07–1.21). (Die Teacher-Studie fand den Anstieg
im Fourier-Fehler mit milden Sehnen-Inits: 2.3× → 2.9×.)

**W6 (Hyperparameter).** Rettet eine Einstellung die `point`-Init? CE mit breitem σ0 = 0.3: ja
(0.19, besser als Default-`tsp` 0.26 → Sampling mit großer Exploration umgeht das Init-Problem, auf
Kosten der Iterationen); Fourier-Adam/SVGD mit lr 8e-3: teilweise (0.24/0.21); **Kernel (beste
Einstellung 0.60 vs. `tsp` 0.24) und MMD (0.39 vs. 0.24): nein.** TSVEC und Sinkhorn brauchen keine
Rettung (Spannweite über alle Einstellungen bei `line_sun` ≤ 0.03; GN wurde in W6 nicht variiert).

**W7 (Symmetrie, SMC/HEDAC).** Start exakt im Symmetriezentrum: beide stehen zu **100 % still**
(verpasst 87.5 % der Moden, Hellinger 0.84); eine Störung von 1e-6 genügt zum Entkommen. SMC auf der
Spiegelachse bleibt bis Pfadlänge 1 **exakt auf der Achse** (alle 4 Ziele), auf quad4 verpasst es bis
Pfadlänge 2 alle 4 Moden, bei 4 noch die Hälfte; danach schaukelt sich die numerische Asymmetrie auf.
HEDAC verlässt die Achse sofort.

**W8 (endlicher Horizont, gleiche Pfadlänge).** Hellinger optimiert 0.25 (GN/TSVEC) vs. SMC 0.45 /
HEDAC 0.41; Fourier-Fehler 0.07–0.10 vs. 3.1–3.4 (×30–45). Ruck: HEDAC 2.0–3.7× höher als optimiert;
**SMC nicht unglatter** (5 000–7 500 vs. 4 250–8 600) → "unglatter" gilt nur für HEDAC.

**Fazit für die Arbeit:** (1) Feedback-Regler sind bei endlichem Horizont deutlich schlechter und
symmetrieanfällig → Optimierung nötig. (2) Für die meisten Optimierer (6/9) bestimmt die Init das
Ergebnis (η² 0.73–0.95), lokale Metriken verpassen entfernte Moden systematisch. (3) Die
GN-vorkonditionierten Solver (TSVEC) sind im Endergebnis robust, zahlen aber in Iterationen
(2.5–3× mehr) — und genau Iterationen sind im Replanning knapp (W4). (4) Der vorherige Plan ist bei
abrupten Belief-Änderungen keine verlässliche Init. → Ein schneller, zielkonditionierter Warmstart
lohnt sich vor allem über die Konvergenzkosten und die Robustheit bei Belief-Sprüngen; für TSVEC
nicht über das Endergebnis bei vollem Budget.

## 4. Vorläufige Signale (überholt durch 4a; Mini-Lauf lokal, CPU, nur 100 Its., 3 Seeds, nur sun_gmm3)
- Median-Hellinger `point` vs. `tsp`: Fourier-Adam 0.85 vs. 0.35, Kernel 0.97 vs. 0.33, Sun-Stein
  0.62 vs. 0.32, CE 0.53 vs. 0.33; Fourier-GN 0.23 vs. 0.24, TSVEC 0.26 vs. 0.26.
- Galerie zeigt: Kernel-Ergodik und Fourier-Adam bleiben von `point` aus in der Ecke (lokaler
  Gradient sieht die entfernte Dichte nicht).
- Nuance, die die Vollstudie klären muss: die Gauss-Newton-Verfahren (GN, TSVEC) wirken auf diesem
  einfachen Ziel robust. Zu prüfen auf Holdout-Formen, mit Glattheit (W5), im Replanning (W4) und
  über die Konvergenzkosten (W3); der alte Init-Vergleich zeigt bei TSVEC schwere Ausreißer.
- W8 (sun_gmm3): SMC bei Pfadlänge 4 Fourier-Fehler 1.5 (Hellinger 0.38) vs. GN ~0.04–0.1 (0.23).
- W7: SMC auf der Spiegelachse von quad4 bleibt bis Pfadlänge 1 exakt auf der Achse (6e-11) und
  verpasst alle 4 Moden; SMC/HEDAC im Symmetriezentrum bewegen sich gar nicht (Test).

### Timing-Test (Job 253227, debug, RTX 3090 gn01, 2026-12-01): echte 1000 Its., 10 Seeds, sun_gmm3
Tests 11/11, Smoke 17/17 und Timing-Lauf ok; nur der Analyse-Schritt scheiterte (**kein pandas im
Cluster-Env `thesis`** → Analyse lokal, Skript angepasst). JAX ist auf dem Cluster **CPU-only**
(Sun-Stein rechnet dort auf der CPU, Hinweis für W3). Median-Hellinger `line_sun` → `point`
(Anteil nicht ergodisch von `point`): Kernel 0.31 → 0.82 (100 %), MMD 0.28 → 0.63 (100 %),
Fourier-Adam 0.26 → 0.36 (90 %), SVGD 0.27 → 0.32 (40 %), CE 0.26 → 0.29 (20 %), Sun-Stein
0.24 → 0.25 (Fourier-Fehler aber 0.36 → 1.60); robust: Fourier-GN 0.23/0.25, TSVEC 0.24/0.25,
Sun-Sinkhorn 0.17/0.17. Lesart: dieselbe Fourier-Metrik ist mit Adam init-abhängig, mit
Gauss-Newton nicht → es liegt auch am Optimierer; lokale Metriken (Kernel, MMD, Stein-Score) sehen
entfernte Dichte nicht, Sinkhorn (globaler Transport) schon. Nur ein einfaches Ziel → Vollstudie.

## 5. Rechenaufwand (gemessen, Timing-Test)
W1-Task (10 Seeds × 1000 Its.): TSVEC 24 s, SVGD 22 s, Sun-Sinkhorn 40 s, Sun-Stein 15 s, die fünf
übrigen 1.4–6 s → W1 ≈ 2.8 GPU-h, W2–W8 ≈ 3.4 GPU-h, **gesamt ≈ 6 h auf einer GPU**. Drei Worker
(`tsvec` | `sun` | `rest`) wären je ~2 h.

## 6. Nächste Schritte (Freigabe nötig)
1. ~~rsync `solver_init_study/` + `teacher_study/pipeline.py` zum Cluster~~ (erledigt, in Sync).
2. ~~Timing-Test~~ (erledigt, Job 253227).
3. Hauptlauf, Vorschlag: EIN Job mit allen Solvern (~6 h, gleiche GPU für alle → W3-Zeiten fair):
   `WORKER=all SOLVERS=fourier_gd,fourier_gn,kernel_erg,mmd,ce,svgd,tsvec,sun_stein,sun_sinkhorn,smc,hedac MAX_MIN=570 sbatch -t 10:00:00 run_job_solver_init_study.bash`
   Alternative: drei Worker (aus `~/Master_thesis/thesis_architecture/solver_init_study`):
   `WORKER=tsvec SOLVERS=tsvec sbatch run_job_solver_init_study.bash`
   `WORKER=sun SOLVERS=sun_stein,sun_sinkhorn sbatch run_job_solver_init_study.bash`
   `WORKER=rest SOLVERS=svgd,fourier_gd,fourier_gn,kernel_erg,mmd,ce,smc,hedac sbatch run_job_solver_init_study.bash`
4. Ergebnisse holen, `python -m solver_init_study.analyze_study --tag main` (oder als CPU-Job),
   Befunde in Abschnitt 4 ersetzen, ggf. Bericht/Artefakt.

## 7. Befehle lokal
```
cd thesis_architecture
python -m solver_init_study.test_solver_init_study
python -m solver_init_study.run_study --smoke
python -m solver_init_study.run_study --list
python -m solver_init_study.analyze_study --tag mini      # Mini-Ergebnisse liegen in results/mini
```
