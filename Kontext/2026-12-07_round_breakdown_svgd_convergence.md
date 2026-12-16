# Kontext: Rangtabelle pro Replanning-Zyklus + SVGD-Iterationen bis Konvergenz (Session 2026-12-07)

Auftrag Philipp: die große Ranking-/Ergebnistabelle der Active-Sensing-Benchmarks pro Zyklus (planen -> abfahren ->
neu planen) mit allen Metriken aufschlüsseln, Pfadlänge als Metrik, und bei SVGD-Methoden die Iterationen bis zur
Konvergenz der Ergodizität gegen die Zielverteilung. Vorhandene Ergebnisse nutzen, nur ein Auswertungsjob.

## Umfang
Die fünf Benchmarks mit der großen Tabelle (alle Active Sensing): `2d` (plots/exploration_comparison_combined),
`2d_obst`, `3d_flat`, `3d_flat_obst`, `stress_active`. Nicht dabei: showcase25_L40 / stress_L40 (known target) und
die 3D-Figuren (am Cluster fertig gerechnet 2026-12-02/03, aber noch nicht gemergt, keine Tabelle).

## Neu (alles additiv, kein bestehender Code geändert)
- `plot_round_breakdown.py` (lokal, ohne torch): pro Benchmark `<table_dir>/per_cycle/` mit `cycle_table.csv` (alle
  Metriken je Zyklus: Mittel, Median, 95 %-KI über Formen, mittlerer Rang), `cycle_ranking.csv` (große Tabelle je
  Zyklus), `scorecard_<kernel>_cycle<r>.png` (Spaltengruppen Zustand nach Zyklus | Planen | Abfahren),
  `cycle_overview.png`, nach dem Job zusätzlich `replay_check.csv`. Zyklus 5 reproduziert ranking.csv exakt (geprüft, Diff 0,000).
- `replay_round_convergence.py` (Job): spielt jede SVGD-Planungsrunde aus gespeichertem phi/Start/Seed nach
  (Kandidaten + gleiche SVGD, Zustände aufgezeichnet), Trace e(t) des gefahrenen Kandidaten und des Schwarm-Minimums.
  2D unet630/dit630/linadam: Ziel-DB existiert nicht mehr -> Missionsmodus (ganze Mission neu, gleiche Seeds).
  Ausgabe `results/round_convergence/<benchmark>/<methode>.db`.
- `round_convergence_stats.py`: Konvergenzmaße. Hauptzahl `it_rel10` = erste Iteration innerhalb 10 % des Plateaus
  (Plateau = Median der letzten 10 % des Budgets); dazu it_rel5, it90/it95 (Anteil der Gesamtänderung), settle10, jitter, drop2nd.
- `run_job_round_convergence.bash`: Job-Array 0-34 (Benchmark x SVGD-Methode), -C rtx, Requeue, fortsetzbar pro Mission.

## Befunde aus den Smoke-Tests (lokal, CPU)
- TSVEC-SVGD setzt sich nicht auf einen Wert: nach schnellem Abfall Schwankung um ein Plateau (+-5-30 %). Deshalb
  Plateau-Definitionen statt "innerhalb 1 % des Endwerts" (das lieferte fast immer ~500).
- Replay: Init der Strahl-Methoden exakt (E_init_best 4 Stellen), 3D-TSVEC-Endwert ebenfalls fast exakt; 2D-Endwert
  weicht ab (empfindliche Spätphase, CPU vs. GPU, float16-phi). Netze: Init lokal nur nahe (CPU- statt CUDA-RNG), am Cluster prüfen (`replay_check.csv`).
- Größenordnung (je 1 Mission): lintsvec 2D+Hind. it_rel10 ~100-450; 3D+Hind. 14-430; selfsup 3D ~300-450 (it90 ~15);
  linadam 2D ~420 (Adam-SVGD konvergiert in 500 It. kaum, wie bekannt).

## Status (2026-12-08)
Job 261329 (scavenger, 35 Tasks) komplett COMPLETED, `results/round_convergence/` gepullt (35 DBs, 293 MB),
`plot_round_breakdown.py` für alle 5 Pipelines neu gelaufen. Zyklus 5 reproduziert `ranking.csv` exakt (Diff 0.000).
- Replay-Check: Strahl-Inits überall exakt; Netz-Inits am Cluster 67-97 % bit-exakt; 3D-Endwerte ~exakt (Ratio 0.99-1.0);
  2D-Endwerte ±10-30 % (chaotische TSVEC-Spätphase). 2D unet630/dit630/linadam = neu gefahrene Missionen (gleiche Seeds,
  Runden >=1 andere Messungen), also Stichprobe derselben Verteilung, nicht dieselben Läufe.
- Iterationen bis Plateau (Median it_rel10, Budget 500): Netze 2D+Hind. 21-107, Stress 44-241, 2D 160-345, 3D dit630 81/175;
  Strahlen lintsvec 147-411, linadam 405-427 (54-82 % der Runden >=400, also budgetbegrenzt).
  E_init/E_plateau: Netze ~1.4-7, Strahlen ~10-80, selfsup 3D ~36-100 (schneller Einbruch, it90 ~15, aber lange Drift).
- 2D (ohne Hind.)/Stress: Netz-Iterationen steigen über die Zyklen (Zyklus 1 ~10-50 -> Zyklus 5 ~200-320).
- Rangverlauf: lawn/gpgoal stark früh, fallen ab; SVGD-Methoden und tsp_fill/smc/tsp holen über die Zyklen auf.

## Erweiterte Gesamtmatrix (2026-12-09)
`plot_round_breakdown.py` schreibt zusätzlich in jedes `<table_dir>/summary/` (Original 01_rank_scorecard.png /
ranking.csv unverändert): `01b_rank_scorecard_extended.png` (beide Kernel untereinander: die 8 Spalten der großen
Tabelle | Gesamtrang nach Zyklus 1-4 | Planen über alle Zyklen: Init-/Planfehler, SVGD-Iterationen | Fahren: Pfadlänge
gesamt, Glattheit, Revisits) und `ranking_extended.csv`. Interaktive Ansicht (privat, Benchmark/Kernel umschaltbar,
dazu Iterationen und Pfadlänge je Zyklus): https://claude.ai/artifact/UWuaGUmFewKejgsn2YNVqA
