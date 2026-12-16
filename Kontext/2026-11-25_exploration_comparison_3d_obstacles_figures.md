# Kontext: 3D-Explorationsvergleich mit Hindernissen (Ebene) und auf 3D-Figuren (Sessions 2026-11-24/25)

Fortsetzung von `2026-11-24_exploration_comparison_3d.md` (Ebene ohne Hindernisse, fertig). Zwei neue Teile:
(A) dieselbe Ebenen-Pipeline MIT Hindernissen (Muster wie 2D+Hindernis, `2026-11-17_obstacle_benchmark.md`), Cluster-Jobs laufen;
(B) zwei weitere Tests (ohne / mit 6 Hindernissen) auf beliebigen 3D-Figuren statt auf der Ebene, vorbereitet, NICHT gerechnet.
Alles opt-in; ohne die neuen Flags laufen die alten Pipelines unveraendert.

## A. Ebene + Hindernisse (`run_exploration_comparison_3d.py --obstacles dice6`)
- **Hindernisse:** 6 Kugeln, Zentren in der Ebene an den Chart-Positionen des 2D-dice6-Musters, Radius 0,08 + 0,01 Abstand
  (Ebenen-Einheiten). Schnitt mit der Ebene = dieselben 6 Kreise wie in 2D. `plane_obstacles.py` (Chart-Geometrie, ohne 2D/3D-
  Projektimporte wegen Namenskollision `obstacles`), Kugeln fuer die Netz-Fuehrung in `mission_plane3d.world_obstacles`.
- **Vermeidung je Methode (wie 2D):** Netze: Abstossung in der Flow-Integration (Gewicht 20, ab t=0,3) + Polish; selfsup: Polish danach;
  TSVEC/Adam-SVGD: Hinge-Term (Gewicht 1000, `plane3d.TsvecSvgd3D(obstacles=, w_obstacle=)`, analytischer Jacobi, FD-getestet);
  danach bester kollisionsfreier Kandidat, Clearance-Schritt (Gauss-Newton im Chart), Kreisbogen-Umweg als Rueckfall;
  rw (Schritt neu gezogen), lawn/gpgoal/tsp (Umwege entlang des Kreises), linray/lintsvec/linadam (Billard-Strahlen), tsp nur freie Maxima.
  Zieldichte ist in den Hindernissen 0.
- **Extra-Spalten:** obs_pen_max, obs_in_frac, seg_obs_pen_max, seg_obs_len_in_frac, obs_viol_ref, obs_fallback, E_truth_free, swept06_free,
  plus `obstacle_summary.csv`; Pruefung `check_obstacle_runs_3d.py` (3D-Weltkoordinaten, Exit 1 bei Kollision).
- **Tests:** `test_plane_obstacles.py` (7). Lokaler CPU-Smoke und Cluster-Testjob **234610** (debug, 12 min, 1 Form x 1 Variante, 13 Methoden x 2 Kernel):
  alle 26 Laeufe kollisionsfrei, kein Umweg-Rueckfall noetig, Abweichung von der Ebene 0.
  Zeiten s/Mission (RBF/AK): unet630 36/40, dit630 31/35, nooffset200 24/32, dits_old 20/28, lintsvec 6/13, selfsup 6/13, linadam 6/12, rw 5/20, gpgoal/lawn/linray/tsp ~0,4/7.
- **Volle Jobs (eingereicht 2026-11-25, laufen auf je 1 GPU, je ~5-6 h):** 234639 (TAG a: unet630,dits_old), 234640 (b: dit630,selfsup,lintsvec),
  234641 (c: nooffset200,linadam,rw,lawn,gpgoal,linray,tsp_fill). 25 Formen x 7 Varianten x 2 Kernel, walk_len 5,2. Ordner auf dem Cluster:
  `plots/exploration_comparison_3d_flat_obstacles_dice6_r0.08_<TAG>/`. Danach lokal zusammenfuehren:
  `python run_exploration_comparison_3d.py --plane flat --obstacles dice6 --merge_from <jeder Job-DB>`, dann DB auf den Cluster und
  `run_job_exploration_comparison_3d_obstacles_replot.bash` (CPU) fuer Abbildungen + Tabellen + Kollisionspruefung.
- Offen: kleiner Zusatzjob (2 Formen A,rand_gmm_10; TAG quick; debug-QOS) wurde vorgeschlagen, ist aber WARTEND auf Bestaetigung;
  solange die 3 grossen Jobs laufen (3-GPU-Limit) startet er nur mit `--qos=scavenger`.

## B. 3D-Figuren statt Ebene (`run_exploration_comparison_3d_figures.py`, `--obstacles fps6`)
- **Figuren:** 25 Eintraege des Heldout-Splits `val_beides` (12 neue Flaechen x neue Formen: Halbkugel, Kapsel, Hantel, Bogen, Fass/Kreuz-Superquadriken,
  Organismen, Ziffern, Worte), 2 Formen je Flaeche + 1 (`figures_cache3d.select_entries`, deterministisch). Gebaut mit `prepare_figures3d.py`
  (braucht die 1,4-GB-DB nur fuer die 2D-Dichte-Definition) und als kleine `.npz` in `figures_cache/` (3,7 MB, im Git, per rsync auf dem Cluster).
  Eine Figur = Form, per Blickrichtung wie ein Projektor auf ein Mesh projiziert; nur die beleuchtete Seite hat Dichte und ist befahrbar.
- **Auf der Figur (`mission_surface3d.py`):** Belief = GP (RBF/AK, `belief3d`) auf den 8000 Flaechenpunkten; Messung = Pfadpunkte + 4er-Ring im Tangentialraum,
  Rauschen 0,05, max. 64; Ziel = Debt-UCB auf den beleuchteten Punkten; Partikelwolke auf der Flaeche (`surfaces.particles_from_projection`, Cutoff 0,2);
  Netze mit Flaechen-Kraft (SDF/Tangenten-Energie bezogen auf den naechsten beleuchteten Flaechenpunkt, w_surface 50, w_align 1, force_weight 20);
  SVGD (`surface_solver3d.py`, erbt `TsvecSvgd3D`): Anbindungsresiduum an den naechsten beleuchteten Punkt (Jacobi = Normale), kein Randterm;
  Gewinner = niedrigster 3D-Ergodikfehler, `surface3d.snap_plan` auf die beleuchtete Flaeche, mit Hindernissen Repulsion + Freiraum-Projektion.
  Laengen in Ebenen-Einheiten (Welt/0,72); Ergodikfehler (3D-Wuerfelmetrik auf den beleuchteten Punkten) nicht mit 2D oder der Ebene vergleichbar.
- **Baselines auf der Flaeche:** rw (Tangentialschritte, projiziert), lawn (Bahnen in der Bildebene des Projektors, auf die Flaeche gehoben),
  gpgoal (Geraden zu Zielen aus dem GP, projiziert), linray (geodaetenaehnliche Strahlen, reflektieren am Rand der beleuchteten Flaeche/an Hindernissen),
  tsp/tsp_fill (Maxima des GP, 3D-TSP, Wege projiziert), lintsvec/linadam (Strahlen + SVGD). Spruenge ueber Luecken der beleuchteten Flaeche
  (z. B. C-foermiger Bogen) werden durch den kuerzesten Weg auf dem Flaechengraphen (Dijkstra) ersetzt (`FigureWorld.connect_jumps`).
- **Hindernisse (`figure_obstacles3d.py`):** 6 Kugeln (Radius 0,08 + 0,01 Abstand, Ebenen-Einheiten), Zentren auf der beleuchteten Flaeche per
  Farthest-Point-Sampling im Inneren (Start als Referenz, min. Abstand 3 R_eff, Zentrum >= ~1,45-1,8 R_eff vom Rand der beleuchteten Flaeche), pro Figur fest.
  **Auf schmalen Figuren passen weniger als 6** (25 Figuren: 133 von 150 Kugeln; z. B. Fass 2, Wort VITA 3, Bogen 4, Wort IAS 5) - bewusst, damit keine Kugel
  die Figur versperrt. Vermeidung: Netze Fuehrung + Snap-Repulsion, SVGD Hinge (3D-Kugeln), Baselines Projektion auf die freie Flaeche + Umwege auf dem
  Kugelrand (Grosskreisbogen, `FigureWorld.route_around`), letzter Rueckfall `guarantee_clear_surface` (Ring knapp ueber der Flaeche, wenn auf der Flaeche kein Weg existiert).
- **Ausgabe:** `plots/exploration_comparison_3d_figures[_obstacles_fps6_r0.08][_TAG]/` (Abbildungen in der Bildebene des Projektors + 3D-Ansicht,
  Tabellen wie bei der Ebene, `obstacle_summary.csv`); Pruefung `check_obstacle_runs_3d_figures.py` (Kollision in 3D-Weltkoordinaten + max. Abstand zur Flaeche).
  Spalte `plane_dev_max` = Abstand des gewaehlten SVGD-Kandidaten von der Flaeche vor dem Snap (Name behalten, damit die Auswertung unveraendert laeuft).
- **Tests:** `test_surface3d.py` (5, synthetische Halbkugel): Platzierung, Jacobi (FD), Quellen auf der Flaeche/ohne Kollision/im Budget, Guarantee, Mission mit/ohne Hindernisse.
  Lokaler CPU-Smoke (8 Figuren x 8 Methoden, mit Hindernissen): keine Kollision; unet630 auf dem Bogen: keine Kollision, max. Abweichung von der Flaeche 0,008.
- **Jobs (vorbereitet, auf den Cluster gepusht, NICHT eingereicht):** `run_job_exploration_comparison_3d_figures_test.bash` (debug, 1 Figur x 1 Variante, alle Methoden/Kernel;
  `OBST=fps6` fuer den Hindernis-Test), `run_job_exploration_comparison_3d_figures.bash` (Hauptjob je Methodengruppe, Env METHODS/TAG/OBST/N_FIGURES/N_VARIANTS, Gruppen a/b/c wie bei der Ebene),
  `run_job_exploration_comparison_3d_figures_replot.bash` (CPU). Zusaetzlich auf den Cluster gepusht: `exploration_3d/surface3d.py`, `mission_plane3d.py` (nur `plane=None` fuer `NetPlanner3D`).
- **Risiken / offene Punkte:**
  - Auf dem Cluster ist `trimesh` im Env `thesis` unbestaetigt (wird von `LitSurface`/`figures_cache3d` gebraucht; `rtree` wird NICHT gebraucht). Der Testjob zeigt es sofort.
  - Zeit pro Mission auf Figuren unbekannt (Naechster-Nachbar-Suche, `snap_plan` auf der CPU, Dijkstra); erst der Testjob liefert Zahlen fuer die Hochrechnung.
  - Bei Figuren mit getrennten beleuchteten Teilen (Buchstaben/Worte) bleibt ein Sprung ueber die Luecke bestehen (kein Weg auf dem Graphen); `max off-surf` in `check_obstacle_runs_3d_figures.py` zeigt es.
  - A und greek_upper_0 (Ebene) bzw. mehrfach dieselbe Flaeche (Figuren) teilen Geometrie bzw. Dichte; kein Fehler.

## Reihenfolge, wenn alles laeuft
1. Ebene+Hindernisse: Jobs 234639-41 abwarten, mergen, Replot, Kollisionspruefung.
2. Figuren: Testjob (ohne und mit Hindernissen) -> Zeiten pruefen -> je Test 3 Hauptjobs (a/b/c) -> mergen -> Replot.
3. Cluster: nur per `sbatch`, vor jedem Kommando Befehl zeigen und bestaetigen lassen.
