# Kontext: Offline-Analyse des 3D-Explorationsvergleichs (gleiche Strecke), 2026-11-24

Folge von `2026-11-24_exploration_comparison_3d.md`. Auftrag Philipp: "mache die volle 3D-Auswertung"; auf Rueckfrage
gewaehlt: **Analyse der vorhandenen Daten** (kein neuer Missionslauf, kein Cluster). Git-Pull (2 neue Commits) vorher
ohne Konflikte gemergt; die vier grossen DBs liegen in `transfer/2026-11-24_exploration_3d/` (nicht im plots-Ordner).

## Skript
`thesis_architecture/evaluation_full_matrix/analyze_plane3d_equal_distance.py` (~1 min, CPU, liest die zusammengefuehrte DB
`transfer/.../exploration_comparison_3d_flat.db` read-only). Rechnet E vs. GT aus den gespeicherten 3D-Segmenten mit
`plane3d.Ergodic3D` (K=10) neu; Pruefung gegen gespeichertes `E_truth`: max. rel. Abweichung 1,7e-6.
Aufruf: `PYTHONPATH=<repo>/bsplinax-main python analyze_plane3d_equal_distance.py`.
Ausgabe: `plots/exploration_comparison_3d_flat/analysis_equal_distance/` (`equal_distance.png`, `time_vs_quality.png`,
`equal_distance.csv`, `paired_vs_lintsvec.csv`, `curve_E_vs_distance.csv`, `ratio_2d_vs_3d.csv`).

## Ergebnisse (E vs. GT, Mittel ueber Runs; kleiner = besser)
Fahrstrecken ueber 5 Runden: selfsup ~19-20, Netze 22-31, Baselines ~25 Ebenen-Einheiten. Gleiche Strecke = jeder Pfad auf
die kuerzeste Strecke der verglichenen Methoden je Form/Variante/Kernel gekappt.
- Ohne selfsup (L ~ 22-24), gepaarter Bootstrap ueber Formen gegen lintsvec bei gleicher Strecke:
  - RBF: nooffset200 signifikant **besser** (-0,41); dit630, linadam, tsp_fill, gpgoal nicht signifikant; unet630 (+0,40)
    und dits_old (+0,38) signifikant schlechter.
  - AK: dit630 (+0,21), unet630 (+0,66), dits_old (+0,55) signifikant schlechter; nooffset200, linadam, tsp_fill, gpgoal n.s.
  - lawn, linray, rw sind in beiden Faellen klar schlechter.
- Gleiche Strecke macht die Netze relativ **schlechter** als der Volllauf (dort war kein Netz signifikant besser, unet630/dits_old
  mit AK schlechter): in 3D fahren unet630/dit630/dits_old im Mittel *laenger* als lintsvec (25-27 vs. 23,5-25,6), profitieren
  im Volllauf also von der Mehrstrecke; bei gleicher Strecke liegen sie eher hinter lintsvec (anders als in 2D, wo lintsvec
  laenger faehrt). Einzige Ausnahme: nooffset200 (faehrt kuerzer; RBF besser, AK gleichauf).
- selfsup bei gleicher Strecke mit allen Methoden (L ~ 19-20): E = 5,05 (RBF) / 3,32 (AK), also auf Augenhoehe mit
  lintsvec (5,64 / 3,34) -- sein schlechter Volllauf-Rang kommt von der kuerzeren Strecke.
- gpgoal bleibt das niedrigste E (3,88 RBF / 2,52 AK ohne selfsup), aber nicht signifikant besser als lintsvec (breite CIs).
- Verhaeltnis zu lintsvec 2D vs. 3D (`ratio_2d_vs_3d.csv`): Methoden liegen nahe der Diagonale -> Rangfolge ist 2D/3D konsistent.
- Zeit/Qualitaet: Netze 2-6 s je Runde (AK inkl. Belief-Fit), lintsvec 1,0 s / 2,4 s, tsp_fill 0,2 s / 1,3 s bei vergleichbarem E.

## Hinweise
- E bei gleicher Strecke kappt per Punktindex nach Bogenlaenge (gespeicherte Punkte ~ gleichmaessig in der Bogenlaenge); E ist
  ein Zeitmittel der Basisfunktionen, die Punktdichte je Methode geht wie im Benchmark selbst ein.
- Die 3D-E-Werte sind nicht mit 2D vergleichbar (andere Metrik), nur Verhaeltnisse.
- Nicht gemacht (offen, wie im Hauptkontext): `tsp` ohne Fuellen, Ebenen `tilted`/`diagonal` als Benchmark.
