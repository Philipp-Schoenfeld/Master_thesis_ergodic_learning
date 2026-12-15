# Kontext: SVGD-Kräfte während der CFM-Inferenz, Vergleich bei bekanntem Ziel (Session 2026-12-08)

Auftrag Philipp: Ergodik-/SVGD-Optimierung schon während des Flow-Matching-Samplings, Rechenzeitvergleich,
Evaluationspipeline "erstmal mit der Ground Truth" (= bekanntes Ziel, `--condition ground_truth`, eigenes Setting,
nicht der Active-Sensing-Benchmark), alle Vergleichskandidaten der letzten Wochen in der Metrik-Matrix mit Rangliste
(auch die Varianten ohne SVGD während der Inferenz), Konvergenzdiagramme der Ergodizität über SVGD-Iterationen
(lineare Init, Netz mit / ohne SVGD während der Inferenz). Nur die neuen Varianten neu rechnen, alles andere aus den
vorhandenen DBs.

## Methode (`svgd_inference.py`, opt-in, Methoden `unet630_isvgd`, `dit630_isvgd`)
- Gleicher Sampler wie `CfmPlanner` (gleiche randn-Reihenfolge, CFG 2.0, 100 Euler-Schritte, Start-Inpainting, Start am
  Ende gepinnt). Ab Flusszeit `t_start` pro Euler-Schritt: Endpunkt-Prognose x1_hat = x + (1-t) v (lineare CFM-Bahn),
  `n_svgd` TSVEC-SVGD-Schritte darauf (`TsvecSvgd.step`, Schwarm = alle Kandidaten, Kernel über Kandidaten, Ziel =
  K=10-Fourier-Koeffizienten der bekannten Dichte), delta = P - x1_hat.
- Standard `velocity`: x <- x + dt (v + w s^2 / tau * delta), s = (t - t_start)/(1 - t_start) (rampt die Kraft ein,
  am Ende volle SVGD-Schrittweite). Alternative `anchor` (Endpunkt verschieben, Zustand neu verankern) machte im
  ersten lokalen Test die Netzprognosen schlechter (Median E 0.43 -> 0.90), bleibt nur als Option.
- Ohne bekanntes Ziel (`target_k=None`), `n_svgd=0` oder `w=0` exakt der normale Planer (Test: bit-identisch).
- Anbindung: `sample_annealed_mission.run_mission` übergibt `target_k`, wenn der Planer `wants_target` hat;
  `run_exploration_comparison.py`, `run_stress_test.py`, `plot_exploration_summary.py`,
  `sample_annealed_mission_overview.py` kennen die zwei neuen Methoden (Standard-Methodenlisten unverändert).

## Kalibrierung (`calibrate_svgd_inference.py`, lokal CPU, unet630)
Val-Formen, die in keinem GT-Benchmark vorkommen: A, korean_5, rand_gmm_10, rand_ana_poly_10 (greek_upper_0 ist als
Dichte identisch mit A und fiel deshalb heraus), 2 Seeds, 4 Kandidaten. Gitter: velocity t_start {0.3, 0.6} x
w {1, 3, 10} (w=30 nach dem ersten Durchlauf gestrichen: Rohsamples 2-4x schlechter), anchor (0.9, 1).
Ergebnis (geometrisches Mittel des gepaarten Verhältnisses zu "ohne Kraft", < 1 = besser; 8 Läufe je Konfiguration):

| Konfiguration | roh best | roh median | nach 25 TSVEC best | nach 25 TSVEC median | schlechtester Lauf (best, nach 25) |
|---|---|---|---|---|---|
| velocity t0.3 w1 | 0.94 | 0.91 | 0.94 | 1.04 | 1.18 |
| **velocity t0.3 w3 (Standard)** | 0.86 | 0.74 | 0.86 | 1.00 | 1.00 |
| velocity t0.3 w10 | 1.24 | 1.59 | 1.30 | 1.54 | 3.81 |
| velocity t0.6 w1 | 0.95 | 0.93 | 0.97 | 1.00 | 1.00 |
| velocity t0.6 w3 | 0.83 | 0.81 | 0.91 | 1.04 | 1.00 |
| velocity t0.6 w10 | 0.56 | 0.52 | 0.87 | 0.98 | 1.04 |
| anchor t0.9 w1 | 0.55 | 0.49 | 0.82 | 0.99 | 0.96 |

Standard jetzt `t_start=0.3`, `w=3` (einzige velocity-Konfiguration ohne Verschlechterung nach den 25 TSVEC-Schritten,
beste Rohsamples unter den stabilen). Der Effekt ist klein und die Stichprobe winzig (4 Formen x 2 Seeds):
nach der Nachverfeinerung bleibt höchstens ~10-15 % beim besten Kandidaten, der Median ändert sich kaum. Bei w=10/t0.3
kippt das Verfahren (bis 3.8x schlechter). Die Kraft pro Flussschritt ist w*dt/tau*delta, hängt also von der
Schrittzahl ab: Kalibrierung gilt für die echten 100 Schritte (der Unit-Test mit 20 Schritten nutzt w=1).
`anchor` hat die besten Rohsamples, nach der Verfeinerung aber keinen Vorteil mehr und war im Trace-Test instabil.

## Läufe (Job 262022, `run_job_svgd_inference.bash`, gn05, RTX 3090, 1:52 h, alle 5 Teile COMPLETED)
Nur `unet630_isvgd` / `dit630_isvgd` neu: Showcase 2 x 175 Missionen, Stress 2 x 252 Missionen, 2 x 252 Pläne mit
1000-Iterationen-Trace, Zeitmessung (RTX 3090, 25 Showcase-Formen, n_init 2 und 8), dit630-Kalibrierung (nur Doku).
Alle anderen Kandidaten stammen unverändert aus den vorhandenen GT-DBs (nur unet630/dit630 existieren dort; old500/selfsup
nicht). Lokal `finalize_svgd_inference.bash`: Kopien der Original-DBs + Merge, Originale unberührt.

## Ergebnisse (bekanntes Ziel, Showcase 25 x 7)
- Rangtabelle (15 Methoden): U-Net+iSVGD #1 (mittlerer Rang 3.85), U-Net #2 (3.88), DiT+iSVGD #3 (5.33), DiT #4 (5.39).
  Praktisch gleichauf; Mittelwert Ergodik nach Runde 5 2.17 vs 2.43 (Median 1.30 vs 1.35).
  Mission-Median E_final: U-Net 1.005 -> 0.923, DiT 1.603 -> 1.655 (schlechter).
- Plan (1000 It., 252 Pläne): Fehler direkt nach der Inferenz sinkt U-Net 0.96 -> 0.84, DiT 1.74 -> 1.58 (~10-15 %);
  nach 25 Iterationen gleich (U-Net 0.170 vs 0.173, DiT 0.261 vs 0.273), nach 1000 gleich oder minimal schlechter.
- Zeit: +ca. 0.2 s pro Plan (U-Net n=2 0.57 -> 0.78 s, n=8 1.43 -> 1.62 s; DiT 0.92 -> 1.07 s), 70 SVGD-Schritte;
  eine TSVEC-Iteration kostet 1.7 ms, 0.2 s entsprechen also ~115 normalen Iterationen. Missionsplanung 3.19 -> 4.16 s.
- Fazit: der Vorsprung der Rohausgabe verschwindet nach der Nachverfeinerung, Mehrkosten > Nutzen im jetzigen Aufbau.
Dateien: results/svgd_inference_eval/ (convergence_*.png, mission_cost_quality.png, *.csv),
plots/exploration_comparison_{showcase25,stress}_L40_with_isvgd/extended/summary/.

## Nachtrag 2026-12-09: warum enden die Initialisierungen auf verschiedenen Plateaus?
Analyse der Plan-Traces + Job 268418 (`run_job_solver_variants.bash`, gn04 RTX 3090, 58 min): gleiche Inits und
Seeds, anderer Refiner, opt-in Methoden in `run_stress_test.py` (`lintsvec_b100`, `unet630_b100`, `dit630_b100` =
TSVEC beta 100; `unet630_adam`, `dit630_adam` = Adam-SVGD beta 100), `svgd_batched.BatchedTsvecSvgdTorch(beta=...)`
opt-in (Default 1.0 unverändert). Auswertung `plot_solver_variants.py` -> results/solver_variants/.
- Ursache 1, Temperatur: Missions-/Plan-TSVEC läuft mit beta=1 (kein beta übergeben), Adam mit 100. Bei V ~ 0.3 ist
  exp(-V) fast flach, die Kernel-Abstoßung drückt den Schwarm wieder hoch. Mit beta=100: Wiederanstieg (>20 %) U-Net
  68 % -> 21 %, Plateau geplant U-Net 0.266 -> 0.048, DiT 0.313 -> 0.057, linear 0.535 -> 0.137. Adam: U-Net 0.028,
  DiT 0.031, linear 0.065. U-Net+Adam erreicht das Endniveau von Linear+Adam (1000 It.) im Median nach 109 It.
- Ursache 2, Becken/Topologie: bleibt auch kalt bestehen (islands linear 1.14 vs U-Net 0.25 mit TSVEC beta 100).
- Ursache 3, Zielfunktion: gefahren (Budget 4, konstante Geschwindigkeit) landen alle nach 1000 It. bei ~2.3-2.6
  (U-Net beta1 3.02, beta100 2.40, Adam 2.33; Linear+Adam 2.38). Bei 25 It. (Missionsbudget) ist TSVEC beta=1 gefahren
  am besten (U-Net 2.39 vs 2.56 / 2.73; beta100 gefahren besser nur in 34 % der Pläne, obwohl geplant in 69 %):
  kältere Optimierung nutzt die geplante Zielfunktion (Verweildauer, Länge über Budget) stärker aus.
- Folgerung: Adam/beta100 lohnt nur bei langer Verfeinerung (>= ~100-200 It.); im Missionsregime (25 It.) nicht.
  Der eigentliche Hebel für die Missionen ist die Abweichung zwischen geplanter und gefahrener Zielfunktion.
