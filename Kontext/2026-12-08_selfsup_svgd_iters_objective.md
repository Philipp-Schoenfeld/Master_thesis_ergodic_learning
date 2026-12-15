# Kontext: Selbstüberwachtes Training auf „SVGD-Iterationen bis Konvergenz“ (Session 2026-12-08)

Auftrag Philipp: das Selfsup-Prinzip (U-Net-Generator, Solver als einziger Lehrer) nehmen, aber statt Ergodizität/Energie
die Zahl der SVGD-Iterationen bis zur Konvergenz der Ergodizität fürs Ziel als Reward/Penalty optimieren; Mathematik sauber verpacken.
Frage „gibt es eine Selfsup-Version mit DiT?“ -> **nein**. DiT existiert nur als CFM-Netz (`flow_matching_cond_particles_dit.py`,
startkonditioniert). Ein Selfsup-DiT bräuchte erst eine Energie-Vortrainingsstufe (RL-Signal allein startet aus Zufallsinit nicht).

## Neu (alles additiv, kein bestehender Code geändert)
- `thesis_architecture/svgd_iters_reward.py`: `SwarmTsvec` = S unabhängige TSVEC-SVGD-Schwärme gleichzeitig, ein Schritt ==
  `TsvecSvgd.step` je Schwarm (float64 bis Rundung geprüft), Benchmark-Einstellungen (K=10, 600/15/30, tau 0.1, 128 Punkte,
  Schwarm 8 = n_init). Dazu `hitting_cost`, `plateau_level`, `rloo_advantage`; Mathe im Modul-Docstring.
- `thesis_architecture/flow_matching_runner_particles_svgditers.py`: Runner (Finetuning vom Selfsup-Checkpoint
  `..._10h13min_..._K8_div10_final.pt`), Checkpoints im Selfsup-Format -> per `--selfsup_ckpt` direkt in Benchmarks/Replay nutzbar.
  Namen `checkpoints/selfsup_svgditers_<tag>_D.._N8x4_T500_sig.._d.._k.._ep*.pt`, Log-CSV `results/svgditers/`.
- `thesis_architecture/test_svgd_iters_reward.py` (alle grün lokal, ~15 s).
- `run_job_selfsup_svgditers_test.bash` (debug-QOS, 48 Ziele, 2 Epochen, Timing) und `run_job_selfsup_svgditers.bash`
  (voll, 40 Epochen, TAG=v1, erneutes sbatch setzt fort). Eingereicht als 262001 (Test) bzw. 262025-262027 (voll).

## Mathematik (Kurzfassung)
- Konvergenzniveau je Ziel l_c = (1+delta)·e*_c, e*_c = Plateau (Median letzte 10 %) eines Referenzlaufs des *Ausgangsmodells*
  (= E_plat aus round_convergence_stats) -> tau des Ausgangsmodells = einseitiges it_rel10. Fest während des Trainings.
  Bewusst nicht das eigene Plateau jedes Laufs (`--level_mode plateau` existiert): das belohnt schnelles Einrasten in schlechte Minima.
- Treffzeit tau = min{t: min_i e_t^i <= l_c} (Zensur bei T=500). Weich: zufälliges Niveau l·exp(kappa·U), U ~ trunk. Logistic[-m,m]
  -> tau_kappa = Summe_t Fbar((log ehat_t - log l)/kappa), exakter Early-Stop bei l·e^{-m kappa}. Kosten
  C = tau_kappa/T + lambda_c·log_+(ehat_T/l) (gestufte PAR-artige Zensurstrafe).
- Gradient: Solver als Black Box (500 chaotische GN-Schritte nicht sinnvoll differenzierbar). Gauß-Policy x = G(z,p) + sigma·eps,
  Likelihood-Ratio-Gradient mit RLOO-Baseline über G=4 Schwärme je Ziel; Surrogat-Loss mit sigma^2 skaliert. Optional
  `--kl_weight` (Trust Region zum Ausgangsmodell), `--energy_weight` (alte Selfsup-Energie). Einsatz: Mittelwert (sigma=0).

## Smoke-Tests (lokal, CPU, klein)
Epoche-0-Evaluation reproduziert die Referenz exakt (gepaart: gleiche Schwärme); Abbruch per SIGTERM speichert die letzte fertige
Epoche, Neustart übernimmt Referenzniveaus aus dem Checkpoint; KL/Energie/Visualisierung laufen; Checkpoint lädt in `SelfsupPlanner`.
CPU-Zeit: 32 Schwärme x 8 ~ 90 ms/Iteration -> GPU-Zeit offen (Test-Job).

## Test-Job 262001 (debug, cn04 = RTX 2080 Ti, 48 Train-Ziele, 2 Epochen = 12 Schritte), Logs in `thesis_architecture/cluster_logs_svgditers/`
- Unit-Tests auf dem Cluster grün. Epoche 0 = Referenz (val tau 323,8 = 323,8, zensiert 0) -> gepaarte Auswertung stimmt.
- Zeit: Solver 1,3 s für 32 Schwärme x 500 It. -> volle Epoche (750 Ziele, 94 Schritte) ~3 min, 40 Epochen ~2 h (-t 12 h zu großzügig).
- Ausgangsniveau Selfsup: Iterationen bis Plateau-Band mean 230 / median 300 (train), 324 / 402 (val) -> viel Luft.
- Warnzeichen: nach 12 Schritten val e0/level 5,05 -> 8,58, zensiert 0 -> 0,24, tau 324 -> 343. Plots sehen noch normal aus.
  Deutung: verrauschter PG-Gradient + Adam verschiebt das Netz stärker als das Signal trägt -> für den vollen Lauf Trust Region
  (`--kl_weight`) und/oder kleinere lr / größere Batches erwägen.

## Voller Lauf: drei Konfigurationen parallel (vorbereitet, gepusht)
`run_job_selfsup_svgditers.bash [TAG] [Zusatz-Args]`, -t 4 h; Runner hängt lr/Batch an den Namen, wenn vom Default
abweichend (`_lr3e-06`, `_B16`). Geplant, alle mit TAG v1:
1. Basis (lr 1e-5, ohne Bremse) -> `svgditers_v1_D384_N8x4_T500_sig0.02_d0.1_k0.05`
2. `--kl_weight 1` -> `..._kl1`
3. `--kl_weight 1 --lr 3e-6 --mini_batch 16` (mit `-C vram24gb`, 512 Generator-Samples pro Schritt) -> `..._kl1_lr3e-06_B16`
Bewertung: val tau unter 324 (mean) / 402 (median), Zensuranteil ~0, e0/level stabil.

## Offene Punkte
- Startpunkt: Benchmarks pinnen den Start; der Selfsup-Generator kennt ihn nicht -> Training ohne Start-Pin (wie bisheriges Selfsup).
- Nur 2D (3D-Selfsup/Ebene-Solver nicht portiert).
- Wirkung im Benchmark messen: `replay_round_convergence.py`/Active-Sensing-Runner mit `--selfsup_ckpt <final.pt>`.

## Ergebnis der drei Läufe (262025-262027, je 40 Epochen)
val tau (mean, letzte 5 Epochen) gegen 324 in Epoche 0: Basis 393 (zensiert 0 -> 0,42, e0/level 5 -> ~1300, Netz driftet aus
dem Gebiet), kl1 324, slow 331 (beide e0/level ~5,05, Trainingskosten flach 0,75). -> **Kein Lauf lernt.**

## Diagnose (Job 268417, `diagnose_svgditers.py` + `analyze_svgditers_diagnosis.py`)
64 Ziele (25 val + 39 train), RTX A5000, 8,7 min. Rohdaten/Abbildungen/Tabellen: `thesis_architecture/results/svgditers_diagnosis/`
(`summary.md`, `figures/f1..f9`). Kernbefunde:

1. **Schwarm-Entfaltung statt Konvergenz.** Die 8 Kandidaten des Netzes liegen fast aufeinander (RMS-Abstand 0,043; Kern
   exp(-d^2/0,05) -> k ~ 0,96). Swarm-min-Fehler / Referenzplateau (Median): 2,69 (t=0) -> 1,44 (t=20) -> **wieder 2,0 (t=100-200)**
   -> 0,98 (t=500). Die Repulsion schiebt die Kandidaten erst auseinander, dann folgt ein langsamer Abstieg. Gegenprobe:
   der beste Netz-Kandidat **allein** (N=1, keine Repulsion) erreicht das Referenzplateau nach ~20 It. und endet bei 0,33x;
   tau-Median 17 statt 387. Diverse Strahlen (Diversität 0,53) brauchen median 116 It. und enden bei 0,78x.
2. **Niveau liegt im flachen Schwanz.** 2x Niveau median nach 3 It., 1,5x nach 9,5 It., Niveau (1,1x Plateau) erst nach 334.
   Kein echtes Plateau: Neustart vom Endzustand senkt den Fehler um weitere 24 % (0,97 -> 0,76), 400->500 noch -10 %.
   Treffzeit auf einer fast flachen Kurve = schlecht konditioniert.
3. **Reward-Rauschen ~ Signal.** Trainingsbedingungen: SD innerhalb eines Ziels 96 It., zwischen Zielen 118 (ICC 0,60).
   Solver deterministisch (SD 0); sigma=0,02 allein: SD 85 und verschiebt tau von 292 auf 385 (zensiert 0 -> 27 %);
   schon sigma=0,002: SD 58, 12 % zensiert. 40 % der Trainingsschwärme haben ein eigenes Plateau über dem Niveau.
4. **Glatte, aber stark expandierende Dynamik.** Störungen wachsen über 500 It. um ~90-100x (1e-6 -> 9,4e-5; 1e-4 -> 9,1e-3),
   überwiegend nach t=100. SD(tau) 1,4 / 12 / 80 It. für delta 1e-6 / 1e-4 / 1e-2.
5. **tau hängt kaum vom Start ab.** Innerhalb eines Ziels |rho| <= 0,21 zu allen Init-Merkmalen (e0_min 0,10); stärkster
   Prädiktor ist das eigene Endplateau (0,45) -> entscheidend ist, wo der Schwarm landet, nicht wie gut er startet.
6. **Potenzial ist da.** Interpolation Netz -> konvergierter Schwarm: alpha 0,5 -> tau-Median 120, 0,75 -> 41, 0,9 -> 11,5.
   Dabei *steigt* e0/level zunächst (2,69 -> 6,73 bei alpha 0,5) -> der Anfangsfehler zeigt nicht in diese Richtung.
7. **Kein nutzbarer Gradient.** Ausgaberaum (2x64 Störungen, 400 Dim.): cos zweier unabhängiger tau-Schätzungen 0,006 vs.
   Null 0,008; nur der Anfangsfehler zeigt Signal (0,054, 94 % > 0). Parameterraum: Signalanteil des Trainingsgradienten 5 %
   (paarweiser cos 0,14) gegen 96 % beim Selfsup-Energiegradienten; der konsistente Teil zeigt wie der Energiegradient (cos 0,82).
8. **Checkpoints.** kl1 +3,8 It. (95 %-KI -1,4..9,0), slow -1,0 (-3,7..1,6), Ausgabeverschiebung 0,002 / 0,001 -> Stillstand.
   Basis +134 (102..169), Verschiebung 2,6, e0/level 1230, Diversität 0,39 -> Random Walk (Adam normiert verrauschte Gradienten).

**Kausalkette:** tau misst vor allem die Entfaltung eines kollabierten Schwarms durch die Kernel-Repulsion (1), gemessen als
Treffzeit in einem flachen Schwanz (2). Die Dynamik verstärkt kleine Startunterschiede (4), sigma ist um Größenordnungen größer
als die Skala, auf der tau reagiert (3) -> pro Stichprobe Rauschen ~ Signal, 5 % Gradientensignal (7), das zudem nur
„Anfangsfehler senken" sagt. Ergebnis: mit KL Stillstand, ohne KL Drift (8). Das Ziel selbst ist nicht sinnlos (6), aber
der Schätzer über tau kann es nicht finden.

**Relevanz für den Kern (Warmstart-Prior):** Die Iterationszahl eines TSVEC-Schwarms hängt stark von der Kandidaten-Diversität
relativ zur Kernbreite ab -> bei der Messung „gesparte Iterationen" durch den CFM-Prior die Diversität der N Kandidaten
mitberichten/prüfen; Fehler nach festem Budget (e20/e50, ICC 0,88) ist als Maß deutlich stabiler als tau.
