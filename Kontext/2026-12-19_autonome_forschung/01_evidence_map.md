# 01 Evidenzkarte: bisherige Aussagen, Datenlage, Checkpoints

Stand 2026-12-19, Claude Code (W0a). Grundlage: einmaliges Lesen der Quellen aus Auftrag §3. Neu gerechnet wurde
nur zweierlei: die Mediane der unet2-P2-Snapshots aus vorhandenen CSVs (Claim C17) und ein Read-only-Inventar der
Datenbanken (§3). Alle Status sind deshalb **Schreibtisch-Status**. „bestätigt“ heißt hier nur: Die Zahl steht so
in der Quelle und wird von keiner anderen Quelle widersprochen. Belastbar wird ein Status erst durch die Prüfungen in §2.

Abkürzungen:
- **AS** = Active Sensing (blind, das Ziel ist unbekannt).
- **GT** = bekanntes Ziel (Showcase, Screens `s5`–`s12`).
- `lintsvec` = gerade Strahlen + TSVEC β=1; `_full` = 500 It.
- E_truth = Ergodik der gefahrenen Bahn gegen die wahre Dichte. Ob sie nach Zeit oder Bogenlänge parametrisiert ist,
  ist in W3-0 im Code zu prüfen. Die Missionen fahren mit `resample_arclength`.
- Caveat-Kürzel:
  - **BUD** Fahrbudget-Artefakt (ungleiche Strecke);
  - **SEL** Selektionsbias (die 25 Validierungsformen dienten auch der Modellwahl);
  - **TCS** wahrheitsbedingter Start;
  - **DT** verteilte statt gemessener Zeit;
  - **REF** Referenz zu schwach oder kein Optimum;
  - **N1** ein Seed oder eine Variante;
  - **GPU** Zeitmessung gestört (parallele Last);
  - **MET** Metrik E_param statt E_arclen bzw. unklar;
  - **NORM** E_truth normiert (in den GT-Screens ist `tsp_fill` ≡ 1,000 → vermutlich relativ zu `tsp_fill`; prüfen).

## 1. Aussagen (Claim → Quelle → n → Metrik → Caveats → Status)

| # | Aussage | Quelle | n / Formen / Seeds | Metrik, Pfadlänge | Caveats | Status |
|---|---|---|---|---|---|---|
| C1 | Bei 25 It. schlagen unet630 (1,355) und dit630 (2,294) `lintsvec_full`@500 (2,580), `linadam_full` und `smc`, auf ~30 % kürzeren Bahnen (12,5 vs 18,0) | Roadmap WP1 Fig. 2; `analysis_..._transfer_15_12_26.md` (showcase25_L40_with_isvgd) | 25 Formen × 7 Var. × 1 Seed; 175 Läufe/Methode, RBF | E_truth (GT, belief_rmse konstant 0,0115 → bekanntes Ziel), Mittelwerte | GT-Setting, kein AS; Mittel statt gepaarter Median; kürzere Bahn = andere Aufgabe (BUD in umgekehrter Richtung); SEL; MET | ungeprüft (nur ungepaarte Mittel) |
| C2 | Auf 126 Stress-Formen (L=4,0, 25 It.) ist unet630 (2,096) bestes Verfahren, vor smc (2,389) und `linadam_full` (2,725); dit630 2,917 | transfer-Analyse (stress_L40_with_isvgd) | 126 Formen × 2 Var.; 252 Läufe/Methode, RBF | E_truth (GT), Mittel; Länge unet630 13,4 vs smc 18,8 | GT; BUD (Längen 13–19); OOD-Stress, aber keine Paarung berichtet | ungeprüft |
| C3 | Bei 0 It. sind gelernte Starts 15× besser (unet630 0,517, dit630 0,545 vs `lintsvec` 7,944) | Roadmap WP1; Screen `s7_gt_bud_it0` | 25 × 2 Var., 50 Läufe/Methode, RBF | E_truth (GT), Mittel; Länge 18,9 vs 28,1 | Vergleich mit der *nicht optimierten* geraden Linie (`lintsvec` = `linadam` = 7,944, also reine Init); NORM; BUD; der faire Gegner ist eine informierte Init (`tsp_fill` 1,000 → nur ~2×) | ungeprüft; Formulierung irreführend |
| C4 | Der lintsvec-Vorsprung im AS-Benchmark ist ein Fahrbudget-Artefakt | `2026-11-17_obstacle_benchmark.md` §8–9 (budget5) | 25 × 3 Var. = 75, RBF, 1 Budget (5,0) | E_truth Ende; Budget eingehalten (24,95) | Nur RBF, ohne Hindernisse; KI bis ~+1 E (Äquivalenz nicht gezeigt); Auswahl auf voller Bahn (`select_prefix=0`) | teilweise bestätigt, siehe C5 |
| C5 | Bei gleicher Pfadlänge verschwindet der Netz-Nachteil: L=4,0 Gleichstand, `s15` dit630 knapp besser (1,12 [1,01; 1,27]); bei L=5,0 Netze 9 % schlechter (0,91 [0,83; 0,99]); `tsp_fill` schlägt bei L=4,0 beide Netze (0,75–0,82) | `2026-12-14_abschlussanalyse` §5D | 25 × 2 Var., RBF | Verhältnis E_truth lintsvec/Netz, gepaart | **Widerspricht C4 bei L=5** (budget5 lokal n.s. vs `s14` sig. Nachteil); nur RBF; `seg_budget` ist eine Obergrenze (§3a.3) | **abgeschwächt** (budgetabhängig) |
| C6 | Bei passendem walk_len = 4,0 schlagen unet630 und dit630 lintsvec, linadam und smc *gleichzeitig* in E_truth, belief_rmse und swept06 | Roadmap WP1 Fig. 3 | `s13`/`s15`, 25 × 2, RBF | 3 Kennzahlen, Mittel | Gepaart n.s. (C5); `tsp_fill` besser in E_truth; Mittelwerte statt Paarung | **abgeschwächt / überzeichnet** |
| C7 | unet630 schlägt old500 „decisively“ (`screen_s6..s9`, `stress_L40`, `stress_active` AK) | Roadmap §0 | Screens 25 × 2; stress_active 126 × 2 | E_truth Mittel | `s9`: unet630 0,520 vs old500 0,563; `stress_active` AK 32,6 vs 32,9 (praktisch gleich); RBF 39,9 vs 39,8 (old500 besser); Phase 0: unet630 E_arclen 1,91 vs old500 2,75 (roh, 16 Schritte) | **abgeschwächt** (roh klar, im AS gleichauf) |
| C8 | old500 ist bestes U-Net (Nutzerentscheidung, `best_models.json`) | `best_models.json`, `as_models_20261028` | 2 Wissensbedingungen | E_final 8,20 ± 1,34 (SEM) vs unet630 9,19 ± 1,39 | Unterschied < 1 SEM, keine Paarung angegeben; in Phase 2 ist old500 sig. schlechter als `linear` (C12) | Entscheidung bleibt (Nutzer); Evidenz **schwach**, unet630 immer mitberichten |
| C9 | 16 ODE-Schritte reichen: dit630 +9 % E_arclen gegenüber 100 Schritten, 6,2× schneller; ab 25 Schritten keine Änderung (dit630, unet630); old500 gewinnt bis 100 Schritte noch 5–10 % | `analyse_letzte_24h` §3.1 (Phase 0) | 25 Formen × 16 Kand., 1 Seed-Satz | E_arclen Mittel/bester, Hellinger, Zeit (gemessen, sync) | Mittel über Kandidaten; SEL; ein Seed-Satz | bestätigt (Quelle konsistent) |
| C10 | selfsup ist in einem Schritt am schnellsten (56 ms) und hat das beste mittlere rohe E_arclen (1,19), ignoriert aber den Start (Startfehler 0,41) | ebd. | wie C9 | E_arclen; Startfehler | Startfehler macht den Vergleich unfair (§3a.10); Pareto-Plot unmarkiert | bestätigt (mit Vorbehalt) |
| C11 | dit630 ist im AS (Phase 2) der einzige durchgehend bessere Start als `linear`: swept06 6/6 Zellen sig. (+1,0 bis +1,4 Pp.), E_truth bei Sun sig. (Δ −2,31 AK, −1,47 RBF) | `analyse_letzte_24h` §3.2 | 25 × 1 Var. × 1 Seed, 2 Kernel × 3 Solver | E_truth, belief_rmse, swept06; Länge 98–100 % des Budgets | N1; TCS (Start der 1. Variante aus der Wahrheit, §3a.4); Rauschen nicht gepaart; GPU; kurze Iterationszahlen (40/100/60) | ungeprüft (Protokollmängel) |
| C12 | old500 ist im AS bei E_truth sig. schlechter als `linear` (TSVEC beide Kernel, Adam RBF) | ebd. | wie C11 | E_truth | wie C11 | ungeprüft; Konflikt mit C8 |
| C13 | selfsup hat das beste E_truth-Mittel, verschlechtert aber belief_rmse in 6/6 Zellen (n.s.) | ebd. | wie C11 | E_truth, belief_rmse | wie C11; Startfehler | ungeprüft |
| C14 | E_param und E_arclen korrelieren innerhalb einer Form kaum (Spearman 0,03–0,25); Auswahl nach E_param wählt oft falsch | `analyse_letzte_24h` §3.3 (Phase 1.1); Roadmap 0,16–0,33 | 25 Formen × 20 Kand. | Spearman | Zwei Quellen nennen verschiedene Bereiche (0,03–0,25 vs 0,16–0,33) | bestätigt (qualitativ); Zahl klären |
| C15 | Mit Adam (β=100, 300 It.) sind gelernte Starts ~6× besser als die beste naive Init (E_arclen 0,118 dit630 vs 0,677 random_walk) | ebd. §3.3 (1.2) | 25 Formen | E_arclen Mittel | Aus dem *alten* Phase-1-Lauf (Referenzspalten ungültig, Mittel gültig); TSVEC-Spalte überzeichnet (β=1 diffundiert) | bestätigt für Adam; TSVEC **abgeschwächt** |
| C16 | Der große TSVEC-Abstand ist zum Teil ein Effekt der Bogenlängen-Gewichtung: Ohne Gewichtung schlagen gelernte Starts `linear` bei TSVEC nur 1,1–1,3× | ebd. (1.2b) | 25 Formen | E_arclen mit/ohne Gewichtung | — | bestätigt (Quelle) |
| C17 | unet2 erreicht nach 20 Epochen dit630-Niveau | `04_unet2_pilot_ergebnisse.md` (offen); P2-CSV `e3b_p2_dev.csv` + `control_selarc_dev.csv` (unet2-Worktree) | 25 Dev-Formen, 1 Seed | **heute nachgerechnet**, Median E_arclen: unet2@13 320 roh-ausgewählt 1,26 / P1-20 0,412 / P1-200 **0,104** vs dit630 0,717 / 0,250 / **0,105**; DiT-6@9 990 P1-200 0,110 | Nur nach 200 Adam-Iterationen gleich, roh 1,8× und nach 20 It. 1,6× schlechter; SEL (Dev = Validierungsformen); N1; old U-Net-P2 nicht fertig (kein Snapshot > 1 998) | **abgeschwächt** |
| C18 | Bei gleicher Rechenzeit gewinnt kein Netz gegen lintsvec (unet630@0 1,00 [0,91; 1,10]; @25 0,84; dit630@25 0,80; selfsup@25 0,77) | `2026-12-14_abschlussanalyse` §3F | `sweep.db`, AK, 25 Formen | Verhältnis E, Zeit-Achse | DT (Kostenmodell kalibriert, nicht gemessen, §3a.11); RTX 3090 | ungeprüft (Zeit nur modelliert) |
| C19 | Im AS hilft das gelernte Init nur als Anytime-Vorteil (~25 It., ungekoppelter Solver, nicht-diffuse Runden G1–G4: +1,3 bis +2,9 %/Runde); in G0 (51 % der Runden) nie; mit β1 überall schlechter wegen kürzerer Bahnen | ebd. §5A (Runden-Studie) | 3 240 Runden aus lintsvec-Missionen | kontrafaktische Missionsänderung, E_exec | Ziele aus lintsvec-Missionen (nicht netz-eigene Beliefs); BUD; Auswahl nach Plan-Fehler | bestätigt (Quelle, gut kontrolliert) |
| C20 | 52–79 % aller Planungsrunden planen auf ein diffuses Ziel (G0), für das kein informierter Prior möglich ist | ebd. §3B | val2d/stress/groups | Gruppenanteil | Klassifikator Leave-one-family-out 56 % | bestätigt (Quelle) |
| C21 | Bei 6 von 9 Optimierern erklärt die Init 73–95 % der Ergebnisvarianz; TSVEC 0,60, GN 0,47, Sinkhorn 0,38; Sun-Stein ist aus Literatur-Geraden in 48 % der Läufe nicht ergodisch | `2026-12-01_solver_init_study.md` §4a (W1) | 8 Ziele × 11 Inits × 9 Opt. × 10 Seeds = 7 920 | η² auf Hellinger | 8 Ziele (keine Holdout-Breite); Hellinger-Schwelle Untergrenze + 0,1 | bestätigt (Quelle, gut gepowert) |
| C22 | Die Init bestimmt die Iterationszahl auch dort, wo sie das Endergebnis nicht bestimmt (TSVEC 50 vs 20 It.; Adam 800 vs 150) | ebd. (W3) | wie C21 | Its. bis ε | wie C21 | bestätigt (Quelle) |
| C23 | Sun FM-Stein profitiert stark von CFM-Init: cfm_svgd E 1,35 vs linear 6,5–6,7 nach 600 It.; dafür schlechteste Glattheit (0,245 vs 0,116–0,162) | `2026-10-08_smoothness_comparison.md` §3 | 25 Formen, 1 Lauf je Form | Ergodik-Fehler (Param.), Smoothness | Sun optimiert die 201-Punkte-Bahn, nicht den B-Spline → Glättung geht verloren; MET | bestätigt (Quelle) |
| C24 | Nachverfeinerung zerstört Glattheit (RQ2.4): siehe C23; GN: Ruck-RMS 30 000 → 1 200 kostet Hellinger 0,22 → 0,31 | C23; solver_init_study W5 | s. o. | Ruck, Hellinger | Kein Vorher/Nachher-Vergleich für Adam/TSVEC auf dem Holdout | ungeprüft für Adam/TSVEC |
| C25 | iSVGD (SVGD während der Inferenz) bringt nach 25 It. nichts (U-Net 0,170 vs 0,173), kostet +0,2 s/Plan | `2026-12-08_svgd_during_inference.md` | Showcase 25 × 7, 252 Pläne | E Plan | GT | bestätigt (Quelle) |
| C26 | TSVEC β=1 diffundiert nach ~50 It. wieder nach oben; Referenz Adam β=100@1000 (E_arclen 0,03–0,11) liegt auf dem Niveau von Adam aus gelernten Starts | `analyse_letzte_24h` §2; svgd_inference Nachtrag | 4 Formen (Check) | E_arclen | REF: auch Adam@1000 ist kein Optimum (§3a.9), nur 4 Formen | bestätigt als Phänomen; Referenz neu bauen |
| C27 | Hindernisse: nur `narrow_gate` ist ein klarer Vorteil gelernter Starts; `diagonal_barrier`/TSVEC 25 % bzw. 5 % zulässig; `u_trap` Fehlschlag aller gelernten Starts | `analyse_letzte_24h` §3.3 (1.3) | 3 Szenarien × 20 Kand. | Anteil zulässig | Alter Lauf; nur 3 Szenarien; kein Holdout-Bezug | bestätigt (Quelle) |
| C28 | lintsvec ist Rang 1 im 2D-AS, mit Hindernissen und `stress_active`; gpgoal hat das niedrigste E_truth | `2026-12-14_abschlussanalyse` §1; obstacle §4 | 25 × 7 bzw. 126 × 2 | mittlerer Rang, E_truth | BUD (lintsvec fährt 34–36 vs 30) | **abgeschwächt** durch C4/C5 |
| C29 | gpgoal hat das niedrigste E_truth, aber das schlechteste belief_rmse (z. B. `stress_active` AK 0,094 vs 0,055) → E_truth allein belohnt Ausbeutung | transfer-Analyse | 126 × 2 | E_truth vs belief_rmse | Metrikwahl entscheidet das Ranking | bestätigt (Quelle); wichtig für die Endpunktwahl |
| C30 | 3D eben: kein Netz signifikant besser; der 33-%-Vorteil vom November verschwindet unter der Fourier-Metrik | `2026-12-14_abschlussanalyse` §1; `2026-11-24_exploration_comparison_3d.md` | 3D flat 4 200 Läufe | E_truth | metrik- und setupabhängig | bestätigt (Quelle) |
| C31 | RQ6 λ₀: Warmstart = Kaltstart (Median 9 ALM-Iterationen) | `2026-12-14_abschlussanalyse` §1 | k. A. | ALM-Iterationen | n unbekannt | ungeprüft (außerhalb RQ1–3, nur notiert) |

## 2. RQ3-Claim-Liste mit günstigster Prüfung

Reihenfolge: zuerst Re-Analysen (ohne GPU), dann gepaarte Neuläufe auf Teilmengen. Archiv-DBs werden nur read-only
geöffnet (`file:...?mode=ro`, siehe `inventory_archive_dbs.open_ro`).

1. **C1, „25 It. schlagen lintsvec@500 auf 30 % kürzeren Bahnen“.**
   - Re-Analyse von `showcase25_L40_with_isvgd.db`: gepaart pro Form (über Varianten aggregiert), Median-Verhältnisse mit
     formgeclustertem Bootstrap und Wilcoxon.
   - Zusätzlich E_truth bei gleicher Länge: alle Bahnen auf die kürzere kürzen, offline aus `rounds.segment`.
   - Prüfen, ob E_truth nach Zeit oder Bogenlänge parametrisiert ist.
   - Kein GPU-Bedarf.
2. **C3, „0 It. 15× besser“.**
   - Re-Analyse `s7_gt_bud_it0.db` gepaart.
   - Ehrlicher Nenner: `tsp_fill` (informierte Init) und die *optimierte* Linie (`s9` bzw. `lintsvec_full`) statt der rohen
     Linie.
   - NORM klären (warum ist `tsp_fill` genau 1,000?).
   - Danach RQ2.1-Neulauf: Rohausgabe in 4 Stufen gegen den Best-known-Referenzwert (§3a.9/10).
3. **C4/C5/C6/C28, „lintsvec-Vorsprung = Budget-Artefakt“.**
   - Re-Analyse `s0`/`s1`/`s13`/`s14`/`s15` und `budget5`.
   - Für jede DB realisierte Länge pro Runde, Metriken an gemeinsamen kumulierten Distanzhorizonten, gepaart.
   - Der Widerspruch L=5 (budget5 lokal vs `s14`) wird über Auswahlregel (`select_prefix`), Iterationen und Varianten
     erklärt.
   - Danach gepaarter Neulauf in RQ1 mit beiden Kerneln (AK fehlt in allen Budget-Screens).
4. **C17, „unet2 erreicht dit630 nach 20 Epochen“.**
   - Gepaarter Test auf den vorhandenen CSVs (P1-200, P1-20, roh), Verhältnis mit Bootstrap-KI.
   - Bestätigung auf `val_flat` erst nach eingefrorener Konfiguration (§3a.7).
   - Ein Seed bleibt eine harte Grenze; ein zweiter Seed ginge nur lokal mit ~1,2 h Training (optional).
5. **C7/C8, „unet630 schlägt old500“.**
   - Re-Analyse aller DBs, die beide Modelle enthalten: `s1`–`s9`, `stress_active`, `groups_active`, `exploration_comparison`
     lokal, Phase 0.
   - Gepaart pro Basisform, Holm über die DBs.
   - Danach beide Modelle in jedem RQ1/RQ2-Neulauf.
6. **C9, „16 Schritte reichen“.** Re-Analyse der Phase-0-CSV gepaart pro Form (Verhältnis 16/100 mit KI). Sensitivität
   über ODE-Schritte in RQ2-Läufen (§7a).
7. **C11–C13, Phase-2-Ergebnisse.**
   - Nicht re-analysierbar ohne Protokollmängel: TCS, Rauschen ungepaart.
   - Gepaarter blinder Neulauf in RQ1 (alle 25 Formen, ≥3 Seeds, beide Kernel).
8. **C14, „E_param ≠ E_arclen“.** Re-Analyse der Phase-1-Rohdaten (`phase1_init_sensitivity_local_gpu_arclen/`). Spearman
   pro Form mit Bootstrap-KI; klären, woher 0,16–0,33 vs 0,03–0,25 kommen.
9. **C15/C16, Init-Vorteil je Solver.**
   - Re-Analyse des Phase-1-Neulaufs (2026-12-16, korrekte Referenz, bisher nicht ausgewertet).
   - Danach RQ2.2 mit Best-known-Referenz und gemessener Zeit.
10. **C18, „gleiche Rechenzeit: kein Netz gewinnt“.** Gemessene End-to-end-Zeiten an ausgewählten Budgets (W0b-Benchmark +
    RQ2.2). Die modellierte Kurve wird nur validiert, nicht übernommen.
11. **C19/C20, Runden-Studie.**
    - Re-Analyse der vorhandenen `round_target_study`-Ausgaben ist ausreichend.
    - Zusätzlich prüfen, ob dasselbe Muster gilt, wenn die Ziele aus Netz-Missionen statt aus lintsvec-Missionen stammen.
12. **C23/C24, Glattheit vor/nach Verfeinerung.** In RQ2.4 Ruck/Krümmung vor und nach Adam/TSVEC/Sun auf allen 25 Formen
    (fällt in den RQ2-Läufen ohne Extrakosten an).
13. **C26, Referenz.** Best-known-Referenz pro Ziel/Start/Metrik (min über unabhängige Neustarts) und Stabilitätscheck
    auf einer Teilmenge; ersetzt Adam@1000 als „Optimum“.
14. **C29, Metrikwahl.** In jeder RQ1-Tabelle E_truth *und* belief_rmse / Hellinger zum Ziel nebeneinander; das primäre
    Belief-Kriterium wird in W0c vorab festgelegt.
15. **C21/C22/C25/C27/C30.** Gut belegt; nur Zitat und Einordnung, kein Neulauf, außer die RQ2-Läufe widersprechen.

## 3. Dateninventar

Erzeugt mit `thesis_architecture/research_2026_12/inventory_archive_dbs.py` (nur read-only geöffnet, 162 DBs ohne
`shards/`, Laufzeit 3 s). Die vollständige Tabelle liegt in `data/db_inventory.csv`. Nach dem Lauf war `git status`
unverändert, abgesehen von den neuen Dateien. Spalten-Details stehen in `probe_round_storage.py`.

| DB-Familie (Beispiel) | Anzahl | Was gespeichert ist | Beliefs pro Runde | Beobachtungen | GP-Hyperparameter | Replay? |
|---|---|---|---|---|---|---|
| Explorations-DBs `exploration_comparison*.db` (`transfer/15_12_26/.../plots/`: `showcase25_*`, `stress_L40*`, `stress_active*` (37 800 Runden), `groups_active_*`, `screen_s0`–`s15`, `obstacles_dice6_*`, `3d_flat*`, `extra_*`; lokal `plots/exploration_comparison` (3 500 Läufe), `budget5`) | 73 | `runs` (Form, Kernel, Methode, Variante, Seed) und `rounds` mit ~50 Kennzahlen pro Runde, dazu die Blobs `segment` (float32, gefahrene Bahn), `phi` (Planungsziel), `mu`, `sd` (64×64 float16, Belief **nach** den Messungen der Runde) | **ja**, Randverteilungen μ/σ (zu 100 % befüllt in `s13` und `stress_active`) | Bahn ja (`segment`, `n_obs`); **Messwerte nein** | **nein** (nicht in `meta`, Code-Defaults) | Belief-Änderung (KL zwischen aufeinanderfolgenden normierten μ), Fehler zur Wahrheit (KL/Hellinger), Unsicherheits-Proxy Σσ² direkt aus den Blobs. Distanzhorizonte innerhalb einer Runde sind **nicht** exakt (Belief nur am Rundenende) → nur die letzte abgeschlossene Runde ≤ Horizont (§3a.3). Joint-GP-Informationsgewinn: bei RBF mit festen Hyperparametern hängt die Posterior-Kovarianz nur von den Messorten ab → aus `segment` + Messabstand rekonstruierbar (Code-Defaults prüfen). Bei AK werden Hyperparameter aus den Messwerten gelernt → nicht exakt rekonstruierbar. |
| Konvergenz-Sweeps `results/convergence_tests_main*/sweep.db` | 7 | wie oben (Schema `rounds`) | ja | Bahn ja | nein | wie oben |
| `results/round_convergence/*/*.db` | 44 | `conv` (Iterationsverläufe je Runde) | nein | nein | — | nur Konvergenzanalyse |
| `round_target_study` `tasks_*.db` / `out_*.db` | 3 / 14 | `tasks.phi`, `prev` (Ziel und Vorgeschichte je Runde), `study` (E_plan/E_exec/E_truth je Checkpoint), `inits.cps` | nur Ziel `phi` | vorherige Segmente | — | kontrafaktische Runden-Analysen (C19) |
| Stress-Plan-DBs `results/stress_test_*/plans.db` | 10 | `plans` (Segment, Länge, E) | nein (GT) | — | — | RQ2-Re-Analysen bekanntes Ziel |
| `svgd_convergence-00*.db`, `smoothness_comparison.db` u. a. | 14 | `runs` mit `cps`, `path_len` | nein | — | — | RQ2/Glattheit |
| Phase 2 lokal `phase01_multisolver/results/phase2_pilot_local_gpu/` | CSV | `phase2_pilot.csv` (Ende), `phase2_pilot_rounds.csv` (pro Runde) | **nein** (keine Gitter) | nein | nein | nur Kennzahlen; neu rechnen |
| Phase 0/1 lokal `phase0_fewstep_local_gpu/`, `phase1_init_sensitivity_local_gpu_{arclen,legacy}/` | CSV/JSON | Kandidaten-Kennzahlen | — | — | — | Re-Analyse C9, C14–C16 |

Folgerung für W3:
- Für RQ1.2 (Belief-Änderung, Fehler zur Wahrheit, Unsicherheits-Proxy) reichen die gespeicherten Gitter in allen
  73 + 7 Explorations-DBs. Das umfasst ~120 000 Runden über 25 Holdout- und 126 Stress-Formen, beide Kernel, mit und
  ohne Hindernisse, 2D und 3D.
- Für neue blinde, gepaarte Läufe (Protokoll §3a.4) und echte Distanzhorizonte muss neu gerechnet werden, mit
  Speicherung der Messorte, Messwerte und Hyperparameter pro Runde.
- Ältere Archivläufe haben ungepaartes Rauschen und einen wahrheitsbedingten Start. Sie bleiben „deskriptiv“.

## 4. Checkpoints (lokal)

| Modell | Datei | vorhanden | Größe | Anmerkung |
|---|---|---|---|---|
| `dit630` | `transfer/2026-10-28/...DIT-d12-h6_LAMERG50_..._w630..._final.pt` | ja | 160 MB | Nutzerwahl DiT |
| `unet630` | `transfer/2026-10-28/..._10_27_10h43min_..._w630..._final.pt` | ja | 350 MB | Roadmap-Favorit |
| `old500` | `transfer/netz2d_startpunkt.pt` | ja | 350 MB | Nutzerwahl U-Net |
| `lm1300` | `transfer/2026-10-28/..._LMTEACHER_..._w1300..._final.pt` | ja | 350 MB | bestes Netz mit Hindernissen (AK) |
| `selfsup` | `transfer/selfsup_selfsup_particles_..._08_12_..._final.pt` | ja | 347 MB | ignoriert den Start |
| `selfsup_v2_fix` | – | **nicht gefunden** | – | Roadmap zitiert es nur aus dem Cluster-Archiv |
| UNROLL-s8-w630 | `transfer/15_12_26/unpacked/2026-12-12_unroll/...` | ja | – | retiriert |
| `lm630dit` / `lm630unet` (3D) | `transfer/lm3d_*_ep0750.pt` | ja | 1,9 GB | 3D |
| `selfsup_3d` | `transfer/selfsup_3d_..._final.pt` | **nein** | – | liegt nur auf dem Cluster |
| unet2 Pilot (P1+P2) | `unet2-worktree/thesis_architecture/evaluation_snapshots/e3b/UNET2-m512-d3-s42-*/u{333..13320}.pt` | ja | 158 MB je Snapshot | 20 Epochen = 13 320 Updates, 1 Seed |
| DiT-6 Pilot | `.../e3b/DIT6-s42-*/u{333..13320}.pt` | ja | 164 MB | 20 Epochen |
| DiT-12 Pilot | `.../e3b/DIT12-s42-*/u{333..6660}.pt` | ja | 320 MB | nur bis 10 Epochen |
| old-U-Net Pilot | `.../e3b/UNET-s42-*/u{333..1998}.pt` | ja | 700 MB | nur bis 3 Epochen (P2 nicht gelaufen) |

Registriert in `evaluation_full_matrix/phase01_multisolver/model_registry.py` (`CHECKPOINTS_2D`/`_3D`). Die Piloten
sind nicht registriert; sie laufen über den Stage-A-Code im Worktree (Branch `unet2`, uncommittet).

## 5. Querschnittsbefunde für den Forschungsplan (W0c)

1. **Fast alle Headline-Zahlen der Roadmap stammen aus dem GT-Setting** (bekanntes Ziel; belief_rmse ist dort konstant).
   Für RQ1 (blind) gibt es bislang keinen sauber gepaarten, budgetgleichen Vergleich mit beiden Kerneln.
2. **Das Budget entscheidet das AS-Ranking.**
   - Bei L=6,1 gewinnt lintsvec.
   - Bei L=4,0 Gleichstand bzw. dit630 knapp vorn.
   - Bei L=5,0 lintsvec 9 % vorn (Cluster) bzw. n.s. (lokal).
   - Kumulierte Distanzhorizonte sind deshalb Pflicht. Auch eine Budget-Sensitivität ist nötig (mindestens 3 Werte).
3. **Die Metrik entscheidet das Ranking.** gpgoal gewinnt E_truth und verliert belief_rmse. Das primäre RQ1-Kriterium muss
   die Belief-Rekonstruktion sein (Hellinger bzw. RMSE zur Wahrheit), E_truth ist sekundär.
4. **Der Init-Vorteil ist solverabhängig:**
   - groß bei Adam und Sun;
   - klein bei GN/TSVEC, wenn sie konvergieren;
   - bei TSVEC β=1 vor allem ein Artefakt der Diffusion.
   - RQ2.2 muss pro Solver getrennt berichten.
5. **Der Nutzen entsteht früh (Anytime).** Gelernte Starts sparen Iterationen; im Missionsregime nur bei kleinem Budget
   und nicht-diffusen Zielen. Die Rechenzeit der Inferenz (0,9–1,5 s auf RTX 3090) entspricht ~850 TSVEC-Iterationen.
   Gemessene End-to-end-Zeit ist deshalb entscheidend.
6. **Die Modellwahl ist offen.**
   - old500 ist Nutzerentscheidung.
   - unet630 ist roh klar besser (Phase 0), im AS gleichauf.
   - dit630 ist schneller und roh am besten.
   - Alle drei bleiben in jedem Lauf, selfsup mit Startfehler-Kennzeichnung.
