# 02 Forschungs- und Rechenplan mit Vorab-Registrierung

Stand 2026-12-19, Claude Code (W0c). Grundlage: `01_evidence_map.md` (31 Aussagen, Datenlage), `bench/bench_cells.csv`
(W0b, gemessene Zeiten), Auftrag `00_auftrag_spec.md` §3a/§4/§7a. **Status nach [Runde 1](reviews/plan_review_r1.md)
und [unabhängiger Runde 2](reviews/plan_review_r2.md) am 22.12.2026 geprüft und freigegeben.** [R2] kennzeichnet
nachträgliche Klarstellungen. Die unabhängige Planprüfung erfolgte erst nach E1.1 und E2.5. Die dort noch
ausstehenden Nachweise sind im Review benannt.
Änderungen aus Runde 1 sind mit **[R1-…]** markiert.

Dieses Dokument legt *vor* den Läufen fest, was gemessen wird, welche Endpunkte primär sind, welche Vergleiche
getestet werden und wann ein Ergebnis zählt. Alles, was hier nicht als primär oder sekundär registriert ist, gilt
später als **explorativ**. Änderungen nach Beginn eines Hauptlaufs gehen nur mit Eintrag in `decisions.md`
(Datum, Grund, ob die Daten des Laufs die Änderung schon kannten).

Inhalt:
0. Gemeinsames Protokoll für alle Experimente (P1–P12)
1. RQ1 Active Sensing (E1.x)
2. RQ2 Wert des gelernten Priors (E2.x)
3. RQ3 Validierung bestehender Aussagen (E3.x)
4. W6 neue Varianten (E6.x, Rahmen)
5. Statistik, Holm-Familien
6. Rechenplan: Kosten, Kalender, Abbruch- und Eskalationsregeln, Plattenbudget
7. Benötigter neuer Code (→ Teilaufgaben)

---

## 0. Gemeinsames Protokoll (gilt für jedes Experiment)

**P1 Formen.**
- *Screening* auf allen 25 `shape_library.VALIDATION_SHAPES`. Das sind 25 Namen für 24 verschiedene Dichten. In der 775er-DB sind die Parameter von `A` und `greek_upper_0` identisch (Prüfung #13).
  Familien: Glyphen 8 (`A`, `greek_upper_0`, `korean_5`, `digit_5`, `a_lc`, `cjk_0/10/20`), GMM 6 (2 einfach, 4 komplex),
  Polygon-Analytik 7 (3 + 4 komplex), organisch 4.
- *Bestätigung* auf einem neuen, disjunkten Satz **CONF25** mit demselben Familienmix (8/6/7/4). Neu erzeugt über
  dieselben Generatoren (`_rand_gmm`, `_rand_gmm_complex`, `_rand_ana_poly`, `_rand_ana_poly_complex`, `_rand_organic`)
  mit frischen Seeds ab 900 000. Die 8 Glyphen kommen aus Zeichen, die nicht im Datensatz stehen (z. B. kyrillisch über
  denselben Render-Pfad). Geht das technisch nicht, werden es Instanzen der Stress-Familie `letters` mit neuen Seeds, und
  das wird so berichtet.
  - Prüfung vor Verwendung: Keine CONF-Dichte darf mit einer Trainingsdichte übereinstimmen. Kriterium: Seed-Bereich
    disjunkt und Hellinger zur nächsten der 750 Trainingsdichten > 0,1 auf dem 64×64-Gitter. Die Verteilung dieser
    Distanzen wird berichtet, zum Vergleich auch für die 25 Validierungsformen.
  - Begründung: Alle 775 Datensatzformen sind Training (750) oder Validierung (25), es gibt keine freien Instanzen.
    `val_flat` scheidet als primäre Bestätigung aus: Diese Formen sind Sockel- und Weichzeichner-Varianten von
    *Trainings*-Basisformen (`_flat_basis` zieht aus `train_shape_names`) bzw. breite Moden, also beliefartige statt
    wahrheitsartige Dichten. `val_flat` läuft nur als zusätzlicher OOD-Punkt mit.
- *OOD*: 126-Formen-Stressset (`stress_shapes.py`, 7 Familien × 3 Stufen × 6 Seeds).
- Panel-Abbildung **und** Kennzahltabelle (CSV, Mittel/Median/Max) für jedes Holdout-Experiment.

**P2 Einfrieren (§3a.7).** Was auf den 25 Validierungsformen gewählt wird (Iterationszahl der Kurzverfeinerung,
Poolgröße, ODE-Schritte, W6-Varianten), wird vor dem CONF-Lauf in `frozen_configs.json` mit Commit-Hash festgeschrieben.
Auf CONF25 wird nur bestätigt, nicht mehr gewählt.

**P3 Starts (§3a.4).**
- Ein gemeinsamer, wahrheitsunabhängiger Startpunkt je (Form, Seed): gleichverteilt auf [0,1; 0,9]², gezogen aus dem
  Start-Strom (P4). Gleich für alle Methoden.
- Lawnmower beginnt am selben Start. Die Anfahrt zur ersten Bahnecke zählt in seine Länge.
- Wahrheitsbedingte Starts (alter Pilot-Modus) nur als eigens markierte Sensitivitätsanalyse E1.S6.

**P4 Zufallsströme (§3a.4).** Getrennte Generatoren, abgeleitet aus (Experimentfamilie, Form, Seed, Strom).
[R2] Für die Paarung zählt die gemeinsame Familie wie `E1` oder `RQ2`, unabhängig vom Ausgabeordner.
`start`, `noise`, `planner` (Netz-Sampling, Random Walk, Kandidaten), `solver` (SVGD-Rauschen, Neustarts).
Messrauschen wird pro Beobachtungsindex aus dem `noise`-Strom gezogen. Identische Beobachtungsfolgen bekommen damit über
Methoden hinweg identisches Rauschen; ein Test belegt das (Teilaufgabe W3-0).

**P5 Messungen pro Strecke, nicht pro Runde (neu, Befund aus dem Code).**
- Heute misst `observation.measure` an jedem Bahnpunkt und `thin(..., max_points=64)` dünnt auf 64 pro Runde aus.
  Eine kürzere Runde bekommt also *dichtere* Messungen bei gleicher Anzahl. Das verzerrt jeden Vergleich bei ungleicher
  realisierter Länge.
- Neues Protokoll: Messungen in festem Bogenlängenabstand Δs entlang der gefahrenen Bahn, über Rundengrenzen hinweg
  fortlaufend. Für jede Beobachtung wird die kumulierte Distanz gespeichert.
  - Δs = 5,0/64 ≈ 0,078 (entspricht dem bisherigen Mittel bei voller Runde L = 5).
  - **[R1-M2] Sensormodell fest:** Punktsensor (sensor_radius = 0, kein Ring), Messrauschen σ = 0,05, GP-Rauschen
    0,05, RBF-Längenskala 0,08, Varianz 1,0, Gitter 64 × 64. [R2] Die 12,8 Beobachtungen je Einheit entsprechen
    dem Archiv nur für eine volle Runde mit 64 Messungen auf Länge 5. Die räumliche Verteilung weicht ab.
    Begründung: Die Code-Defaults widersprechen sich (`GPBelief` 0,01; `measure` 0,02; `variant_runner`
    0,05/0,05 mit Ring 0,06). Ein Ring bei festem Δs verfünffacht n (AK-Fit kubisch). Die Abweichung vom Archiv
    (kein Ring) wird berichtet. Alle Werte stehen im Fingerprint.
- Damit hängt die Zahl der Beobachtungen nur von der gefahrenen Strecke ab.

**P6 Fahrbudget und Distanzhorizonte (§3a.3).**
- `seg_budget` L je Runde ist eine Obergrenze. Kürzere Gewinner werden *nicht* aufgefüllt, sondern so gefahren.
  Gespeichert wird die realisierte Länge jeder Runde. Eine Runde gilt als budgetkonform bei realisierter Länge ≥ 0,95 L.
  Berichtet wird der Anteil konformer Runden je Methode.
- **[R1-B1] Missionen laufen bis D_max, nicht eine feste Rundenzahl.** Eine Mission endet erst, wenn die kumulierte
  Distanz ≥ D_max ist, höchstens nach 20 Runden. Der κ-Zeitplan ist über die nominellen 12 Runden definiert; ab
  Runde 13 gilt κ = 0,3. Erreicht eine Mission D_max auch nach 20 Runden nicht, wird sie bei der erreichten Distanz
  administrativ zensiert. Das wird je Methode gezählt und als Befund berichtet. Grund: Mit fester Rundenzahl
  enden kurze Fahrer vor D_max, und Erholung/RMDT wären für sie undefiniert (Budget-Artefakt über die Zensur).
- Primäre Achse ist die kumulierte Distanz D (inklusive Anfahrt). Der Belief bei Horizont D ist das GP-Posterior aus
  **genau den Beobachtungen mit kumulierter Distanz ≤ D**. Er wird offline aus den gespeicherten Beobachtungen
  rekonstruiert, nicht interpoliert.
  - RBF: feste Hyperparameter, deshalb exakt.
  - AK **[W3-1r]** verwendet bei D den letzten bis D abgeschlossenen Fit, davor den gespeicherten
    Initialzustand. Am Rundenende gilt der gerade abgeschlossene Fit. So beeinflussen spätere Messungen
    keine früheren Horizonte. Zwischen Rundenenden ist das eine Näherung an einen neuen Fit bei D.
    Ein Kontrollvergleich mit Neuanpassung läuft an 3 Formen. **[R1-m1]** Er besteht, wenn der Median von
    |ΔH| ≤ 5 % von (H_0 − H_ref) ist. Sonst nutzt AK nur Horizonte an Rundenenden (dort exakt), und die AK-Kurven
    werden stufig. **[#95, 23.12.]** Bestanden mit 0,6 %, siehe `08_rq1_e1_1.md` §6.1 und [Prüfung #102](reviews/ak_refit_control_review_r1.md).
- Horizontgitter: alle 1,0 Einheiten bis D_max für Überlebenskurven. Tabellen bei D ∈ {10, 20, 30, 45, 60}.
- Rundenbasierte Kurven sind sekundär und stehen immer mit realisierter Länge pro Runde daneben.

**P7 Belief-Metriken (§3a.5), fest definiert.**
- Gitter: 64×64-Auswertegitter auf [0,1]² (wie die gespeicherten Blobs).
- Normierung des Beliefs: q = max(μ, 0)/Σ max(μ, 0). Ist die Masse 0 (Prior mit Mittel 0), dann q = u (gleichverteilt).
  Danach p = (1 − α) q + α u mit α = 10⁻³. Die Wahrheit wird genauso normiert und gemischt, sie ist positiv.
  Negative Mittel werden also abgeschnitten, das wird berichtet (Anteil negativer Masse pro Runde).
- Kennzahlen:
  - (a) `belief_change_t` = KL(p_t ‖ p_{t−1}) zwischen aufeinanderfolgenden Horizonten bzw. Runden. Das ist eine
    *Belief-Änderung*, kein Bayes-Informationsgewinn.
  - (b) Fehler zur Wahrheit: Hellinger H(p_truth, p_t) (primär), KL(p_truth ‖ p_t), `belief_rmse` auf dem rohen μ
    (Kontinuität mit alten Berichten), erfasste Wahrheitsmasse in den oberen 30 % der Belief-Zellen.
  - (c) `uncertainty_proxy` = Σ_Gitter σ² (Summe der *Varianzen*, nicht der Standardabweichungen wie
    `total_uncertainty()`).
  - (d) Joint-Informationsgewinn ½ log det(I + σ_n⁻² K_{neu|alt}), aus den gespeicherten Beobachtungsorten und den
    Hyperparametern der Runde, bei beiden Kerneln. Bedingt auf die Hyperparameter, so benannt. **[R1-m2]** Bei AK
    werden alte und neue Beobachtungsmenge beide mit den Hyperparametern der Runde t bewertet. So zählt ein
    Hyperparameter-Wechsel nicht als Information.
- Pro Meter: (a), (b)-Abnahme, (d) geteilt durch die realisierte Distanz.
- Pro Sekunde: geteilt durch die **gemessene** Planungszeit der Runde (P10).

**P8 Rohausgabe in Stufen (§3a.10).**
- S0 *unberührt*: Netz-Kontrollpunkte wie gesampelt, ohne Refit und ohne Startüberschreibung.
- S1 *startprojiziert, ausführbar*: Spline-Refit, Bogenlängen-Resampling, erster Kontrollpunkt = Start (wie
  `sample_annealed_mission.py` ~362–368). Gemessen werden der Startfehler vorher und die Korrekturdistanz.
- S2 *hindernisrepariert* (nur in Hindernis-Experimenten): S1 plus die vorhandene Hindernis-Politur (`selfsup_planner`
  bis 250 It.). Gemessen werden Zulässigkeit, Korrekturkosten (mittlere Verschiebung, Iterationen) und Zeit.
- S3 *verfeinert*: S1/S2 plus K Solver-Iterationen.
- `selfsup` ignoriert den Start (Startfehler 0,41). Es wird immer mit S1 und markiertem Startfehler berichtet.
- Pools: Einzelstichprobe (N = 1) und gleich große Pools (N = 16) für alle Verfahren. Naive Verfahren bekommen
  16 Strahlen bzw. 16 Random-Walk-Varianten. Die Auswahl im Pool erfolgt nach E_arclen auf dem *Planungsziel*
  (bei RQ1 das UCB-Ziel φ, nie die Wahrheit).
- **[R1-B2] Kopplung der SVGD-Kandidaten.** Adam-SVGD (`adam_svgd.py:68-80`) und TSVEC (`tsvec_svgd.py:482-493`)
  koppeln alle Zeilen eines Batches über Kernel und Repulsion. [R2] Die Median-Heuristik gilt für Adam. TSVEC
  mittelt einen RBF-Kernel mit fester Bandbreite über die Bahnpunkte (`tsvec_svgd.py:233–245`). Bei N = 1
  bleibt reiner (Adam- bzw. Gauss-Newton-)Gradientenabstieg. Regeln:
  - Ein Ensemble enthält nur Kandidaten *eines* Init-Typs. Verschiedene Inits oder Neustarts teilen nie einen Batch.
  - Unabhängige N = 1-Läufe werden nur mit `use_kernel=False` (Adam) bzw. `kernel='none'` (TSVEC) gebündelt. Ein Test
    in W4-0 zeigt die Gleichheit zu Einzelläufen (≤ 1e-6).
  - [R2] Sun koppelt Punkte innerhalb einer Bahn. Die Kandidaten laufen unabhängig per `jax.vmap`.
    `test_independent_batch_and_logged_endpoint` prüft alle drei Solver.
  - N = 1 heißt im Bericht „ohne Stein-Wechselwirkung zwischen Kandidaten“.

**P9 Referenzen sind Best-known-Werte (§3a.9).**
- Für jede (Form, Start, Metrik) gibt es einen Best-known-Wert R* mit eingefrorenem Budget:
  min über 8 unabhängige Neustarts (4 Strahlen-Inits, 2 dit630-Stichproben, 2 Random-Walk-Inits) von Adam-SVGD β = 100
  mit 1000 It. **[R1-B2]** Jeder Neustart ist ein eigener Lauf (16er-Ensemble seines Init-Typs, bestes Mitglied
  zählt), nie gemeinsam mit anderen Neustarts im Batch.
  - Optimiert wird mit der passenden Gewichtung: Bogenlängen-Gewichtung für E_arclen, keine für E_param.
  - [R2] Gemäß Festlegung vom 19.12. bleibt `R_frozen` der Nenner aller Schwellen und Abstände.
    `R_extended` ergänzt die beobachteten Endwerte separat. Unterbietungen zählen gegen `R_frozen`.
    Die Hülle über vergleichbare Läufe ist für die Synthese zusammenzuführen.
- Stabilitätscheck auf 5 Formen mit 16 Neustarts × 3000 It.: Sinkt der Median von R* um > 5 %, wird das Budget für alle
  Formen auf diesen Stand gehoben.
- Wording: „Abstand zum besten bekannten Wert“, nie „zum Optimum“.

**P10 Gemessene Zeit (§3a.11).**
- Wanduhrzeit mit `torch.cuda.synchronize()` nach Aufwärmen, end-to-end: Konditionierung, Inferenz, Projektion,
  Verfeinerung, Rendering, Auswahl.
- Sie wird an *echten* Iterationsbudgets gemessen, nicht linear verteilt.
- Kurven über Zeit, die aus Iterationsverläufen interpoliert werden, heißen „geschätzt“ und werden an den gemessenen
  Punkten validiert. Abweichung > 15 % → nur gemessene Punkte zeigen.

**P11 Fingerprint und Archive (§3a.12).**
- Jedes Experiment bekommt ein eigenes Ausgabeverzeichnis unter `Kontext/2026-12-19_autonome_forschung/runs/<exp_id>/`
  (Rohdaten git-ignoriert) und ein `manifest.json` mit:
  - Checkpoint-Hash, Solver und Parameter, Beobachtungseinstellungen, Seeds, Budgets, Git-Commit.
- Resume nur bei identischem Fingerprint. Sonst wird vor jedem Schreiben abgebrochen.
- Archiv-DBs werden ausschließlich per `file:...?mode=ro` gelesen (`inventory_archive_dbs.open_ro` bzw. W3-0 `ro_db.py`).
- Alte Skripte (`run_exploration_comparison.py`) werden **nicht** gegen Archive gestartet, auch nicht zum Plotten.
- **[R1-m4]** Jede Abbildung und Tabelle im Abschlussbericht nennt Skript, Kommando und das zugehörige `manifest.json`.

**P12 Metriken für Ergodik und Glattheit.**
- Immer beide Ergodikmaße, E_param (zeitparametrisiert) und E_arclen (bogenlängengewichtet), plus Pfadlänge.
- Glattheit:
  - Beschleunigungs- und Ruck-RMS, jeweils in Parameterzeit und bei konstanter Geschwindigkeit;
  - Krümmung p95;
  - Randkontakte (Punkte mit Abstand < 0,01 zum Rand).
- Die Wahl E_param vs. E_arclen bleibt eine offene Nutzerentscheidung. Es wird immer angegeben, ob sich ein Ranking
  zwischen den Maßen ändert.

---

## 1. RQ1 Active Sensing

### Methoden (Satz M1, 14 Verfahren)

| Gruppe | Verfahren | Kürzel |
|---|---|---|
| gelernt, roh (S1, K = 0) | old500, dit630, unet630, selfsup (Startfehler markiert) | `old500@0`, `dit630@0`, `unet630@0`, `selfsup@0` |
| gelernt, kurz verfeinert | dieselben + Adam-SVGD β = 100, K = 25 je Runde | `…+A25` |
| ergodisch, naiver Start | 16 Strahlen + Adam K = 100; 16 Strahlen + Adam K = 500 (starke ergodische Referenz) | `lin+A100`, `lin+A500` |
| nicht ergodisch | Lawnmower mit Anfahrt; Random Walk; gieriges Varianz-Minimieren (`igreedy`, „max-variance greedy“); gieriges UCB-Folgen (`cgreedy`, kurzsichtig GP-UCB-artig) | `lawn`, `rw`, `igreedy`, `cgreedy` |

**[R1-M3] Lawnmower fest definiert:** `sample_annealed_mission_overview.lawnmower_round_fn(sweep_len=L, n_rounds)`.
Ein grober Sweep über das ganze Gebiet pro Runde (≈ L lang), das Bahnraster ist je Runde versetzt (`SWEEP_OFFSETS`,
Zyklus 8; ab Runde 9 wiederholt sich das Muster, wird berichtet). Die Anfahrt vom gemeinsamen Start zur ersten
Bahnecke kommt zu Runde 1 hinzu, der Sweep wird nicht gekürzt. Fortsetzung bis D_max wie bei allen Verfahren (P6).
[R2] Für den Lawnmower ist L damit eine Sollgröße. Auch nach der ersten Runde kann der vollständige Sweep
einschließlich des Verbindungsstücks länger als L sein. Maßgeblich sind die gemeinsamen Distanzhorizonte.

Alle Planer, die das UCB-Ziel nutzen, verwenden denselben `kappa_schedule` (κ 3,0 → 0,3).
[R2] Tatsächlich berechnet `apply_cfm_belief.debt_density` nach der ersten Runde ein besuchsabhängiges Ziel.
Für die normierte Besuchsdichte v gilt σ_eff = σ(1−v) und μ_eff = max(μ,0)·[1−0,6v·(1−clip(σ,0,1))].
UCB nutzt μ_eff und die nach unten auf 10⁻⁶ begrenzte σ_eff, normiert auf Maximum 1.
Kandidaten je Runde: N = 16 (P8). `gpgoal`, `tsp_fill`, `smc` und TSVEC/Sun laufen nicht im Hauptsatz,
sondern in E1.4 bzw. als Sensitivität. Begründung: Kosten (Sun 11 s je Mission bei 4 Runden) und bereits bekannte Rolle
(gpgoal = Ausbeutungskontrast, C29). Falls W1 eine weitere Baseline als „vom Gutachter erwartet“ einstuft (z. B. ein
informationstheoretischer IPP-Planer), kommt sie als 15. Verfahren dazu, wenn sie billig ist. Das wird vor dem
Hauptlauf festgelegt.

### Design
- Kernel: RBF (feste Hyperparameter) und Attentive Kernel (AK, 200 Fit-It.).
- Formen: Screening 25 VAL. Bestätigung CONF25 mit reduziertem Satz M1c = {dit630+A25, old500+A25, unet630+A25,
  lin+A100, lawn, igreedy}.
- Seeds: 3 je Form (= 3 Starts, 3 Rausch- und Planer-Ströme).
- Runden: L = 5,0 je Runde (primär, Default des bisherigen Protokolls `run_phase2_pilot.py`/`budget5`). Bewusst nicht
  L = 4,0, bei dem die Netze in alten Screens am besten aussahen. Nominell 12 Runden, D_max = 60 (Lawnmower: 60
  inklusive Anfahrt). **[R1-B1]** Gefahren wird bis D_max erreicht ist (höchstens 20 Runden, siehe P6).
- Missionen im Hauptlauf: 14 × 2 × 25 × 3 = **2 100**.

### Vorab registrierte Endpunkte
- **Primärer Endpunkt RQ1 (Belief-Rekonstruktion, anhaltende Erholung):**
  - Erholungsgrad r(D) = (H_0 − H(D)) / (H_0 − H_ref).
    - H(D) ist die Hellinger-Distanz Wahrheit–Belief am Horizont D (P7).
    - H_0 = H(Wahrheit, Gleichverteilung) ist der Prior.
    - H_ref ist die Hellinger-Distanz nach einer **dichten Referenzvermessung**: Bustrophedon über das ganze Gebiet,
      Bahnabstand 0,05, Länge ≈ 21, Messabstand Δs/2, 3 Rausch-Seeds, Median, je (Form, Kernel).
    - H_ref wird in E1.0 *vor* allen Methodenläufen berechnet und eingefroren.
    - **[R1-M4] Sättigungsprüfung:** E1.0 rechnet zusätzlich eine dichtere Vermessung (Bahnabstand 0,025,
      Länge ≈ 41). Sinkt der Median von H dadurch um mehr als 5 % von (H_0 − H_ref), wird die dichtere Vermessung zur
      Referenz. Diese Entscheidung fällt vor allen Methodenläufen. Der Anteil der Läufe mit r > 1 wird berichtet,
      ebenso r(D_max) je Lauf (damit „knapp verfehlt“ sichtbar wird, **[R1-m6]**).
  - **Erholt bei D\***, wenn r(D) ≥ 0,90 für D\* und für **alle** späteren Horizonte bis D_max gilt (anhaltend).
    Erstes Erreichen ist sekundär.
  - Rechtszensierung bei D_max = 60. Kennzahlen:
    - Erholungswahrscheinlichkeit bis D_max;
    - eingeschränkte mittlere Distanz bis Erholung, RMDT = E[min(D\*, D_max)] (zensierte Läufe zählen mit D_max);
    - Kaplan-Meier-artige Kurven über D und über Runden.
  - Nie wird über erfolgreiche Läufe allein gemittelt.
  - Begründung der Wahl: skalenfrei (pro Form normiert), wahrheitsbezogen, aber erreichbar. Sie belohnt nicht reine
    Ausbeutung wie E_truth (C29). 90 % ist ein üblicher „Großteil erreicht“-Punkt.
- **Sekundäre Endpunkte (registriert):**
  - r-Schwellen 0,75 und 0,95;
  - H(D) und `belief_rmse` an D ∈ {10, 20, 30, 45, 60};
  - KL(truth ‖ belief), erfasste Wahrheitsmasse;
  - E_truth (E_param und E_arclen der gefahrenen Bahn gegen die Wahrheit);
  - `belief_change` und Joint-Informationsgewinn pro Runde, pro Meter, pro Sekunde;
  - realisierte Länge pro Runde, Budgetkonformität, gemessene Planungszeit pro Runde.

### Experimente
| ID | Frage | Inhalt | n | Skript | Akzeptanz |
|---|---|---|---|---|---|
| E1.0 | Referenz für den Endpunkt | dichte Bustrophedon-Vermessung je Form × Kernel × 3 Rausch-Seeds → H_ref eingefroren (`h_ref.json`) | 25 × 2 × 3 (+ CONF25, Stress) | neu `research_2026_12/as_reference.py` | H_ref < H_0 für alle Formen; Spannweite über Rausch-Seeds < 10 % von H_0 − H_ref |
| E1.1 | RQ1.1 Wann erholt? | Hauptlauf M1 (s. o.), Überlebenskurven über D und Runden, je Methode × Kernel | 2 100 Missionen | neu `research_2026_12/run_blind_missions.py` (nutzt `sample_annealed_mission`, `common/belief`, `ak_belief`, `mission_baselines`) | alle 2 100 Missionen vollständig; Erholungsanteil, RMDT, KI berichtet |
| E1.2 | RQ1.2 Informationsgewinn | aus E1.1 plus Replay der Archiv-DBs (nur deskriptiv, ~120 000 Runden, letzte abgeschlossene Runde ≤ D) | wie E1.1 | neu `research_2026_12/belief_metrics.py`, `replay_archive_beliefs.py` | Kurven je Methode × Kernel mit KI; Archiv-Replay stimmt qualitativ mit E1.1 überein oder Abweichung erklärt |
| E1.3 | RQ1.3 Welche Methode in welcher Runde, wie viel Strecke | aus E1.1: Rang und paarweise Differenz von H(D) je Horizont, Distanz bis r = 0,75/0,90/0,95 | wie E1.1 | Analyse `research_2026_12/analyze_e1.py` | Tabelle „bestes Verfahren je Horizont“ mit KI; frühe (D ≤ 15) vs. späte (D ≥ 45) Phase getrennt |
| E1.4 | RQ1.4 Prior oder Verfeinerung? | Faktoriell: Init {dit630, unet630, old500, Strahlen} × K {0, 25, 100} mit Adam; dazu Solver {Adam, TSVEC β = 1 K = 40, Sun K = 60} für Init {dit630, Strahlen} bei je K; Aufschlüsselung nach Runde (1–3 / 4–8 / 9–12), Familie, Kernel | 12 Init×K-Zellen + 4 Solverzellen; 7 davon stecken schon in E1.1, neu sind 9 Zellen × 150 = 1 350 Missionen | wie E1.1 | Interaktion Init × K geschätzt (Differenz der Differenzen mit KI); Aussage „Nutzen aus Prior / aus Verfeinerung / beidem“ je Kernel |
| E1.5 | Hindernisse | Layout `dice6` (vorhanden in `workspace_obstacles`), Satz M1c, Stufe S2 für Netze | 25 × 3 × 2 × 6 = 900 | wie E1.1 mit `--obstacles dice6` | Zulässigkeit 100 % oder Ausfälle gezählt; Endpunkt wie E1.1 |
| E1.6 | Bestätigung | CONF25, M1c plus zwei Roharme gemäß #45 vom 21.12. | 25 × 3 × 2 × 8 = 1 200 | wie E1.1 | primäre Kontraste mit gleichem Vorzeichen, Effekt im 95-%-KI des Screenings oder Abweichung diskutiert |
| E1.7 | OOD | Stressset 126, Satz M1c, 1 Seed | 126 × 1 × 2 × 6 = 1 512 | wie E1.1 | Kennzahlen je Stressfamilie; Fehlschläge gezeigt |
| E1.8 | GP-konsistente gierige Baseline (22.12., #96) | VAL, `gpmi1` und explorativ `gpmi4` | 25 × 3 × 2 × 2 = 300 | wie E1.1, 2,4 h | `gpmi1` gegen `igreedy`, dit630@0, dit630+A25; RMDT90 und mittleres H, je sechs Tests mit Holm |

**Sensitivität (eine Größe zur Zeit, Satz M1c, 25 VAL × 3 Seeds × 2 Kernel = 900 Missionen je Stufe):**
- S1: L ∈ {3,0, 4,0, 6,1}.
- S2: RBF-Längenskala × {0,5, 2}, nur RBF (450 je Stufe).
- S3: Kandidaten N ∈ {4, 64} (N = 1 steckt in E2).
- S4: ODE-Schritte ∈ {4, 32} für die Netze.
- S5: Seeds +2 (5 insgesamt) für den primären Kontrast, falls die Eskalationsregel (§6) greift.
- S6: wahrheitsbedingter Start (alter Pilot-Modus), markiert.
- S7: Messrauschen σ × {0,5, 2} bei festem GP-Rauschen (Fehlspezifikation). **[R1-M1]** jetzt optional.
- S8: κ-Zeitplan fest κ = 1.

### Primäre Kontraste RQ1 (Familie F1, Holm, 10 Tests)
Statistik: Differenz der RMDT, zuerst pro Form über 3 Seeds gemittelt, dann Wilcoxon über 24 VAL-Dichten bzw. 25 CONF25-Dichten (§5).
Effekt: Median der gepaarten Differenzen mit formgeclustertem Bootstrap-95-%-KI.
Je Kernel (RBF, AK):
1. `dit630+A25` vs `lin+A100` (gelernter Prior + kurze Verfeinerung vs naiver Start mit 4× Iterationen)
2. `old500+A25` vs `lin+A100` (Nutzerwahl U-Net)
3. `lin+A100` vs `lawn` (Ergodik ohne Lernen vs klassische Abdeckung)
4. `dit630+A25` vs `lawn`
5. `dit630+A25` vs `igreedy` (gelernt-ergodisch vs informationsgierig)

Alles andere aus E1 ist explorativ, z. B. unet630 vs old500, roh vs verfeinert, Sun/TSVEC. Es wird trotzdem mit KI
berichtet, aber ohne Signifikanzanspruch.

---

## 2. RQ2 Wert des gelernten Priors (bekanntes Ziel, kein Sensing)

### Inits
- Gelernt: old500, dit630, unet630, selfsup. Pilotmodelle unet2@13 320 und DiT-6@9 990 laufen klar markiert als
  „kurz trainierte Piloten, 1 Seed“ mit, über den Stage-A-Code im Worktree. Falls das technisch hakt, nur in E2.1.
- Naiv:
  - gerade Linie / bester von 16 Strahlen (`linear_ray_path`);
  - Random Walk;
  - `tsp_fill` (informierte Init: TSP durch Maxima der Wahrheit, budgetgefüllt) als fairer informierter Gegner zu C3;
  - Lawnmower.
- Lehrer: Die Lehrerbahnen der 25 Validierungsformen aus `ergodic_dataset_775.db` (SVGD-Ground-Truth). Verglichen wird
  nur, wo Dichte *und* Start übereinstimmen, mit dem echten Nenner (Zahl der passenden Paare wird genannt).

### Design
25 VAL × 3 Starts (P3) × Inits × Pool {1, 16}. Bestätigung CONF25 mit eingefrorener Konfiguration, OOD Stress 126 × 1 Start.

### Vorab registrierte Endpunkte
- **RQ2.1 primär:** Abstand zum Best-known-Wert der Rohausgabe auf Stufe S1, log(E_arclen(S1)/R\*_arclen), N = 1.
  Sekundär: dasselbe für E_param, S0, N = 16, Startfehler, Länge, Glattheit.
- **RQ2.2 primär [R1-B2]:** Iterationen bis 1,5 × R\* (E_arclen), Adam-SVGD β = 100, **Ensemble N = 16 je Init**
  (16 Netzstichproben bzw. 16-Strahlen-Fächer bzw. 16 Random Walks; `tsp_fill` und Lawnmower sind deterministisch und
  bekommen 16 Kopien mit Rauschen aus dem `solver`-Strom auf den Kontrollpunkten ab Index 1, σ = 0,01.
  Der Startpunkt bleibt fest).
  Kennzahl je aufgezeichneter Iteration: bestes E_arclen im Ensemble (bei bekanntem Ziel ist die Auswahl nach dem
  wahren Ziel zulässig).
  - Zensiert bei 1000 It. (Adam, TSVEC) bzw. 600 (Sun, wie die Ground-Truth).
  - Sekundär:
    - N = 1 „ohne Stein-Wechselwirkung“ (gebündelt mit ausgeschaltetem Kernel, P8);
    - Schwellen 2× und 1,1×;
    - gemessene Zeit bis Schwelle inklusive Inferenz;
    - Endqualität bei festem Budget {25, 100, 1000};
    - Ausfallrate (nie ≤ 2× R\*).
- **RQ2.3:** Nettonutzen nach Inferenzkosten = gemessene end-to-end-Zeit bis 1,5 × R\* (gelernt) minus naiv. Dazu
  Anteil der Formen, bei denen ein naiver Start gleich gut ist (|log-Verhältnis| < log 1,1).
- **RQ2.4:** Verhältnis Ruck-RMS (konstante Geschwindigkeit) nach/vor Verfeinerung je Solver; Krümmung p95;
  Randkontakte.

### Experimente
| ID | Frage | Inhalt | n | Skript | Akzeptanz |
|---|---|---|---|---|---|
| E2.0 | Referenz | Best-known R\* je (Form, Start, Metrik) nach P9, plus Stabilitätscheck | 25 × 3 × 2 Metriken (+ CONF25, Stress) | neu `research_2026_12/build_reference.py` (nutzt `AdamSvgd`, `run_phase1_init_sensitivity`-Logik) | Stabilitätscheck bestanden oder Budget angehoben; R\* je Zelle gespeichert |
| E2.1 | Rohqualität | alle Inits × Stufen S0/S1 × N {1, 16}; Metriken P12 | 25 × 3 × ~11 Inits × 2 | neu `research_2026_12/run_prior_quality.py` | Tabelle und Panel; Abstand zu R\* mit KI je Init |
| E2.2 | Konvergenz | Inits {4 Netze, Strahl, bester Strahl/16, RW, tsp_fill} × Solver {Adam β = 100, TSVEC β = 1, Sun} × voller Iterationsverlauf (aufgezeichnet bei 0, 5, 10, 25, 50, 100, 200, 500, 1000) | 25 × 3 × 8 × 3 | wie E2.1 | Anytime-Kurven, Iterationen bis 2×/1,5×/1,1×, Ausfallrate, je Solver getrennt |
| E2.2T | gemessene Zeit | end-to-end an Budgets {0, 25, 100, 500}, N = 16 (wie primär) und N = 1, **[R1-M1]** 3 Wiederholungen, 10 Formen × 1 Start (Zeit ist kein formbezogener Inferenz-Endpunkt); validiert die geschätzten Zeitkurven aus E2.2 | 10 × 8 × 4 × 3 Solver | neu `research_2026_12/time_end_to_end.py` (Basis: `bench_cells.py`) | Abweichung geschätzt/gemessen ≤ 15 % oder nur gemessene Punkte |
| E2.3 | OOD und Hindernisse | E2.1/E2.2 (nur Adam und TSVEC) auf Stress 126 × 1 Start; Hindernisse: `narrow_gate`, `diagonal_barrier`, `u_trap` (aus Phase 1.3) und `dice6` auf 25 VAL mit S2 | 126 × 8 × 2; 25 × 4 Layouts × 8 | wie E2.1 | je Familie bzw. Layout: Abstand, Zulässigkeit, Korrekturkosten |
| E2.4 | Glattheit | aus E2.1/E2.2: vor/nach Verfeinerung je Solver | — | Analyse | Verhältnisse mit KI je Solver; Aussage zu C23/C24 |
| E2.5 | Bestätigung | CONF25, eingefrorene Konfiguration, Inits {4 Netze, bester Strahl, tsp_fill} × Adam/TSVEC | 25 × 3 × 6 × 2 | wie E2.1 | primäre Kontraste mit gleichem Vorzeichen |
| E2.6 | ODE-Schritte und Pools | Schritte {4, 8, 16, 32, 100} × N {1, 4, 16, 64}, Netze dit630/unet630/old500, Adam K {0, 25} | 25 × 1 Start | wie E2.1 | prüft C9 gepaart; liefert die eingefrorene Poolgröße für E6 |

### Primäre Kontraste RQ2
- **Familie F2a (Rohqualität, 3 Tests):** jeweils old500@S1, dit630@S1, unet630@S1 vs `tsp_fill`. Endpunkt
  log(E_arclen/R\*), N = 1, pro Form über 3 Starts gemittelt.
- **Familie F2b (Konvergenz, 9 Tests):** {old500, dit630, unet630} vs 16-Strahlen-Fächer (Ensemble, **[R1-B2]**
  statt „bester Strahl/16“ als Einzelinit), Endpunkt Iterationen bis 1,5 × R\* (N = 16, bestes Mitglied), je Solver
  {Adam, TSVEC, Sun}. Zensierte Läufe gehen mit dem Zensurwert ein (RMST-Logik).
- **Familie F2c (Glattheit, 3 Tests):** Ruck-Verhältnis nach/vor Verfeinerung für dit630 je Solver gegen 1.

---

## 3. RQ3 Validierung (15 Prüfpunkte aus `01_evidence_map.md` §2)

| ID | Aussage(n) | Methode | GPU | Wo |
|---|---|---|---|---|
| E3.1 | C1 (25 It. schlagen lintsvec@500 auf 30 % kürzeren Bahnen) | Re-Analyse `showcase25_L40_with_isvgd.db` read-only, gepaart pro Form; E_truth bei gleicher Länge durch Kürzen der Segmente auf die kürzere Bahn | nein | `research_2026_12/rq3/` |
| E3.2 | C3 (0 It. 15× besser) | Re-Analyse `s7_gt_bud_it0`; Nenner `tsp_fill` und optimierte Linie; NORM klären (Code von E_truth) | nein | dto. |
| E3.3 | C4/C5/C6/C28 (Budget-Artefakt) | Re-Analyse `s0`/`s1`/`s13`–`s15` und `budget5`: realisierte Längen, Metriken bei gemeinsamer kumulierter Distanz (letzte Runde ≤ D); Widerspruch L = 5 erklären (`select_prefix`, Iterationen) | nein | dto.; danach durch E1.1/S1 neu geprüft |
| E3.4 | C17 (unet2 = dit630 nach 20 Epochen) | gepaarter Test auf vorhandenen CSVs; danach E2.1 mit Piloten | nein / klein | dto. |
| E3.5 | C7/C8 (unet630 vs old500) | Re-Analyse aller DBs mit beiden Modellen, gepaart pro Basisform, Holm über DBs; dazu E1/E2 | nein | dto. |
| E3.6 | C9 (16 Schritte reichen) | Phase-0-CSV gepaart; E2.6 | klein | dto. |
| E3.7 | C11–C13 (Phase 2) | nicht re-analysierbar (TCS, ungepaartes Rauschen) → E1.1/E1.4 | — | E1 |
| E3.8 | C14 (E_param ≠ E_arclen) | Phase-1-Rohdaten, Spearman pro Form mit Bootstrap-KI; Herkunft 0,16–0,33 vs 0,03–0,25 klären | nein | dto. |
| E3.9 | C15/C16 | Phase-1-Neulauf vom 16.12. auswerten; danach E2.2 | nein | dto. |
| E3.10 | C18 (gleiche Rechenzeit) | E2.2T gemessen; modellierte Kurve nur validieren | über E2.2T | E2 |
| E3.11 | C19/C20 | vorhandene `round_target_study`-Ausgaben re-analysieren; Ziele aus Netz-Missionen in E1.1 gegenprüfen | nein | dto. |
| E3.12 | C23/C24 | E2.4 | — | E2 |
| E3.13 | C26 | E2.0 | — | E2 |
| E3.14 | C29 | jede E1-Tabelle mit E_truth und Belief-Fehler nebeneinander | — | E1 |
| E3.15 | C21/C22/C25/C27/C30 | Zitat und Einordnung, Neulauf nur bei Widerspruch zu E1/E2 | — | Bericht |

- Status je Aussage: bestätigt / abgeschwächt / widerlegt / nicht prüfbar, mit Evidenz.
- **Familie F3:** alle Prüfpunkte mit inferenzstatistischem Test, voraussichtlich E3.1–E3.6 und E3.8, 7 Tests, Holm.

---

## 4. W6 neue Varianten (Rahmen, Auswahl nach W1)

Höchstens 3 Varianten. Jede bekommt *vor* dem Lauf in `decisions.md`: Hypothese, primären Endpunkt, Akzeptanz,
Kosten. Ablauf: Screening auf 25 VAL, Einfrieren (P2), Bestätigung auf CONF25. Kandidaten aus der bisherigen Evidenz:
- V1 **Best-of-N nach E_arclen**:
  - H: N = 16 senkt log(E_arclen/R\*) roh um ≥ 20 % gegenüber N = 1.
  - Endpunkt wie F2a; Kosten gering (Daten aus E2.6).
- V2 **Few-step-Integrator** (Heun/Midpoint bei 4–8 Schritten vs Euler 16):
  - H: gleiche Rohqualität (|Δ| < 5 %) bei ≤ 50 % Inferenzzeit.
  - Kosten ~1 h.
- V3 **Belief-Guidance beim Sampling** (vorhandenes `belief_guidance.py`) oder kürzere Verfeinerungspläne:
  - H: Bei RQ1 sinkt die RMDT um ≥ 10 % gegenüber `dit630+A25` bei gleicher gemessener Planungszeit.
  - Kosten ~5 h.

Endgültige Wahl in W1b (Rangliste), protokolliert.

**[W1b] Ergebnis der Wahl:** V1 (Best-of-N, plus Kontrast bei gleicher gemessener Wanduhrzeit), **V2 ersetzt** durch
„billigere Inferenz bei gleicher Qualität“ (CFG = 1 + gecachte Konditionierung; Heun/Midpoint sind durch Stage A
bereits negativ getestet), V3 (Belief-Guidance, β = 1 fest, β = 0 als Kontrolle). Hypothesen, Endpunkte und Kosten:
`03_related_work.md` §6.6; Begründung: `decisions.md` (2026-12-19, W1b).

---

## 5. Statistik (für alle Experimente)

- **Einheit** ist die Basisform (24 VAL-Dichten, 25 CONF, 126 Stress). Bei VAL zuerst nach Originalname und Seed/Start paaren, dann die Namensmittel von `A` und `greek_upper_0` vor Bootstrap und Tests gleichgewichtet zusammenfassen. Alle 25 Namen in Tabellen und Panels zeigen. Bei Archiven die Dichtegleichheit separat prüfen. Seeds und Starts werden *innerhalb* einer Form gemittelt,
  bevor getestet wird (keine Pseudoreplikation, §3a.8). Bei Stress zusätzlich Cluster nach Familie für das Bootstrap.
- **Effekt:** Median der gepaarten Differenzen (bzw. log-Verhältnisse) mit formgeclustertem Bootstrap-95-%-KI,
  10 000 Wiederholungen, Perzentil.
- **Test:** Wilcoxon-Vorzeichen-Rang auf den pro Form aggregierten Differenzen, zweiseitig. Bei n ≤ 10 (z. B. einzelne
  Familien) nur deskriptiv mit Hinweis.
- **Holm** innerhalb jeder Familie F1 (10), F2a (3), F2b (9), F2c (3), F3 (7). Bestätigung (E1.6, E2.5) testet dieselben
  Kontraste einseitig in der Richtung des Screenings. **[R1-m3]** Holm gilt auch innerhalb der Bestätigungsfamilie
  (bei 10 Tests wäre eine zufällige „Bestätigung“ sonst wahrscheinlich); unkorrigierte p-Werte werden zusätzlich
  genannt. [R2] VAL-Median null bedeutet keine gerichtete Hypothese. Diese Position bleibt mit p = 1
  in der Holm-Familie und gilt als nicht richtungsprüfbar. Die zweiseitigen Tabellen bleiben als eigene
  Auswertung erhalten. F1-raw folgt der separaten Präregistrierung vom 21.12. (#45).
- **Überlebensdaten:** Erholungsanteil mit Wilson-KI auf Formebene (Form gilt als erholt, wenn ≥ 2 von 3 Seeds
  erholt sind; außerdem der Seed-Anteil mit Cluster-Bootstrap). RMDT statt Median-Zeit, weil Zensur häufig sein kann.
- **Äquivalenz:** Wo „kein Unterschied“ behauptet werden soll, nur mit vorab genannter Marge: ±10 % für log-Verhältnisse,
  ±2 Distanzeinheiten für RMDT. Sonst heißt es „kein Nachweis eines Unterschieds“.
- **Effektgröße** zusätzlich als Anteil der Formen, in denen A besser als B ist (mit KI).

---

## 6. Rechenplan

### Ursprüngliche Kostenplanung (aus `bench/bench_cells.csv`, gemessen, mit Aufschlägen)
- Mission mit 4 Runden, Mittel über 6 gemessene Methoden: RBF 3,4 s, AK 6,4 s.
- Für 12 Runden wegen wachsender GP-Daten: RBF ×3 ≈ 10 s, AK ×4 ≈ 25 s (überlinear angesetzt). Mittel ≈ 17 s je Mission.
- Dazu P5 (feste Messabstände; ähnliche Beobachtungszahl wie bisher), Speicherung der Beobachtungen und Replay der
  Horizonte (RBF-Cholesky bis ~800 Punkte, 60 Horizonte: grob 2–5 s je Mission). Ansatz: **20 s je Mission**,
  dazu 50 % Reserve.

| Block | Missionen / Zellen | geschätzt (mit 50 % Reserve) |
|---|---|---|
| E1.0 Referenzvermessung | 25 × 2 × 3 (+ CONF/Stress) | 0,3 h |
| E1-Pilot (3 Formen × M1 × 2 Kernel × 1 Seed) | 84 | 0,7 h |
| E1.1 Hauptlauf | 2 100 | 17,5 h |
| E1.4 zusätzliche Zellen (inkl. Sun, ~35 s je 12-Runden-Mission) | 1 350 | 12 h |
| E1.5 Hindernisse | 900 | 7,5 h |
| E1.6 CONF25 | 900 | 7,5 h |
| E1.7 Stress | 1 512 | 12,5 h |
| Sensitivität, 1. Priorität: S1 Budget (3 Stufen), S3 Kandidaten (2) | 4 500 | 37,5 h |
| Sensitivität, 2. Priorität: S2 Längenskala (2 × 450), S4 ODE-Schritte (2) **[R1-M1]** | 2 700 | 22,5 h |
| S5/S6/S7/S8 (bedingt bzw. optional) | ~4 500 | 37,5 h (optional) |
| 3D-Erweiterung **[R1-m5]**: M1c auf der 3D-Ebene (`mission_plane3d.py`), 25 Formen × 1 Seed × 2 Kernel | 300 | ~4 h (optional, nach Kalibrierung) |
| E2.0 Referenz + Stabilität (8 getrennte Neustarts je Zelle, **[R1-B2]**) | 75 × 2 × 8 Läufe + Check | 1 h |
| E2.1/E2.2 **[R1-M1]**: 75 × 8 Inits × (Adam 2,5 s + TSVEC 2,7 s + Sun 24 s je 16er-Ensemble) ≈ 4,9 h je Gewichtung, dazu N = 1 gebündelt | 75 × 8 × 3 Solver | 8 h |
| E2.2T gemessene Zeit **[R1-M1]** | [R2] 10 × 8 × 2 Pools × 4 Budgets × 3 Solver × 3 Wiederholungen | 2 h (ursprünglich) |
| E2.3 OOD + Hindernisse | — | 2,5 h |
| E2.5/E2.6 | — | 2 h |
| E6 Varianten | 3 × (Screening + CONF) | 10 h |
| **Summe Pflicht** (beide Sensitivitäts-Prioritäten, ohne optional) | | **≈ 144 h GPU** (R1; vorher ≈ 151 h nachgerechnet, im Entwurf „≈ 155 h“) |

[R2] Die damaligen Pflichtzeilen ergeben 143,5 h. Die Tabelle ist keine aktuelle Restzeitprognose.
E1.1 benötigte ca. 19 h, E2.1/E2.2 6 h 49 min und E2.2T 3 h 10 min einschließlich Aufwärmen.
E1.6 umfasst inzwischen 1 200 Missionen, E1.4 1 650 und E1.5 1 200. Für die weitere Reihenfolge gelten
die Entscheidungen vom 22.12. zu #70, #71 und #76 sowie die Verlängerungsregel [U-1].

Ursprüngliche Kalkulation vom 21.12. bis 29.12. ≈ 9 Tage × ~20 h ≈ 180 h serielle GPU-Zeit (ein Job zur Zeit). Die Pflicht passt
knapp. **[R1-B1]** Das Fahren bis D_max (bis zu 20 Runden für kurze Fahrer) kostet geschätzt ≈ 10 % mehr je Mission;
das deckt die 50 % Reserve. Deshalb gilt die Reihenfolge: E1.1 → E2 → E1.6 → E1.4 → E1.5 → Sensitivität 1. Priorität → E1.7 → E6 →
Sensitivität 2. Priorität → optional. ~~Was am 29.12. nicht begonnen ist, wird im Abschlussbericht als „nicht gelaufen“
geführt. Die Neukalibrierung nach dem Pilot (Regel 1) kann die Reihenfolge nicht ändern, nur kürzen.~~

**[U-1] Nutzeranweisung vom 19.12.2026 abends (bindend, ersetzt alle Kürzungsregeln):** Kein geplantes Experiment
(Pflicht, Sensitivität, optional, Seeds) wird wegen GPU-Zeit oder Plattenplatz gestrichen, gekürzt oder abgewertet. Passt
der Kalender nicht, wird er verlängert; die Synthese rückt nach. Die Reihenfolge oben bleibt als Priorität bestehen, die
optionalen Blöcke (S5–S8, 3D) laufen danach ebenfalls. Dazu kommt W8 (Architekturstudie, Auftrag §5a, ≈ 25–30 h Screening
+ ≈ 150 h volle Budgets), verschränkt mit RQ1/RQ2. Neue Summe: ≈ 150 h (RQ1/RQ2 Pflicht inkl. R*-Eskalation) + ≈ 42 h
(optional) + ≈ 180 h (W8) ≈ **370 h GPU seriell**, bei ≈ 20 h/Tag ≈ 19 Tage ab 20.12. Parallele Shards (Messung in
`decisions.md`, 20.12.) können das verkürzen.

### Kalender
| Datum | Agentenarbeit | GPU |
|---|---|---|
| 19.–20.12. | W0c (dieser Plan), W0d Review, W1a/W1b Literatur, W2a Testaudit | frei bzw. kleine Selbsttests |
| 20.–21.12. | W3-0 Bibliothek + Review; W3-1 Missionsrunner (P3–P6, P11) + Review; W4-0 RQ2-Runner + Referenz + Review; CONF25-Generator; E3.x Re-Analysen (CPU) | E1.0, E2.0 (nach Code-Review) |
| 21.12. | Pilot auswerten, Kosten neu kalibrieren, Plan ggf. anpassen (protokolliert) | E1-Pilot, E2.1/E2.2 |
| 22.–24.12. | E2-Auswertung, Zwischenbericht RQ2, RQ3-Re-Analysen | E1.1 (abgekoppelt, ~18 h), dann E1.4 |
| 24.–26.12. | E1-Auswertung, Result-Review RQ1-Kern | E1.5, E1.6, E2.3, E2.5, E2.6 |
| 26.–29.12. | W6-Auswahl und -Auswertung, Sensitivitätsanalyse | Sensitivität S1–S4/S7, E1.7, E6 |
| ~~30.12.–02.01.~~ | ~~reserviert: Result-Reviews, Synthese, Final-Review~~ | (ersetzt durch [U-1], siehe unten) |

**Kalender nach [U-1] (Stand 20.12., ersetzt die Zeilen ab 22.12.):**

| Datum | Agentenarbeit | GPU (ein Job bzw. gemessen schnellere parallele Shards) |
|---|---|---|
| 20.–21.12. | E1-Auswertungsskript (`analyze_e1.py`), W8.0 Plan + Präregistrierung, W8.1 Trainingsharness + Review | E1.1 (ein Prozess; zwei Shards gemessen, kein Gewinn), dann E2.1/E2.2 (gekettet), E2.2T |
| 22.–25.12. | E1.1-/E2-Auswertung, Zwischenberichte, W8-Kandidaten implementieren + Review | E1.6, E1.4, W8-Screening verschränkt |
| 26.–30.12. | RQ1-Kern-Review, W8-Screening auswerten, Auswahl einfrieren | E1.5, Sensitivität 1. Priorität, E2.3/E2.5/E2.6, W8 volle Budgets (Start) |
| 31.12.–07.01. | Sensitivität, W6, E2.7, W8-Lernkurven | W8 volle Budgets (≥ 3 Seeds), E1.7, E6, Sensitivität 2. Priorität |
| 08.–10.01. | W8-CONF25-Bestätigung, Downstream-Check in RQ1/RQ2 | optionale Blöcke S5–S8, 3D, Nachläufe |
| 11.–14.01. | **reserviert:** Result-Reviews, `07_architecture_study.md`, `99_abschlussbericht.md`, Final-Review | nur Nachläufe aus Review-Befunden |

**Fortschreibung W8 (20.12., 03:50, nach `06_w8_plan.md` §7):** W8 ist auf ≈ 225 GPU-h veranschlagt (Screening ≈ 46,
volle Budgets ≈ 167, Auswertung und Downstream ≈ 12), mehr als die ≈ 180 h oben. Die Termine verschieben sich: Backbone-Screening ab ≈ 23.12. (nach
der E2.7-Bestätigung, abwechselnd mit E1.6/E1.4), R einfrieren ≈ 26.12., Auswahl einfrieren ≈ 28.12., volle Budgets
29.12.–09.01., CONF25 und Downstream 10.–12.01., reserviert für Reviews und Synthese **13.–16.01.2027** (statt 11.–14.01.).
Geteilte Sampler- und Registry-Dateien werden für W8 erst geändert, wenn keine RQ1/RQ2-Läufe mit gelernten Planern mehr
fortgesetzt werden müssen (`decisions.md`, W8-Präregistrierung Punkt 10).

**Fortschreibung 27.12., 04:40:** Pflicht, Bestätigung und W6 sind gerechnet. Offen sind rund 320 GPU-h: Zusatzläufe
≈ 123 h und W8 ≈ 186 h Volltraining plus ≈ 10 h Auswertung. Das ergibt bei durchgehender Nutzung ein Ende der
Rechnungen um den **10.01.2027**. CONF25, Downstream und Synthese bleiben bei 10.–16.01. Reihenfolge und Rechnung stehen
in `decisions.md`, 27.12. 04:40. Zum 01.01. entsteht ein vollständiger Zwischenstand von `99_abschlussbericht.md`.

Der Kalender wird bei jeder Kalibrierung fortgeschrieben; verschoben wird das Ende, nicht der Umfang.

### Abbruch- und Eskalationsregeln
1. **Pilot-Kalibrierung:** Liegt die gemessene Zeit je Mission > 2× über 20 s, ~~werden zuerst die optionalen Blöcke
   gestrichen, dann die Sensitivität auf S1 (Budget) und S3 (Kandidaten) reduziert~~ **[U-1]** wird der Kalender
   verlängert (keine Streichung). E1.1, E1.6 und E2 laufen zuerst.
2. **Horizont:** Erholen sich im Pilot über *alle* Methoden < 30 % der Läufe bis D_max = 60, wird D_max vor dem Hauptlauf
   auf bis zu 100 (20 Runden) erhöht. Die Schwelle r ≥ 0,90 bleibt fest. Das wird protokolliert, die Pilotdaten
   gehen nicht in die Hauptanalyse ein.
3. **Seeds:** Kreuzt das KI eines primären F1-Kontrasts die Null bei |Median-Effekt| > 5 % der RMDT des Vergleichsverfahrens,
   laufen 2 weitere Seeds für die beiden beteiligten Verfahren (S5). Das wird als Eskalation berichtet. Die Analyse
   erfolgt dann über 5 Seeds, Holm bleibt unverändert.
4. **Ausfälle:** Scheitert ein Verfahren in > 10 % der Missionen (Exception, NaN, unzulässig), ist das ein Befund. Die
   Missionen werden nicht still verworfen, sondern als „nicht erholt“ zensiert und separat gezählt.
5. **Rechenlauf-Hygiene:** Jeder Lauf > 20 min über `relay_detach.py` mit `--max_minutes` und Resume über den Fingerprint.
   Davor `nvidia-smi`, laufende Python-Prozesse und frische Dateien prüfen. Nie zwei GPU-Jobs gleichzeitig.
6. **Kein Nachschärfen:** Nach Sicht auf E1.1-Ergebnisse werden Endpunkt, Schwelle, Kontraste und Holm-Familien nicht
   mehr geändert. Neue Ideen laufen als explorativ.

### Plattenbudget
- Frei bei Messbeginn: 52,7 GiB.
- Pro Mission (12 Runden): Beobachtungen (~800 × 4 float32 ≈ 13 KB), μ/σ je Runde (2 × 64² float16 = 16 KB × 12),
  Segmente, Kennzahlen: **≈ 250 KB**. Summe Pflichtläufe (~14 000 Missionen) ≈ 3,5 GB. E2 mit Iterationsverläufen ≈ 1 GB.
- ~~Obergrenze für dieses Programm: 10 GB. Unter 20 GiB frei startet kein neuer Lauf, unter 15 GiB bricht ein laufender
  Lauf nach dem nächsten Checkpoint ab.~~ **[U-1]** Keine Obergrenze, nichts wird wegen Platz übersprungen. Fällt C: unter
  25 GB frei, wird zuerst Platz geschaffen: alte, von keinem Experiment dieses Programms gelesene Projektdaten nach
  `G:/Master_thesis_archive/<gleicher relativer Pfad>` kopieren, Größe und SHA-256 je Datei prüfen, dann im Projekt
  löschen und `MOVED_TO_G.txt` hinterlassen (Nutzer-Dateiregel; außerhalb des Projekts nie löschen, auf G: nie
  überschreiben). Kandidaten in `speicher_kandidaten.md`.
- Rohdaten bleiben git-ignoriert. Ins Repo kommen nur aggregierte CSV, Abbildungen und Manifeste.

---

## 7. Benötigter neuer Code (→ Teilaufgaben)

1. **W3-0** (vorhanden als #9): `ro_db`, `fingerprint`, `rng_streams`, `horizons`, `belief_metrics` (genau nach P7,
   Joint-Informationsgewinn für beide Kernel aus gespeicherten Hyperparametern), `recovery` (P-Endpunkt RQ1 mit r(D),
   anhaltend, zensiert, RMDT), `stats` (§5).
2. **W3-1 Blinder Missionsrunner** `run_blind_missions.py`:
   - P3–P6 umsetzen: gemeinsamer Start, Lawnmower-Anfahrt, getrennte Ströme, Messungen in festem Δs, Speicherung von
     Beobachtungen (x, y, Wert, kumulierte Distanz), Hyperparametern pro Runde, realisierter Länge, gemessener Zeit.
   - Satz M1, Kernel, Hindernisse, CONF/Stress-Formen, `--max_minutes`, Resume über Fingerprint.
   - Wiederverwendung von `sample_annealed_mission`-Bausteinen statt Kopie.
   - Tests: identisches Rauschen bei identischem Layout, Lawnmower-Länge inklusive Anfahrt, Δs-Messabstand,
     Fingerprint-Ablehnung.
3. **W3-1h** `as_reference.py` (E1.0) und Horizont-Replay (P6).
4. **CONF25-Generator** `confirm_shapes.py` mit Disjunktheitsprüfung (P1).
5. **W4-0 RQ2-Runner**: `build_reference.py` (E2.0), `run_prior_quality.py` (E2.1/E2.2/E2.3/E2.6, Stufen S0–S3, Pools),
   `time_end_to_end.py` (E2.2T).
6. **Analyse:** `analyze_e1.py`, `analyze_e2.py`, `rq3/*.py` (Re-Analysen, read-only).
7. Jedes Code-Bündel bekommt vor dem teuren Lauf ein Implementierungs-Review durch einen anderen Agenten (§3a.2).
8. **[R1] Zusätzliche Tests aus dem Review:**
   - W3-1: Eine Mission mit absichtlich kurzen Runden fährt bis D_max weiter (B1); der Lawnmower nutzt
     `lawnmower_round_fn` mit Anfahrt in Runde 1 (M3); der Sensor ist ein Punktsensor mit Δs-Abstand (M2).
   - W4-0: Gebündelte N = 1-Läufe mit ausgeschaltetem Kernel sind gleich zu Einzelläufen (B2); Sun-Kopplung geklärt;
     Neustarts von R\* laufen getrennt.

---

## Änderungen nach Review W0d (Runde 1, 2026-12-19)

Quelle: `reviews/plan_review_r1.md` (Selbstprüfung des Autors). [Unabhängige Verifikation W0d-2](reviews/plan_review_r2.md) am 22.12.

| Befund | Änderung | Stelle |
|---|---|---|
| B1 D_max nicht für alle erreichbar | Fahren bis D_max (≤ 20 Runden), κ = 0,3 ab Runde 13, administrative Zensur gezählt | P6, RQ1-Design |
| B2 SVGD koppelt Batch-Kandidaten | Ensembles je Init-Typ getrennt; N = 1 nur mit Kernel aus gebündelt; RQ2.2 primär N = 16; F2b gegen 16-Strahlen-Fächer; R\*-Neustarts getrennt | P8, P9, RQ2.2, F2b |
| M1 Kosten E2.2/E2.2T unterschätzt | E2.2 8 h, E2.2T 10 Formen × 3 Wdh. (2 h), S7 optional | §6 |
| M2 Sensormodell mehrdeutig | Punktsensor, σ = 0,05, GP-Rauschen 0,05, ℓ = 0,08 | P5 |
| M3 Lawnmower unbestimmt | `lawnmower_round_fn(sweep_len=L)`, Anfahrt in Runde 1 | RQ1 Methoden |
| M4 H_ref-Sättigung ungeprüft | dichtere Vergleichsvermessung, 5-%-Regel, Anteil r > 1 | RQ1 Endpunkt |
| m1–m7 | AK-Replay-Toleranz, AK-Informationsgewinn mit Hyperparametern der Runde t, Holm in der Bestätigung, Reproduzierbarkeit, 3D optional, r(D_max) berichten, Kostenplausibilität (keine Änderung) | P6, P7, §5, P11, §6 |

## Ergänzung vom 19.12.2026 · RQ2.5 / E2.7 · Welche Solverfehler mindert der Prior?

Stand 20.12. vor VAL-Auswahl. Die [Quellenmatrix und Präzisierungen für #25](reviews/e2_7_protocol_r1.md) sind Teil dieses Protokolls. Insbesondere gelten der Zulässigkeitsfilter für R_frozen, dieselbe Kandidaten-ID für Vorher/Nachher und die getrennte Prüfung eines vorab festen Zeitbudgets. Die sechs primären Vergleiche bleiben unverändert. Modellübergreifend geprüft am 20.12. ([#40](reviews/e2_7_protocol_review_claude_r1.md)), mit zwei bindenden Ergänzungen. Die Deadline beträgt 1,10 × VAL-Median der Baseline bei 100 Schritten, und der Anteil der CONF25-Baselinepaare über der Deadline wird berichtet (über 10 % nur deskriptiv). Bei Sun ist der E_param-Ausfall Pflichtangabe; widerspricht er E_arclen, wird keine Minderung für Sun behauptet.

Vor Bestätigung für jede Hypothese Primärquelle mit genauer Fundstelle, ursprünglichem Solver, Fehlerbeobachtung und Übertragbarkeit in einer Tabelle prüfen. Bis dahin sind die folgenden Kriterien eigene Hypothesen. Getestet werden die lokalen 2D-Implementierungen Adam-SVGD, TSVEC und Sun, mit Hindernissen nur die ersten beiden. Keine Übertragung auf SE(3), andere Solver oder Literaturbefunde ohne Reproduktion.

- E2.1–E2.4 wiederverwenden. Pro Solver auf VAL bei N=16 je eine konventionelle Initialisierung (Strahlen, RW, TSP, Lawn) und ein Hauptnetz nach geringster formgewichteter Ausfallrate bei 100 Schritten wählen. Gleichstand nach Median E_arclen/R_frozen, dann alphabetisch. Vor CONF25 Methoden, Zeitbudgets und Auswertung einfrieren. Alle Methoden auf VAL ausweisen. Identische Formen, Starts und drei Seeds je Paar. Für Raten zuerst je unabhängiger Dichte mitteln.
- Primärer Ausfall bei 100 Schritten ist ein unzulässiger Gewinner oder E_arclen > 2 R_frozen. Ohne zulässige Referenz nur Zulässigkeit separat auswerten, fehlende Paare je Stratum zählen. Dieselbe Regel am Ende (1000, Sun 600) und für E_param als Sensitivität. Früheres Unterschreiten getrennt vom Endwert berichten. Stagnation bei Ausfall am Ende und weniger als 5 % Verbesserung des besten gültigen Werts ab Schritt 200 bis Ende, ohne gültigen Wert bei 200 separat. Startempfindlichkeit als Verhältnis höchster zu niedrigster gültiger Endwert > 2 über alle drei Starts. Isolierte Init-Empfindlichkeit zusätzlich bei fixiertem Start mit drei unabhängigen Planner-Seeds prüfen.
- Modusdiagnose nur für bekannte GMM-Komponenten mit getrennten 2σ-Ellipsen. Verfehlt, wenn kein Segment die geschlossene 2σ-Ellipse berührt oder schneidet. Klein und fern bei normiertem Mischgewicht ≤ 0,10 und Abstand Zentrum–Start ≥ 0,5. Pro Bahn mindestens ein verfehlter Modus sowie Anteil je Komponente. Getrennt nach Familie, Hindernislayout, Startdistanz und Pfadlänge berichten. Leere Strata offenlegen. Zusätzliche gezielte GMM-Fälle separat vor Erzeugung registrieren. Glattheitsverlust bei mehr als doppeltem Ruck-RMS gegenüber der eigenen S1-Bahn (primär konstante Geschwindigkeit, zusätzlich Parameterzeit, bei Nullbasis separat). Zulässigkeit nach Runner einschließlich Startfehler ≤ 10⁻⁶, Gebiet und Kollision.
- Zeitvergleich auf identischen Paaren zusätzlich zu Iterationen. Auf VAL pro Solver den Median der gemessenen End-to-End-Zeit der gewählten Baseline bei 100 Schritten als Deadline einfrieren. Auf CONF25 je Methode und Paar bei 0/25/100/500 mit drei Wiederholungen messen, einschließlich Inferenz und Auswahl. Höchstes getestetes Budget innerhalb der Deadline nach Medianzeit verwenden, kein passendes Budget zählt als Ausfall. Fehlende Messungen gesondert. Keine extrapolierten Zeiten. Vorher Laufkosten neu kalibrieren.
- F2d umfasst drei Solver × zwei primäre Ausfallvergleiche (100 Schritte, Deadline), Holm, gepaarte 95-%-Cluster-KI und Tests nach §5. Je Szenario beide Fehlerraten, gerettet, verschlechtert, beidseitig gescheitert und beidseitig gelungen als absolute Zahlen mit Nenner. Weitere Diagnosen explorativ. Ohne reproduzierten Baselinefehler keine Minderung behaupten. Priorität nach bestätigter absoluter Risikoreduktion, Fehlerhäufigkeit und KI, daneben Zeit, Länge und Glattheit. Bei guten Ergodikwerten und verfehlten Modi mögliche Metrikgrenze, bei gemeinsamen Fehlschlägen Solvergrenzen nur als Hypothese. Im Abschlussbericht Beschleunigung, dauerhaften Gewinn und offene Literaturhypothesen getrennt ausweisen.
