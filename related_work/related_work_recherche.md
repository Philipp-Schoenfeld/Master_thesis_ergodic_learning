# Related Work – Recherche für „Learned smooth trajectories for ergodic exploration (and exploitation)"

Stand: 2026-12-01. BibTeX dazu: [related_work.bib](related_work.bib) (Keys in `[...]`).

**Grundlage.** Was die Arbeit tatsächlich enthält, habe ich aus dem Code (`thesis_architecture/`, `src/methods/`), den
`Kontext/`-Notizen, `meeting_notes.odt` und `papers/` abgeleitet. Die Literatur stammt aus dem
Literaturverzeichnis des neuen Reviews `[sun2026ergodic]` (Sun, Bilaloglu, Rao, Ivić, Sartoretti, Fitzsimons, Abraham,
Calinon, Murphey, arXiv 2609.13295, Sep. 2026, liegt in `papers/`) und aus einer Web-Recherche, bei der ich Autoren,
Venue und Jahr nachgeschlagen habe.

**Legende.** ★ = Kern, gehört sicher rein · ○ = empfohlen · · = optional/Kontext · 📄 = PDF liegt schon in `papers/`.
Einträge mit `% CHECK` in der .bib haben eine gekürzte Autorenliste oder eine noch offene Venue.

---

## 0. Was die Arbeit macht (daran ist die Auswahl ausgerichtet)

| Bestandteil der Arbeit | Relevante Literatur-Cluster |
|---|---|
| CFM-Netz (U-Net mit MPD-Layer, DiT/adaLN-Zero) gibt B-Spline-Kontrollpunkte aus | §4, §5, §6 |
| Konditionierung über Partikelwolke / Spektralkoeffizienten / Wegpunkte, Cross-Attention statt GAP; Start- und Längen-Konditionierung; CFG | §4.3 |
| Trainingsziel CFM + ergodischer Zusatzterm (Sinkhorn); self-supervised Single-Pass-Generator auf der Solver-Energie | §4.1, §6 |
| Lehrer-Trajektorien aus Suns FM-Stein-Solver bzw. SVGD/TSVEC, Nachverfeinerung (SVGD, Adam-SVGD, LM) | §1.2 |
| Warm-Start für TSVEC, λ₀-Head mit Decision-Focused Learning über unrolled ALM | §6 |
| Active Sensing: GP-/AK-/Neural-Process-Belief, UCB-Zieldichte Φ = μ + κσ mit κ-Annealing (Exploration → Exploitation), Debt-Density, Replanning-Missionen | §2, §3 |
| Baselines Lawnmower, Random Walk, Gerade/GP-Goal, TSP (Held-Karp/2-opt), lin+TSVEC/Adam | §3 |
| Hindernisse (Abstoßung in der Flow-Integration, Hinge-Terme), 3D-Ebene, 3D-Figuren | §1.3, §4.2 |
| Ablationen: CE-, LB-, SigKernel-CMA-, OT-CFM-, EBM-(Ranking-NCE-)Baselines | §1.2, §4.2 |

Vom Betreuer explizit gewünscht (meeting_notes): Vergleich mit **Max Muchen Sun** (Fig. 6, Inferenzzeit; Fig. 11), die Frage, ob
Ergodik für Active Sensing überhaupt etwas bringt (gegenüber Random Walk/Lawnmower), und ob der Warm-Start bei SVGD etwas nützt.
Dazu passen besonders `[sun2025flow]`, `[dressel2018optimality]` und die Warm-Start-Literatur in §6.

---

## 1. Ergodische Abdeckung und Steuerung

### 1.1 Grundlagen und Metriken
- ★ `[mathew2011metrics]` Mathew & Mezić 2011, Physica D: Fourier-/Sobolev-Ergodikmetrik und SMC. Die Metrik, die eure Solver (K = 8–10 Moden) optimieren.
- ★ `[miller2013trajectory]` Miller & Murphey 2013, CDC: ergodische Trajektorienoptimierung (Projection-based TO).
- ★ `[miller2016ergodic]` 📄 Miller et al. 2016, T-RO: ergodische Exploration über eine Expected Information Density (EID). Das Vorbild für „Belief → Zielverteilung → ergodische Trajektorie".
- ★ `[mavrommati2018realtime]` 📄 Mavrommati et al. 2018, T-RO: Receding-Horizon-Ergodik mit Area Coverage plus Target Localization, also Exploration *und* Exploitation. Direkt relevant für eure Replanning-Missionen.
- ○ `[ivic2017ergodicity]` Ivić et al. 2017, T-Cybernetics: HEDAC, Ergodik über das Potentialfeld einer Wärmeleitungsgleichung (Gegenmodell zur Fourier-Metrik, stark bei Hindernissen).
- ★ `[sun2025fast]` Sun et al. 2025, T-RO: kernelbasierte Ergodikmetrik, schnell und auf Lie-Gruppen.
- ★ `[hughes2025ergodic]` Hughes et al. 2025, ICRA: MMD als Ergodikmetrik auf allgemeinen Domänen (Mannigfaltigkeiten, Punktwolken).
- ○ `[lahrach2025search]` 📄 Lahrach et al. 2025: numerische Konditionierung (Log-Raum-MMD) für Domänen mit mehreren Skalen.
- ○ `[hughes2026asymptotically]` 📄 Hughes et al. 2026, RSS: asymptotisch optimale Ergodik unter Strömungsfeldern.
- · `[hughes2026infinite]` 📄 Hughes & Abraham 2026: Ergodik mit unendlichem Horizont über Kernel Mean Embeddings. Passt zum Replanning-Gedächtnis (Debt-Density).
- ○ `[shetty2022ergodic]` Shetty et al. 2022, T-RO: Tensor-Train-Ergodik in höheren Dimensionen. Zitiert auch die Lern-Idee von Dressel.
- ★ `[sun2026ergodic]` 📄 **Review 2026** (Ergodic Control & Controlled Diffusion). Als Überblicksquelle zitieren; Kap. 9 „Grand Challenges" benennt Skalierung und Rechenaufwand als offene Probleme und ist damit eine gute Motivationsstütze.
- · `[gretton2012kernel]`, `[cuturi2013sinkhorn]`, `[feydy2019interpolating]`, `[peyre2019computational]`: MMD- und Sinkhorn-Grundlagen (euer ErgLoss nutzt Sinkhorn über `geomloss` = Feydy et al.).

### 1.2 Optimierungs- und samplingbasierte Löser (Lehrer, Refiner, Baselines)
- ★ `[sun2025flow]` 📄 **Sun, Pinosky, Murphey 2025, RSS „Flow Matching Ergodic Coverage"**: euer Lehrer-/Refiner-Kern (`sun_refine.py`). **Wichtig für die Abgrenzung:** Dort ist „Flow Matching" ein *Regelgesetz* (LQR-Lösung je Instanz) und *kein gelerntes Netz*; jede Zielverteilung wird neu optimiert. Fig. 6/11 vergleichen, wie vom Betreuer gewünscht.
- ★ `[lee2024stein]` Lee, Lerch, Ramos, Abraham 2024, RSS „Stein Variational Ergodic Search": SVGD über Trajektorien, Grundlage von `adam_svgd.py`.
- ★ `[li2026stein]` 📄 Li et al. 2026 (TSVEC): präkonditioniertes SE(3)-SVGD für Punktwolken-Coverage. Der nachgelagerte Solver eurer Arbeit.
- ○ `[sirigiri2025diversifying]` 📄 Sirigiri et al. 2025, NeurIPS: Signatur-Kernel-ES/CMA (euer `SigKernel_CMA`-Baseline).
- ○ `[ayvali2017ergodic]` 📄 Ayvali, Salman, Choset 2017, IROS: stochastische TO (STOMP-artig) für Ergodik mit Hindernissen; `[salman2018ergodic]` 📄 (CMU-Masterarbeit, ähnliches Thema als Vergleichsrahmen).
- Grundlagen SVGD: ★ `[liu2016stein]`; · `[detommaso2018stein]` (Stein-Newton, im Code erwähnt), ○ `[lambert2020stein]` (SV-MPC), ○ `[power2024constrained]` (CSVTO, constrained SVGD-TO).
- Für die Ablations-Baselines: · `[deboer2005tutorial]` (Cross-Entropy, `CE_Ergodic`), · `[hansen2016cma]` (CMA-ES), · `[nocedal2006numerical]` (ALM, Levenberg-Marquardt).

### 1.3 Nebenbedingungen, Hindernisse, Zeit und Energie, Flächen und 3D
- ★ `[lerch2023safety]` Lerch, Dong, Abraham 2023, ICRA: ergodische Exploration in Clutter über Control Barrier Functions. Bezugspunkt für eure Hindernis-Benchmarks.
- ○ `[xu2026measure]` 📄 Xu et al. 2026, DARS: maßerhaltende Flüsse für Ergodik in verwinkelten Umgebungen.
- ○ `[dong2023time]` / `[dong2024timeoptimal]` Dong, Berger, Abraham (RSS 2023 / IJRR 2024): zeitoptimale Ergodik. Bezug zu eurer Längen-Konditionierung.
- · `[seewald2024energy]` Energy-aware Ergodic Search (Batterie-Budgets).
- ★ `[bilaloglu2025tactile]` Bilaloglu, Löw, Calinon 2025, T-RO: HEDAC auf Punktwolken und gekrümmten Flächen. ○ `[bilaloglu2023whole]` (RA-L 2023, Whole-Body).
- ★ `[dong2025meshable]` 📄 Dong et al. 2025, ICRA: Ergodik über Meshes mit Laplace-Beltrami-Eigenfunktionen. Grundlage für LBO-Spektralkonditionierung und `LB_Ergodic`.
- ○ `[kwon2025volumetric]` 📄 Kwon, Sun, Murphey 2025: volumetrische Ergodik (Roboterkörper/Sensor als Samples).
- ○ `[schneyer2026ergosurf]` 📄 ErgoSurf 2026: Coverage unbekannter Flächen bei gleichzeitiger Rekonstruktion.
- ○ `[zheng2026trace]` 📄 TRACE 2026: ergodische TO für aktive Szenenrekonstruktion (Gaussian-Splatting-Informationskarte) als Alternative zu Next-Best-View. Moderne Active-Perception-Anwendung.

### 1.4 Exploration ↔ Exploitation, dynamische Ziele, mehrere Agenten
- ★ `[mavrommati2018realtime]` (s. o.), ★ `[miller2016ergodic]` (EID).
- ★ `[dressel2018optimality]` Dressel & Kochenderfer 2018, ACC: **wann ergodische Trajektorien für Informationsgewinn (nicht) optimal sind.** Genau die Betreuerfrage „bringt Ergodik bei Active Sensing überhaupt etwas"; eure Benchmarks gegen Lawnmower/Random Walk/TSP beantworten sie empirisch.
- ○ `[abraham2021ergodic]` 📄 KL-E3 (T-ASE 2021): ergodisches Maß für aktives Lernen; · `[abraham2017binary]` (binäre Sensorik, Formschätzung).
- ○ `[wei2026adaptive]` 📄 Wei et al. 2026, Sci. China Tech. Sci.: adaptive ergodische UAV-Überwachung mit **explizitem Exploration-Exploitation-Mechanismus** (GM-PHD-Belief und HEDAC). Sehr nah an eurem κ-Annealing.
- ○ `[lanca2025ergodic]` 📄 Lanča et al. 2025, RA-L: Ergodik bei zeitveränderlicher Zielverteilung.
- · Multi-Agent (nur kurz erwähnen, da außerhalb des Scopes): `[abraham2018decentralized]`, `[coffin2022multi]`, `[sartoretti2022spectral]`.

---

## 2. Lernen + Ergodik: die nächsten Verwandten (hier liegt der Beitrag)

Hier ist die Lücke am deutlichsten. Das Review `[sun2026ergodic]` führt **keinen** gelernten, über Zielverteilungen amortisierten
Trajektoriengenerator für ergodische Coverage auf. Die nächsten Arbeiten:

| Arbeit | Was gelernt wird | Abgrenzung zu eurer Arbeit |
|---|---|---|
| ★ `[aghazadeh2026ergodic]` 📄 Aghazadeh et al. 2026 (arXiv 2605.13063; laut Konferenzseite NeurIPS 2026) | OT-CFM-Pushforward-Map, die eine analytische Latent-Trajektorie auf eine Zieldichte abbildet | **Engste Konkurrenz.** Die Map wird **pro Zieldichte** trainiert; ihr konditioniert **ein** Netz auf beliebige Dichten (Partikel/Spektrum), gebt glatte B-Splines aus, nutzt sie als Warm-Start für einen Solver und plant belief-getrieben neu. |
| ★ `[sun2025flow]` 📄 | nichts (Flow Matching als Steuerung) | gleicher Begriff, aber per-Instanz-Optimierung. Eure Ergebnisse amortisieren genau diesen Schritt. |
| ★ `[rao2024learning]` Rao, Sartoretti, Choset 2024, ICRA | RL (A3C) lernt, welche **Spektralbänder** ein Agent abdeckt | gelernt wird eine Zuteilung im Spektralraum, nicht die Trajektorie. Passt gut zu eurer Spektral-Konditionierung. |
| ○ `[dressel2018neural]` Dressel & Kochenderfer 2018, CDC | CNN erzeugt **Informationskarten** (EID) aus dem Belief | lernt die Zielverteilung, nicht die Trajektorie. Komplementär zu eurem Belief-Teil. |
| ○ `[kalinowska2021ergodic]`, `[xu2026ergodic]` 📄 | Ergodic Imitation: Zielverteilung aus Demonstrationen | lernt *was* abgedeckt wird, nicht *wie*. |
| · `[prabhakar2022mechanical]`, `[berrueta2024maximum]` | Ergodik als Datensammel-Prinzip für Lernen bzw. RL (MaxDiff RL) | umgekehrte Richtung: Ergodik dient dem Lernen, nicht Lernen der Ergodik. |

Satzbaustein (EN):
> *While ergodic trajectories have been optimized per instance via spectral, kernel, MMD, optimal-transport and Stein variational formulations, and learning has been used to predict information maps (Dressel & Kochenderfer, 2018), spectral allocations (Rao et al., 2024) or a per-density pushforward map (Aghazadeh et al., 2026), no prior work learns a single conditional generative model that amortizes smooth ergodic trajectory generation across target distributions and uses it to warm-start a downstream ergodic solver in belief-driven replanning.*

(Den Satz vor der Abgabe gegen neue arXiv-Einträge prüfen, das Feld bewegt sich schnell; z. B. nach „learned ergodic", „ergodic flow matching", „ergodic diffusion policy" suchen.)

---

## 3. Coverage Path Planning, Informative Path Planning und Active Sensing

### 3.1 Klassische Abdeckung (= eure Lawnmower-/TSP-Baselines)
- ★ `[galceran2013survey]` Galceran & Carreras 2013 (CPP-Survey), ○ `[choset2001coverage]`, ○ `[choset2000coverage]` (Boustrophedon = Lawnmower).
- ○ `[held1962dynamic]` Held-Karp, · `[croes1958method]` 2-opt: eure TSP/`tsp_fill`-Baseline.
- Abgrenzung (siehe Review §4.5): CPP definiert Abdeckung mengenbasiert („jeder Punkt einmal"), Ergodik verteilungsbasiert („Aufenthaltszeit ∝ Dichte").

### 3.2 Informative Path Planning und Belief-Modelle
- ★ `[hollinger2014sampling]` Hollinger & Sukhatme 2014 (IJRR): samplingbasiertes Information Gathering.
- ○ `[popovic2020informative]` Popović et al. 2020: IPP-Framework mit GP-Karte (UAV).
- ★ `[srinivas2010gaussian]` GP-UCB: eure Zieldichte Φ = μ + κσ ist genau die UCB-Akquisition (`acquisition.py`); κ-Annealing = Exploration → Exploitation.
- ○ `[gotovos2013active]` 📄 Level Set Estimation (Gotovos-Masterarbeit liegt als `active_learning.pdf` bereit; zitieren besser das IJCAI-Paper).
- ★ `[rasmussen2006gaussian]` GP-Grundlagen; ★ `[chen2022ak]` 📄 Attentive Kernel (AK-Belief); ○ `[kim2019attentive]` Attentive Neural Processes (`neural_process_belief.py`), · `[garnelo2018conditional]` CNP.

### 3.3 Gelernte IPP-/Explorationsplaner (am nächsten an „learned exploration")
- ○ `[ruckin2022adaptive]` Rückin et al. 2022, ICRA: Deep RL + MCTS für adaptives IPP.
- ○ `[cao2023catnipp]` CAtNIPP (CoRL), · `[cao2023ariadne]` ARiADNE: attention-basierte RL-Planer.
- ★ **Diffusion für IPP/Active Search (2025/26, sehr nah):** `[lew2025aid]` AID (Diffusion für Multi-Agent-IPP mit GP-Belief), `[karaf2026diffippo]` DIFF-IPPO (Diffusionsplaner, auf Belief-Karten konditioniert, mit Coverage-Guidance), `[banerjee2026cost]` CDAS (Diffusion-Lookahead für Active Search). **Abgrenzung:** Ziel ist dort Informationsgewinn bzw. Return und nicht Ergodizität, es gibt keine Glattheitsgarantie über B-Splines und keinen Warm-Start eines ergodischen Solvers.
  - Noch nicht verifiziert, ggf. nachschlagen: „SearchDiffusion: Information-Guided Diffusion Planning for Object Search" (arXiv 2611.24375, Nov. 2026).

---

## 4. Generative Modelle für Trajektorien

### 4.1 Diffusion und Flow Matching (Methodengrundlage)
- ★ `[ho2020denoising]` DDPM; ★ `[song2021score]` Score-SDE; ○ `[song2021denoising]` DDIM; ○ `[nichol2021improved]`, `[kingma2021variational]` (Cosine-Schedule/VDM, eure Diffusions-Variante), ○ `[salimans2022progressive]` (v-Prediction).
- ★ `[lipman2023flow]` Flow Matching; ★ `[liu2023flow]` Rectified Flow; ○ `[albergo2023building]` Stochastic Interpolants; ★ `[tong2024improving]` (OT-)CFM (eure `OT_CFM`-Baseline); · `[pooladian2023multisample]`.
- ○ `[lipman2024flowguide]` 📄 Flow Matching Guide & Code (Tutorial-Referenz).
- ★ `[ho2022classifier]` CFG (Conditioning-Dropout, `null_particle_token`); · `[dhariwal2021diffusion]` Classifier Guidance (Grundlage für eure Hindernis-Abstoßung während der Integration).
- ○ `[bastek2025physics]` Physics-Informed Diffusion Models (ICLR 2025): zusätzlicher Residual-/Aufgabenverlust auf generierten Samples während des Trainings. **Methodisch nächster Verwandter eures CFM+ErgLoss.**
- · `[kerrigan2024functional]` 📄 Functional FM (Trajektorien als Funktionen); · `[tenbrinke2026stflow]` 📄 STFlow (datengekoppelte Quellverteilung, ICML 2026); · `[song2023consistency]`, `[frans2025one]` (Ein-Schritt-Generierung, Kontext für den Single-Pass-Self-supervised-Generator); · `[rombach2022high]` 📄 (nur falls Latent-Ansatz diskutiert).

### 4.2 Diffusions-/Flow-Planer und -Policies in der Robotik
- ★ `[janner2022planning]` 📄 Diffuser (Temporal-U-Net, Planung als Sampling); · `[ajay2023conditional]` Decision Diffuser.
- ★ `[chi2023diffusion]` 📄 / `[chi2024diffusion]` Diffusion Policy (1D-Temporal-U-Net mit FiLM, Action Chunks).
- ★ `[carvalho2023motion]` 📄 MPD (IROS 2023) und ★ `[carvalho2025motion]` MPD-Journal (T-RO 2025): **B-Spline-parametrisierter Diffusions-Prior, Kostenguidance für Kollisionen.** Begründet euren MPD-Layer und die B-Spline-Wahl.
- ★ `[nguyen2025flowmp]` 📄 FlowMP (IROS 2025): CFM auf B-Splines mit Beschleunigungsterm im Lernziel.
- ○ `[ye2024efficient]` 📄 T-CFM; ○ `[jiang2025streaming]` 📄 Streaming Flow Policy; ○ `[gao2026vita]` 📄 VITA (ICLR 2026); · `[black2024pi0]` π0 (Flow-Matching-VLA).
- · EBM-Baseline: `[florence2022implicit]` IBC, `[ma2018noise]` Ranking-NCE, `[singh2023revisiting]` (im Code zitiert).

### 4.3 Konditionierungsarchitekturen
- ★ `[ronneberger2015unet]` U-Net; ★ `[perez2018film]` FiLM; ★ `[peebles2023scalable]` DiT/adaLN-Zero; ○ `[chen2024pixart]` PixArt-α (Cross-Attention-DiT), ○ `[liu2025rdt]` RDT-1B, ○ `[dasari2024ingredients]` (adaLN-Zero für Robotik-DiTs), alle im DiT-Code referenziert; ★ `[vaswani2017attention]`.
- Set-/Punktwolken-Encoder (Partikelkonditionierung, „kein GAP"): ★ `[qi2017pointnet]`, ○ `[zaheer2017deep]`, ★ `[lee2019set]` Set Transformer, ★ `[jaegle2021perceiver]` Perceiver (Latent-Queries attendieren auf eine Menge, ähnlich zu euren B-Spline-Queries auf Partikel-Tokens), ○ `[ze2024dp3]` 3D Diffusion Policy (Punktwolken-Policy).
- Spektralrepräsentation: ★ `[mathew2011metrics]` (Fourier), ○ `[levy2006laplace]`, `[reuter2006laplace]` (LBO-Eigenfunktionen), ○ `[shuman2013emerging]` (Graph-Fourier-Transformation), · `[belkin2003laplacian]`; ○ `[tancik2020fourier]` (Fourier-Features für Frequenz- und Längen-Embeddings).

---

## 5. Glatte Trajektorienrepräsentationen

- ★ `[deboor1978practical]` / ○ `[piegl1997nurbs]`: B-Spline-Grundlagen (Konvexe-Hülle-Eigenschaft, Cᵏ-Stetigkeit, lokale Kontrolle).
- ★ `[flash1985coordination]` Minimum Jerk; ○ `[mellinger2011minimum]` Minimum Snap: Glattheitsmaße und Kosten (eure Beschleunigungs-/Ruck-Energie).
- ○ `[usenko2017real]`, ○ `[zhou2019robust]` (Fast-Planner): B-Splines in der Echtzeit-Trajektorienplanung.
- ○ TO-Klassiker mit Glattheitsterm: `[ratliff2009chomp]` CHOMP, `[kalakrishnan2011stomp]` STOMP, `[schulman2014motion]` TrajOpt, `[mukadam2018continuous]` GPMP2.
- ○ Movement Primitives (gelernte glatte Repräsentationen): `[ijspeert2013dynamical]` DMP, `[paraschos2013probabilistic]` ProMP, · `[li2023prodmp]` ProDMP.
- ★ **B-Spline-Policies 2025/26:** `[yang2026abpolicy]` ABPolicy (Flow Matching direkt auf B-Spline-Kontrollpunkten), ○ `[zhou2025beast]` BEAST (B-Spline-Action-Tokenizer, NeurIPS 2025) sowie MPD/FlowMP (s. o.).
- · `[balasubramanian2015analysis]` (Glattheitsmetriken, z. B. SPARC), · `[sommer2020efficient]`, `[zhou2019continuity]`, `[wang2008computation]` (3D-/SE(3)-Teil, im Code verwendet).

---

## 6. Gelernte Warm-Starts, amortisierte Optimierung, Vorhersage von Dualvariablen

- ★ `[mansard2018using]`, ★ `[lembono2020memory]` Memory of Motion: Warm-Start von TO aus Daten.
- ○ `[ichter2018learning]` (gelernte Sampling-Verteilungen), · `[qureshi2019motion]` MPNet.
- ★ `[huang2024diffusionseeder]` DiffusionSeeder (CoRL 2024): Diffusion erzeugt multimodale Seeds, wenige Optimierer-Iterationen. Die Analogie zu „CFM-Prior + kurzes SVGD".
- ○ `[li2024diffusolve]` DiffuSolve (Diffusion-Warm-Start plus Constraint-Loss im Training), ○ `[tian2025warm]` (**punktwolkenkonditioniertes Flow Matching als Warm-Start**, arXiv 2025; strukturell sehr ähnlich, aber Reaching statt Coverage).
- ★ `[idoko2026flowopt]` 📄 Flow-Opt (T-ASE 2026): Flow-Matching-Prior + differenzierbarer Safety-Filter; self-supervised trainiertes Init-Netz. Vorbild für λ₀ und den Self-supervised-Generator.
- ○ `[briden2023constraint]` TOAST: Primal- **und Dual**lösungen für TO-Warm-Starts vorhersagen (am nächsten an eurem λ₀-Head); · `[demelas2024predicting]` (Lagrange-Multiplikatoren für MILPs).
- ○ `[sambharya2024learning]`, · `[sambharya2023end]` Learning to Warm-Start (Training durch unrolled Iterationen, wie euer DFL-Loss über unrolled ALM).
- ★ `[amos2023tutorial]` Tutorial on Amortized Optimization: der theoretische Rahmen für „Netz amortisiert Solver" (Self-supervised-Generator = objective-based amortization, CFM auf Lehrerdaten = regression-based).
- ○ `[mandi2024decision]` DFL-Survey, ○ `[amos2017optnet]`, `[amos2018differentiable]` (differenzierbare Optimierung), · `[donti2021dc3]`.

Satzbaustein (EN):
> *Learned warm starts have been shown to accelerate trajectory optimization for reaching and multi-robot motion planning (DiffusionSeeder, Flow-Opt, MPD); we transfer this idea to ergodic coverage, where the objective is defined by a target distribution rather than a goal, and additionally predict initial Lagrange multipliers trained in a decision-focused manner.*

---

## 7. Vorschlag zur Kapitelgliederung

1. **Ergodic Coverage and Control**: Metriken (§1.1), Löser inkl. SVGD (§1.2), Nebenbedingungen/Flächen/3D (§1.3)
2. **Ergodic Exploration vs. Exploitation and Active Sensing**: §1.4 + §3.2; Abgrenzung zu CPP/IPP (§3.1, §3.3)
3. **Generative Models for Robot Trajectories**: §4.1, §4.2, Konditionierung kurz (§4.3)
4. **Smooth Trajectory Parameterizations**: §5
5. **Learning-Based Warm Starts and Amortized Optimization**: §6
6. **Learning for Ergodic Control**: §2 als Abschluss und direkte Überleitung zum eigenen Beitrag

Umfang grob: ★-Einträge ≈ 55 Zitate, mit ○ ≈ 100. Für eine Masterarbeit sind 40–70 Zitate im Related-Work-Kapitel üblich, daher die ·-Einträge nur bei Bedarf.

---

## 8. Hinweise

- **Namenskollision „VITA":** `CLAUDE.md` nennt euren Ansatz „VITA — Vision-To-Action Flow Matching Policy". So heißt aber das ICLR-2026-Paper von Gao et al. `[gao2026vita]` (liegt in `papers/`), ein anderes Verfahren (rauschfreier Flow von Bild-Latents zu Aktionen). In der Arbeit einen eigenen Namen wählen oder VITA ausdrücklich als Inspiration zitieren.
- **Sun et al. 2025 ≠ gelerntes Modell:** Weil euer Lehrer „Flow Matching Ergodic Coverage" heißt, im Text klar sagen, dass dort kein Netz trainiert wird. Sonst wirkt euer Beitrag wie eine Wiederholung.
- **Noch ohne Peer-Review / Venue offen (Stand heute):** TSVEC `[li2026stein]`, `[kwon2025volumetric]`, `[lahrach2025search]`, `[hughes2026infinite]`, `[schneyer2026ergosurf]`, `[zheng2026trace]`, `[xu2026ergodic]`, `[yang2026abpolicy]`, `[tian2025warm]`, `[li2024diffusolve]`, AID/DIFF-IPPO/CDAS. Vor der Abgabe auf eine Venue prüfen. `[aghazadeh2026ergodic]` ist laut Konferenzseite auf der NeurIPS 2026.
- **Gefundene Venues zu PDFs in `papers/`:** Measure Preserving Flows = DARS 2026; Meshable Surfaces = ICRA 2025; Lanča = RA-L 10(12) 2025; Asymptotically Optimal = RSS 2026; STFlow = ICML 2026 (nicht 2025); FlowMP = IROS 2025; T-CFM = IROS 2024; Flow-Opt = T-ASE 2026; Streaming Flow Policy = CoRL 2025.
- `papers/` enthält „STFlow" doppelt (zwei Dateinamen, identische Größe).
