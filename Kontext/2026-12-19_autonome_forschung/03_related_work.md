# 03 Related Work: Stand der Forschung und Einordnung

Stand: 2026-12-19 (W1a, Claude Code). Abschnitte 1–3. Abschnitte 4–6 (gelernte Warm-Starts, Flow Matching und
Few-Step-Generierung, Guidance, Positionierungstabelle, W6-Kandidaten) folgen in W1b.

Dieses Dokument **baut auf** `related_work/related_work_recherche.md` und `related_work/related_work.bib`
(Stand 2026-12-01) auf und wiederholt sie nicht. Neu sind:
- der Fokus auf die Forschungsfragen dieses Programms (RQ1 Active Sensing, RQ2 Prior),
- die Gruppen und Labore,
- die Metrik-Landkarte und die Liste der Baselines, die ein Gutachter erwarten würde,
- die IPP-Klassiker, die bisher fehlten.

## Wie geprüft wurde (bitte lesen)

**In dieser Sitzung waren WebSearch und WebFetch gesperrt** (Berechtigungen des Relay-Workers). Ich habe die Sperre
nicht über die Shell umgangen. Geprüft wurde deshalb gegen Primärquellen, die lokal vorliegen. Jede Quelle hat ein
Kürzel:

| Kürzel | Bedeutung |
|---|---|
| **[P]** | Titel und Autoren in dieser Sitzung von der Titelseite des lokalen PDFs (`papers/`) abgelesen |
| **[R]** | Bibliographische Angaben (Autoren, Venue, Jahr, Seiten, DOI) in dieser Sitzung aus dem Literaturverzeichnis eines lokal vorliegenden Primär-PDFs abgelesen. RevE = Review Sun et al. 2026 (arXiv 2609.13295, 203 S.), AK = Chen et al. 2022 |
| **[B]** | Aus `related_work.bib`, dort am 2026-12-01 per Web geprüft; in dieser Sitzung nicht erneut geprüft |
| **[U]** | **Unverifiziert** (aus dem Gedächtnis). Vor dem Zitieren nachschlagen |

**Links:** DOI- bzw. arXiv-Links sind aus den geprüften Angaben gebaut (DOI/arXiv-ID steht in der Quelle). Geklickt
wurden sie in dieser Sitzung nicht. Eine Link-Prüfung mit Webzugang steht als Folgeaufgabe aus (siehe Handoff).
Einträge ohne gesicherte DOI/ID haben keinen Link, statt eines geratenen.

---

## 1. Ergodische Abdeckung: Metriken, Löser, Gruppen

### 1.1 Die Grundidee und die klassische spektrale Metrik

Ergodische Abdeckung verlangt, dass die **zeitgemittelte Aufenthaltsverteilung** einer Bahn einer Zieldichte φ
entspricht. Der Abstand heißt Ergodikmetrik. Mathew und Mezić definieren ihn als Sobolev-Norm negativer Ordnung über
Fourier-Koeffizienten. Darauf beruhen der SMC-Feedback-Regler und alle Fourier-basierten Trajektorienoptimierer:

- Mathew & Mezić, „Spectral Multiscale Coverage: A uniform coverage algorithm for mobile sensor networks“, IEEE CDC
  2009, S. 7872–7877. [B] https://doi.org/10.1109/CDC.2009.5400401
- Mathew & Mezić, „Metrics for ergodicity and design of ergodic dynamics for multi-agent systems“, Physica D
  240(4–5), 2011, S. 432–442. [B] https://doi.org/10.1016/j.physd.2010.10.010
- Miller & Murphey, „Trajectory optimization for continuous ergodic exploration on the motion group SE(2)“, IEEE CDC
  2013, S. 4517–4522. [B] https://doi.org/10.1109/CDC.2013.6760585
- Miller, Silverman, MacIver & Murphey, „Ergodic Exploration of Distributed Information“, IEEE T-RO 32(1), 2016,
  S. 36–52. [P] https://doi.org/10.1109/TRO.2015.2500441
  Die Zieldichte ist dort eine *Expected Information Density* (Fisher-Information) aus dem Belief. Das ist die
  Vorlage für „Belief → Zielverteilung → ergodische Bahn“, also für die Missionen dieser Arbeit. Laut RevE
  (§6.2) schlägt Ergodik dort drei gierige Informations-Baselines und Random Walk und erreicht als einziges
  Verfahren 100 % Erfolg.
- Mavrommati, Tzorakoleftherakis, Abraham & Murphey, „Real-Time Area Coverage and Target Localization Using
  Receding-Horizon Ergodic Exploration“, IEEE T-RO 34(1), 2018, S. 62–80. [B]
  https://doi.org/10.1109/TRO.2017.2766265

**Bezug zur Arbeit.** `E_param` und `E_arclen` sind diese Fourier-Metrik (Mathew-Mezić-Gewichte, K = 8–10 Moden).
`E_param` mittelt über die Zeit der Bahnparametrisierung. `E_arclen` gewichtet nach Bogenlänge, das entspricht dem
Abfahren mit konstanter Geschwindigkeit.

**Befund für die Arbeit:** In der Literatur ist die Ergodikmetrik fast immer zeitparametrisiert, weil die Bahn aus
einer Dynamik mit Stellgröße entsteht. Unser Fall ist anders: geometrische B-Splines ohne Zeitgesetz. Erst dadurch
wird die Wahl zwischen `E_param` und `E_arclen` zu einer echten Modellierungsentscheidung. Die Thesis muss sie
begründen; das ist die offene Nutzerentscheidung aus dem Auftrag.

Nächste Verwandte zu Zeit und Strecke:
- Dong, Berger & Abraham, „Time Optimal Ergodic Search“, RSS 2023. [R RevE]
  https://doi.org/10.15607/RSS.2023.XIX.082
- dieselben, „Time-optimal ergodic search: Multiscale coverage in minimum time“, IJRR 2024. [R RevE]
  https://doi.org/10.1177/02783649241273597

### 1.2 Alternative Metriken (Metrik-Landkarte)

| Metrik | Kernpapier(e) | Stärke / Schwäche | In dieser Arbeit |
|---|---|---|---|
| Fourier/Sobolev (spektral) | Mathew & Mezić 2011 | analytisch, billig auf Rechtecken; Kosten wachsen exponentiell mit der Dimension; glättet scharfe Ränder | `E_param`/`E_arclen`, Solver-Ziel |
| Kernel-Ergodik | Sun, Gaggar, Trautman & Murphey, „Fast Ergodic Search With Kernel Functions“, IEEE T-RO 41, 2025, S. 1841–1860. [R RevE] https://doi.org/10.1109/TRO.2025.3543298 | linear in der Dimension, Lie-Gruppen | nein |
| MMD-Ergodik | Hughes, Warren, Lee, Ramos & Abraham, „Ergodic Trajectory Optimization on Generalized Domains Using Maximum Mean Discrepancy“, arXiv 2410.10599 (ICRA 2025 laut bib). [R RevE] https://arxiv.org/abs/2410.10599 | nur Samples, beliebige Domänen und Punktwolken | nein; strukturell ähnlich der Partikel-Konditionierung |
| Kernel Mean Embedding, unendlicher Horizont | Hughes & Abraham, „Infinite-Horizon Ergodic Control via Kernel Mean Embeddings“, arXiv 2604.01023, 2026. [P] https://arxiv.org/abs/2604.01023 | Langzeit-Coverage, Gedächtnis über Runden | konzeptionell nahe an der Coverage-Schuld über Runden |
| Numerische Konditionierung (Log-MMD) | Lahrach, Hughes & Abraham, arXiv 2512.05229, 2025. [B] https://arxiv.org/abs/2512.05229 | Domänen mit mehreren Skalen | nein |
| Sinkhorn / optimaler Transport | Sun, Pinosky & Murphey 2025 (s. §2.2) führen eine Sinkhorn-Fluss-Variante ein. Grundlagen: Cuturi, „Sinkhorn Distances“, NeurIPS 2013 [R RevE]; Feydy et al., AISTATS 2019 [B] | robust bei nicht-glatten Dichten mit unregelmäßigem Träger; bei Samples Kosten O(N²) je Iteration | ErgLoss im Training (Sinkhorn via `geomloss`) |
| Stein-/Score-basiert (KL) | Sun et al. 2025 (Stein-Variational-Gradient-Fluss als Referenzfluss) | braucht nur den Score, robust bei unnormierten Dichten | Sun-FM-Stein = Lehrer und Refiner (`sun_refine.py`) |
| Wärmeleitung/Potentialfeld (HEDAC) | Ivić, Crnković & Mezić, IEEE T-Cybernetics 47(8), 2017, S. 1983–1993. [R RevE] https://doi.org/10.1109/TCYB.2016.2634400 · FEM-Variante mit Nebenbedingungen: Ivić, Sikirica & Crnković, Eng. Appl. of AI 116, 2022, 105441 [R RevE] | Hindernisse natürlich, Feedback statt Optimierung | nein (mögliche Baseline, §3.6) |
| Laplace-Beltrami (Flächen, Meshes) | Dong, Xu, Gutow, Choset & Abraham, „Ergodic Exploration over Meshable Surfaces“, ICRA 2025, S. 13088–13094. [P] https://doi.org/10.1109/ICRA55743.2025.11127626 · Bilaloglu, Löw & Calinon, „Tactile Ergodic Coverage on Curved Surfaces“, IEEE T-RO 41, 2025, S. 1421–1435 [B] https://doi.org/10.1109/TRO.2025.3532513 | Geodäsie statt euklidischer Abstand | LBO-Spektralkonditionierung, `LB_Ergodic`; TSVEC nutzt LBO auf Punktwolken |
| Tensor-Train (hohe Dimension) | Shetty, Silvério & Calinon, „Ergodic Exploration Using Tensor Train“, IEEE T-RO 38(2), 2022, S. 906–921. [R RevE] https://doi.org/10.1109/TRO.2021.3087317 | SE(3)/Posen | nein |

**Überblick:** Sun, Bilaloglu, Rao, Ivić, Sartoretti, Fitzsimons, Abraham, Calinon & Murphey, „Ergodic Control and
Controlled Diffusion for Robot Learning: Review and Tutorial“, arXiv 2609.13295, 2026. [P]
https://arxiv.org/abs/2609.13295
- Tab. in §4 vergleicht die Metriken Fourier, Kernel, MMD, KL und Sinkhorn nach Raum- und Zeitkomplexität.
- §6.1–6.2 behandelt Information Gathering und Active Perception.
- Kap. 9 nennt Rechenaufwand und Skalierung als offene Probleme.

**Folgerung für RQ2.4 und die Metrikfrage:** Alle Hauptmetriken dieser Arbeit sind Fourier-basiert. Ein Gutachter
könnte fragen, ob die Rangfolge der Verfahren an der Metrik hängt. Vorschlag (billig): Die Kernergebnisse in RQ2 und
RQ3 zusätzlich mit einer **samplebasierten Metrik** auswerten, MMD oder Sinkhorn zwischen den Bahnpunkten und φ. Die
nötigen Bausteine (`geomloss`, ErgLoss) liegen schon im Repo. Diese Auswertung wäre explorativ und nicht vorab
registriert.

### 1.3 Gruppen und Labore

| Gruppe | Personen (Auswahl) | Schwerpunkt | Bezug zur Arbeit |
|---|---|---|---|
| Murphey Lab, Northwestern Univ. (Center for Robotics and Biosystems; Angabe aus dem Sun-PDF [P]) | T. Murphey, M. M. Sun, A. Pinosky, A. Prabhakar, J. Kwon; früher L. Miller, A. Mavrommati, I. Abraham | Begründer der ergodischen Trajektorienoptimierung; EID; Kernel-Ergodik; Flow-Matching-Ergodik (LQR); volumetrische Ergodik | **Lehrer und Refiner** (Sun FM-Stein); Vergleich mit Sun vom Betreuer gewünscht |
| Abraham Lab, Yale Univ. (Angabe aus dem Sirigiri-PDF [P]) | I. Abraham, C. Hughes, D. Dong, C. Lerch, D. Lee | Stein Variational Ergodic Search, MMD-Ergodik, zeitoptimale Ergodik, CBF-Sicherheit, Meshes | Adam-SVGD baut auf SVES auf |
| F. Ramos, Univ. Sydney / NVIDIA (Angabe aus dem Sirigiri-PDF [P]) | F. Ramos, S. Sirigiri | Stein-Methoden (SV-MPC), SVES, Signatur-Kernel-ES; früher Bayes'sche Optimierung für IPP (Marchant & Ramos) | Brücke Stein ↔ IPP |
| Calinon, Idiap (Martigny) [U: Zugehörigkeit nicht aus PDF geprüft] | S. Calinon, C. Bilaloglu, T. Löw, S. Shetty | HEDAC auf Flächen und Punktwolken, Tensor-Train, ergodische Imitation | LBO/Flächen, 3D-Ausblick |
| Mezić (UCSB) / Ivić (Univ. Rijeka) [U: Zugehörigkeiten] | I. Mezić, S. Ivić | spektrale Metrik, SMC, HEDAC, Suchstrategien (MH370) | Metrikgrundlage |
| Choset, CMU Robotics Institute | H. Choset, E. Ayvali, H. Salman, A. Rao, G. Sartoretti (jetzt NUS [U]) | stochastische TO für Ergodik mit Hindernissen, spektrale Multi-Agent-Zuteilung (RL), maßerhaltende Flüsse | Hindernis-Benchmarks; gelernte Spektralzuteilung |
| Chalvatzaki, PEARL-Lab, TU Darmstadt [U: Zugehörigkeit nicht aus PDF geprüft] | G. Chalvatzaki, J. Li, Y. Jin, S. Teng, D. Gong | TSVEC: präkonditioniertes SE(3)-SVGD für Punktwolken-Coverage | **nachgelagerter Solver** der Arbeit |
| Kochenderfer, Stanford SISL [U: Zugehörigkeit] | L. Dressel, M. Kochenderfer | wann Ergodik für Informationsgewinn optimal ist; gelernte Informationskarten | **Kernfrage RQ1** |
| Pishro-Nik, UMass Amherst (Angabe aus dem PDF [P]) | E. Aghazadeh u. a. | gelernte Pushforward-Maps (OT-CFM) für ergodische Bahnen | engste Konkurrenz beim „gelernten Ergodischen“ |

---

## 2. Ergodische Suche mit Stein-Methoden und Flow-Matching-Lösern

### 2.1 Stein Variational Gradient Descent über Trajektorien

- Liu & Wang, „Stein Variational Gradient Descent: A General Purpose Bayesian Inference Algorithm“, NeurIPS 29,
  2016. [R RevE] (Link: proceedings.neurips.cc, genaue URL nicht gesichert)
- **Lee, Lerch, Ramos & Abraham, „Stein Variational Ergodic Search“ (SVES), RSS 2024.** [R RevE]
  https://doi.org/10.15607/RSS.2024.XX.001 · arXiv 2406.11767 [B]
  - Ergodische TO wird als Inferenz über Trajektorien formuliert. SVGD optimiert eine Menge von Kandidatenbahnen
    parallel auf der GPU. Der Kernel stößt die Kandidaten voneinander ab und hält die Menge vielfältig.
  - Grundlage von `exploration/common/adam_svgd.py`.
  - **Wichtig für RQ2:** Die Kopplung der Kandidaten über den Kernel ist der *gewollte* Mechanismus von SVES. Unser
    Befund R1-B2 („SVGD koppelt Batch-Kandidaten“) beschreibt also das Verfahren selbst und keinen Fehler. Die
    Konsequenz im Plan ist trotzdem richtig: Ein Ensemble mit N = 16 Kandidaten ist ein anderes Verfahren als
    16 unabhängige Läufe. Verschiedene Inits dürfen deshalb nicht in denselben Batch.
- Sirigiri, Hughes, Abraham & Ramos, „Diversifying Parallel Ergodic Search: A Signature Kernel Evolution Strategy“,
  NeurIPS 2025. [P] (kein gesicherter Link)
  - Der Signatur-Kernel ersetzt den punktweisen RBF-Kernel von SVES und verteilt die Kandidaten besser.
  - Eine ableitungsfreie ES-Variante kommt hinzu.
  - Baseline `SigKernel_CMA` im Repo.
- **Li, Jin, Teng, Gong & Chalvatzaki, „Stein Variational Ergodic Surface Coverage with SE(3) Constraints“ (TSVEC),
  arXiv 2603.09458, 2026.** [P] https://arxiv.org/abs/2603.09458
  - Präkonditioniertes SE(3)-SVGD als *sampling-as-optimization* für Coverage von Punktwolken-Flächen.
  - Laut Abstract liegt die Schwierigkeit in der nicht-konvexen Landschaft und in den SE(3)-Nebenbedingungen. Der
    Präkonditionierer soll die Konvergenz beschleunigen.
  - Genau hier setzt der gelernte Warm-Start an (RQ2.2): Er soll die Iterationen bis zur Zielqualität senken.
- Weitere Stein-TO (Kontext):
  - Lambert, Fishman, Fox, Boots & Ramos, „Stein Variational Model Predictive Control“, CoRL 2020. [B]
  - Power & Berenson, „Constrained Stein Variational Trajectory Optimization“, IEEE T-RO 40, 2024. [B]
    https://arxiv.org/abs/2308.12110
- Ayvali, Salman & Choset, „Ergodic Coverage In Constrained Environments Using Stochastic Trajectory
  Optimization“, IROS 2017. [B; arXiv-ID 1707.04294 durch den lokalen Dateinamen bestätigt]
  https://arxiv.org/abs/1707.04294
  STOMP-artige stochastische TO mit Hindernissen. Methodisch der Vorläufer der Sampling-Löser.

### 2.2 Flow Matching als Steuerung (nicht als gelerntes Netz)

- **Sun, Pinosky & Murphey, „Flow Matching Ergodic Coverage“, RSS 2025.** [P]
  https://www.roboticsproceedings.org/rss21/p051.pdf [R RevE] · arXiv 2504.17872 [B]
  - Laut Abstract ist das Flow-Matching-Problem der ergodischen Abdeckung äquivalent zu einem LQR-Problem mit
    geschlossener Lösung.
  - Damit werden Metriken aus der generativen Inferenz für die Regelungssynthese nutzbar: der
    Stein-Variational-Gradient-Fluss (über den Score, robust bei unnormierten Dichten) und der
    Sinkhorn-Divergenz-Fluss (OT, besser bei nicht-glatten Dichten mit unregelmäßigem Träger).
  - **Abgrenzung:** Jede Zieldichte wird *pro Instanz* gelöst; ein Netz wird nicht trainiert. In dieser Arbeit
    erzeugt Suns FM-Stein die Lehrerbahnen (600 Iterationen) und dient als Refiner. Das gelernte Netz amortisiert
    genau diesen Schritt.
  - Im Text unbedingt klarstellen, sonst wirkt der Beitrag wie eine Wiederholung (Hinweis aus
    `related_work_recherche.md` §8).

### 2.3 Lernen und Ergodik (nächste Verwandte des Beitrags)

| Arbeit | Was gelernt wird | Unterschied zu dieser Arbeit |
|---|---|---|
| Aghazadeh, Malekzadeh, Ghasemi & Pishro-Nik, „Ergodic Trajectory Design by Learned Pushforward Maps: Provable Coverage via Conditional Flow Matching“, arXiv 2605.13063, 2026 [P]; laut bib NeurIPS 2026 [B]. https://arxiv.org/abs/2605.13063 | OT-CFM-Map, die eine analytische, gleichmäßig ergodische Latentbahn auf eine Zieldichte schiebt | Laut Abstract „once trained for a given target density“: **eine Map je Zieldichte**. Hier konditioniert *ein* Netz auf beliebige Dichten, gibt glatte B-Splines aus und plant belief-getrieben neu. Für Active Sensing, wo sich φ jede Runde ändert, wäre Neutraining je Runde nötig. |
| Rao, Sartoretti & Choset, „Learning Heterogeneous Multi-Agent Allocations for Ergodic Search“, ICRA 2024, S. 12345–12352 [R RevE]. https://doi.org/10.1109/ICRA57147.2024.10611297 | RL-Zuteilung von Spektralbändern auf Agenten | lernt die Aufgabenverteilung im Spektralraum, nicht die Bahn |
| Dressel & Kochenderfer, „Using Neural Networks to Generate Information Maps for Mobile Sensors“, CDC 2018 [B]. https://arxiv.org/abs/1809.10012 | CNN erzeugt die Informationskarte (Zieldichte) | lernt *was* abgedeckt wird, nicht *wie* |

**Positionierung (Satzbaustein, EN):**
> Ergodic trajectories have so far been obtained per instance: by spectral, kernel, MMD, optimal-transport, Stein
> variational or LQR-flow formulations. Learning has been used to predict information maps, spectral allocations,
> or a per-density pushforward map. We instead learn a single conditional generative model of smooth B-spline
> trajectories that amortizes across target densities. We use it raw or as a warm start for Stein variational
> ergodic solvers inside belief-driven active sensing.

Diese Aussage muss vor der Abgabe noch einmal gegen neue arXiv-Einträge geprüft werden (Suchbegriffe „learned
ergodic“, „ergodic flow matching“, „ergodic diffusion“). In dieser Sitzung war das ohne Webzugang nicht möglich.

---

## 3. Informative Path Planning (IPP) und Active Sensing

### 3.1 Klassische Abdeckung (Lawnmower)

- Choset, „Coverage of Known Spaces: The Boustrophedon Cellular Decomposition“, Autonomous Robots 9(3), 2000,
  S. 247–253. [B] (kein gesicherter Link)
- Galceran & Carreras, „A survey on coverage path planning for robotics“, RAS 61(12), 2013, S. 1258–1276. [B]
  https://doi.org/10.1016/j.robot.2013.09.004

CPP will jeden Punkt einmal überdecken (mengenbasiert). Ergodik will Aufenthaltszeit proportional zur Dichte
(verteilungsbasiert). Bei uniformem φ und gleichmäßigem Lawnmower fallen beide zusammen. Lawnmower ist deshalb
die natürliche Baseline für frühe Runden, in denen der Belief noch fast uniform ist.

### 3.2 GP-basiertes IPP und Submodularität

- Krause, Singh & Guestrin, „Near-optimal sensor placements in Gaussian processes: theory, efficient algorithms and
  empirical studies“, JMLR 9, 2008, S. 235–284. [R AK] (kein gesicherter Link)
  Begründet die Wahl über gegenseitige Information (MI) bei GPs und die (1 − 1/e)-Garantie des gierigen Verfahrens
  über Submodularität.
- Krause & Guestrin, „Nonmyopic active learning of Gaussian processes: an exploration–exploitation approach“, ICML
  2007, S. 449–456. [R AK]
- Singh, Krause, Guestrin, Kaiser & Batalin, „Efficient planning of informative paths for multiple robots“, IJCAI
  2007, S. 2204–2211. [R AK]
- Binney, Krause & Sukhatme, „Optimizing waypoints for monitoring spatiotemporal phenomena“, IJRR 32(8), 2013,
  S. 873–888. [R AK]
- Low, Dolan & Khosla, „Information-theoretic approach to efficient adaptive path planning for mobile robotic
  environmental sensing“, ICAPS 2009. [R AK]
- Golovin & Krause, „Adaptive Submodularity: Theory and Applications in Active Learning and Stochastic
  Optimization“, JAIR 42, 2011, S. 427–486. [R RevE] https://doi.org/10.1613/jair.3278
- Hollinger & Sukhatme, „Sampling-based robotic information gathering algorithms“ (RIG-Tree/Graph), IJRR 33(9),
  2014, S. 1271–1287. [R AK] Nicht-kurzsichtig, budgetiert, asymptotisch optimal.
- Hitz, Galceran, Garneau, Pomerleau & Siegwart, „Adaptive continuous-space informative path planning for online
  environmental monitoring“, JFR 34(8), 2017, S. 1427–1449. [R AK]
- Popović, Vidal-Calleja, Hitz, Chung, Sa, Siegwart & Nieto, „An informative path planning framework for UAV-based
  terrain monitoring“, Autonomous Robots 44(6), 2020, S. 889–911. [R AK]
- Ma, Liu & Sukhatme, „Informative planning and online learning with sparse Gaussian processes“, ICRA 2017,
  S. 4292–4298. [R AK]
- Arora & Scherer, „Randomized algorithm for informative path planning with budget constraints“, ICRA 2017,
  S. 4997–5004. [R AK]
- Übersicht: Bai, Shan, Chen, Liu & Englot, „Information-Driven Path Planning“, Current Robotics Reports, 2021.
  [R AK]
- [U] Popović et al., Übersicht zu lernbasiertem adaptivem IPP (Robotics and Autonomous Systems, 2024): Titel und
  Autoren nicht geprüft.

### 3.3 Akquisition im Stil der Bayes'schen Optimierung

- Srinivas, Krause, Kakade & Seeger, „Gaussian Process Optimization in the Bandit Setting: No Regret and Experimental
  Design“ (GP-UCB), ICML 2010. [B]
  Die Zieldichte dieser Arbeit, φ = μ + κσ mit κ-Annealing (`acquisition.ucb_density`, `kappa_schedule`), ist eine
  normierte UCB-Akquisition.
- Jones, Schonlau & Welch, „Efficient Global Optimization of Expensive Black-Box Functions“ (EI), J. Global
  Optimization 13(4), 1998, S. 455–492. [R RevE] https://doi.org/10.1023/A:1008306431147
- Frazier, Powell & Dayanik, „A Knowledge-Gradient Policy for Sequential Information Collection“, SIAM J. Control
  Optim. 47(5), 2008, S. 2410–2439. [R RevE] https://doi.org/10.1137/070693424
- Hennig & Schuler, „Entropy Search for Information-Efficient Global Optimization“, JMLR 13, 2012, S. 1809–1837.
  [R RevE] http://jmlr.org/papers/v13/hennig12a.html
- Marchant & Ramos, „Bayesian optimisation for intelligent environmental monitoring“, IROS 2012, S. 2242–2249, und
  „Bayesian optimisation for informative continuous path planning“, ICRA 2014, S. 6136–6143. [R AK]
- Morere, Marchant & Ramos, „Sequential Bayesian optimization as a POMDP for environment monitoring with UAVs“, ICRA
  2017, S. 6381–6388. [R AK]
- Bai, Wang, Chen & Englot, „Information-theoretic exploration with Bayesian optimization“, IROS 2016, S. 1816–1822.
  [R AK]

RevE (§6.2) ordnet ein: BO-Akquisition, optimale Versuchsplanung (A/D/E-Optimalität) und Belief-Space-Planung sind
**keine Alternativen** zur Ergodik. Sie liefern deren Zieldichte; die Ergodik macht daraus eine fahrbare Bahn.
- Kaelbling, Littman & Cassandra, Artificial Intelligence 101(1), 1998, S. 99–134. [R RevE]
  https://doi.org/10.1016/S0004-3702(98)00023-X
- Platt, Tedrake, Kaelbling & Lozano-Pérez, RSS 2010. [R RevE]
  https://www.roboticsproceedings.org/rss06/p37.html

Im Repo gibt es dazu schon alternative Zieldichten: `phi_ei`, `phi_mi`, `phi_lse`, `phi_eid` in
`exploration/common/acquisition.py`. Das ergibt eine billige Sensitivitätsachse „welche Akquisition wird ergodisch
abgedeckt“.

### 3.4 Informationstheoretische Planer

- Charrow, Kahn, Patil, Liu, Goldberg, Abbeel, Michael & Kumar, „Information-theoretic planning with trajectory
  optimization for dense 3D mapping“, RSS 2015. [R AK]
  Trajektorienoptimierung direkt auf MI, das nächste kontinuierliche Gegenstück zur ergodischen TO.
- Charrow, Liu, Kumar & Michael, „Information-theoretic mapping using Cauchy-Schwarz quadratic mutual information“,
  ICRA 2015, S. 4791–4798. [R AK]
- Zhang, Henderson, Karaman & Sze, „FSMI: fast computation of Shannon mutual information for information-theoretic
  mapping“, IJRR 39(9), 2020, S. 1155–1177. [R AK]
- MacDonald & Smith, „Active sensing for motion planning in uncertain environments via mutual information
  policies“, IJRR 38(2–3), 2019, S. 146–161. [R AK]
- Schlotfeldt, Thakur, Atanasov, Kumar & Pappas, „Anytime planning for decentralized multi-robot active information
  gathering“, RA-L 3(2), 2018, S. 1025–1032. [R AK]
- Vergassola, Villermaux & Shraiman, „‘Infotaxis’ as a strategy for searching without gradients“, Nature 445, 2007,
  S. 406–409. [R RevE] https://doi.org/10.1038/nature05464
  Gieriger Entropieabbau, die Mutter der „max-entropy greedy“-Baselines.

### 3.5 Belief-Modelle: GP und Attentive Kernel

- Rasmussen & Williams, „Gaussian Processes for Machine Learning“, MIT Press 2006. [R RevE]
- **Chen, Khardon & Liu, „AK: Attentive Kernel for Information Gathering“, RSS 2022.** [P]
  https://arxiv.org/abs/2205.06426 [B]
  Nicht-stationärer Kernel: gelernte Mischung von RBF-Basiskerneln verschiedener Längenskala plus
  Instanz-Selektion. Laut Abstract verlassen sich IPP-Verfahren auf die Unsicherheit des Modells, und stationäre
  Kernel unterschätzen sie in heterogenen Feldern. Das ist der zweite Kernel der RQ1-Missionen (`ak_belief.py`).
- Paciorek & Schervish, „Nonstationary covariance functions for Gaussian process regression“, NeurIPS 2003. [R AK]
- [U] Chen, Khardon & Liu, Folgearbeit zum AK in IJRR (2024, „Adaptive robotic information gathering via
  non-stationary Gaussian processes“): nicht geprüft.

**Ehrliche Benennung (Bezug zu Protokollpunkt 3a.5):** In der IPP-Literatur ist „Information“ die gemeinsame
(joint) MI bzw. Entropiereduktion des GP-Posteriors. Krause et al. 2008 und Charrow et al. 2015 rechnen mit
log det der Kovarianz, nicht mit der Summe der Randvarianzen. Unsere `uncertainty_proxy` (Summe der Randvarianzen)
und die räumliche KL zwischen aufeinanderfolgenden normierten Beliefs (`belief_change`) sind daher **Proxys**.
Ein Vergleich mit der IPP-Literatur über „Informationsgewinn“ braucht die gemeinsame GP-Entropie. Der Plan sieht
sie in W3-0 `belief_metrics` vor (aus den Beobachtungen neu berechnet); sie sollte als sekundärer Endpunkt
mitlaufen.

### 3.6 Gelernte IPP- und Explorationsplaner

- Rückin, Jin & Popović, „Adaptive Informative Path Planning Using Deep Reinforcement Learning for UAV-based Active
  Sensing“, ICRA 2022, S. 4473–4479. [B] https://doi.org/10.1109/ICRA46639.2022.9812025
- Cao u. a., „CAtNIPP: Context-Aware Attention-based Network for Informative Path Planning“, CoRL 2022, PMLR 205.
  [B, Autorenliste offen] https://proceedings.mlr.press/v205/cao23b.html
- Cao u. a., „ARiADNE“, ICRA 2023. [B, Autorenliste offen] https://arxiv.org/abs/2301.11575
- Diffusionsbasierte IPP/Active Search (2025/26, sehr nah):
  - Lew, Cao, Tan & Sartoretti, „AID: Agent Intent from Diffusion for Multi-Agent Informative Path Planning“, arXiv
    2512.02535. [B] https://arxiv.org/abs/2512.02535
  - Karaf, Sautenkov, Martynov & Tsetserukou, „DIFF-IPPO“, arXiv 2606.16780. [B]
    https://arxiv.org/abs/2606.16780
  - Banerjee & Schneider, „Cost-Aware Diffusion Active Search“, arXiv 2602.19538. [B]
    https://arxiv.org/abs/2602.19538
  - **Abgrenzung:** Ziel ist dort Informationsgewinn oder Return. Es gibt keine Ergodizität, keine Glattheit über
    B-Splines und keinen Warm-Start eines ergodischen Solvers.
- Ergodik bei Active Search:
  - Coffin, Abraham, Sartoretti, Dillstrom & Choset, „Multi-Agent Dynamic Ergodic Search with Low-Information
    Sensors“, ICRA 2022, S. 11480–11486. [R RevE] https://doi.org/10.1109/ICRA46639.2022.9812037
    MI-basierte Zieldichte für binäre Sensoren.
  - Abraham, Prabhakar & Murphey, „An Ergodic Measure for Active Learning From Equilibrium“, IEEE T-ASE 18(3),
    2021, S. 917–931. [B] https://doi.org/10.1109/TASE.2020.3043636

### 3.7 Die Kernfrage von RQ1: Wann ist Ergodik für Informationsgewinn sinnvoll?

- **Dressel & Kochenderfer, „On the Optimality of Ergodic Trajectories for Information Gathering Tasks“, ACC 2018,
  S. 1855–1861.** [R RevE] https://doi.org/10.23919/ACC.2018.8430857
  RevE (§6.2) fasst zusammen: Ergodik ist dann die optimale Strategie, wenn die Informationsdichte einer Region bei
  jeder wiederholten Messung um einen festen Faktor abnimmt (Submodularität bei wiederholten Messungen).

**Konsequenzen für das Design von RQ1:**
1. **Die Antwort hängt am Messmodell.** Unser Modell: GP-Punktsensor mit Rauschen 0,05. Eine zweite Messung am
   selben Ort reduziert die Varianz dort nur noch wenig. Das ist submodular, aber nicht mit festem Faktor. Ein
   gieriges MI-Verfahren ist in diesem Modell nahezu (1 − 1/e)-optimal für die *Platzierung* (Krause et al. 2008).
   Wenn `igreedy` stark abschneidet, ist das also erwartbar und keine Schwäche der Untersuchung. Die Thesis sollte
   das vorab so einordnen.
2. **Wo Ergodik Vorteile haben sollte:** Die Bahn ist nicht-kurzsichtig und hat eine Abdeckungsgarantie; das hilft
   gegen lokale Optima in nicht-konvexen Informationslandschaften (RevE §6.2). Außerdem verteilt Ergodik die Messungen
   proportional zur Dichte, das hilft bei Fehlspezifikation (falsche Längenskala). Die Sensitivitäten S2
   (Längenskala) und S7 (Rauschen) im Plan prüfen genau das.
3. **Die primäre Metrik muss die Rekonstruktion des Beliefs sein und nicht `E_truth`.** Das ist durch W0a
   bestätigt: gpgoal gewinnt `E_truth` und verliert bei der Rekonstruktion. Das deckt sich mit der Trennung in
   der Literatur zwischen „Ziel finden“ (Active Search) und „Feld kartieren“ (IPP-Monitoring).

### 3.8 Baselines, die ein Gutachter erwarten würde

Stand des Plans: Satz M1 in `02_research_plan.md` §1.

| Baseline | Literatur | Im Code? | Im Plan M1? | Aufwand | Empfehlung |
|---|---|---|---|---|---|
| Lawnmower/Boustrophedon mit Anfahrt | Choset 2000; Galceran 2013 | ja (`lawnmower_round_fn`) | ja | – | behalten |
| Random Walk | Miller 2016 (als Baseline) | ja | ja | – | behalten |
| Gierige Varianzreduktion („uncertainty sampling“) | Krause 2008; Infotaxis | ja (`igreedy`). **Achtung:** heuristisch: entfernt die Varianz in einer Planungsscheibe r = 0,06, ohne den GP zu aktualisieren (`mission_baselines.py:167-227`) | ja | – | behalten, im Text als Heuristik benennen |
| Gieriges UCB-Folgen (GP-UCB-artig) | Srinivas 2010 | ja (`cgreedy`) | ja | – | behalten |
| **GP-konsistentes gieriges MI** (Schritt mit maximaler gemeinsamer Entropiereduktion; Rang-1-Update des GP-Posteriors auf dem 64×64-Gitter) | Krause 2008; Singh 2007; Binney 2013 | nein | nein | **mittel** (~0,5 Tag Code + Tests; Laufzeit wie `igreedy` × ~3) | **empfohlen als Zusatz zu E1.1, falls `igreedy` unter den besten 3 ist**. Es ist die Baseline, die ein IPP-Gutachter zuerst erwartet. Sonst nur als Begrenzung nennen |
| **Ergodischer Feedback-Regler (SMC, gierig)** | Mathew & Mezić 2011 | **ja** (`greedy_ergodic_path_fn`, Kürzel `smc`) | **nein** | **billig** (vorhanden) | **empfohlen:** zeigt, ob Lernen oder TO mehr bringt als die einfachste ergodische Regel. Gutachter aus dem Ergodik-Umfeld erwarten sie |
| TSVEC und Sun FM-Stein von naivem Start | Li 2026; Sun 2025 | ja (`tsvec_svgd.py`, `sun_refine.py`) | **nein** (nur Adam) | billig bis mittel (Sun ≈ 24 s je 16er-Ensemble) | Der Auftrag RQ1.3 nennt sie ausdrücklich. **Mindestens auf dem reduzierten Satz M1c/E1.6 aufnehmen** oder die Abwesenheit begründen (RQ2 deckt die Solver ohne Belief ab) |
| TSP über die Top-k-UCB-Punkte | Held-Karp/2-opt | ja (`tsp_path_fn`) | nein | billig | optional; als „informierte nicht-ergodische“ Baseline nützlich |
| HEDAC (Wärmeleitungs-Potentialfeld) | Ivić 2017 | nein | nein | mittel (~0,5 Tag) | nicht aufnehmen. Begründung: Fourier-SMC deckt das „klassische ergodische Feedback“ ab; als Begrenzung nennen |
| Nicht-kurzsichtiges samplingbasiertes IPP (RIG-Tree, MCTS) | Hollinger & Sukhatme 2014; Chen & Liu 2019 (Pareto-MCTS, RSS, [R AK]) | nein | nein | hoch (1–2 Tage, Tuning) | nicht aufnehmen. Ehrlich als Begrenzung nennen; der Vergleich lautet „ergodisch vs. kurzsichtig-informationsgierig“ |
| BO für kontinuierliches IPP | Marchant & Ramos 2014 | nein | nein | hoch | nicht aufnehmen, Begrenzung |
| Gelernte RL-IPP (CAtNIPP, Rückin) | §3.6 | nein | nein | sehr hoch (Training, anderes Setting) | nicht aufnehmen. Begründung: anderes Ziel (Return/Info), keine Glattheit |
| Pushforward-CFM je Dichte | Aghazadeh 2026 | nein | nein | hoch (Training je φ, also je Runde) | nicht aufnehmen. Begründung: im Active Sensing ändert sich φ jede Runde. Das ist genau der Amortisierungsvorteil, den die Arbeit beansprucht |

**Empfehlungen an den Plan** (vor E1.1 durch W0d-2 bzw. den Autor des Missionsrunners zu entscheiden, hier nur
begründet vorgeschlagen):
- (a) `smc` in M1 aufnehmen. Kosten etwa wie `cgreedy`, kein GPU-Bedarf.
- (b) TSVEC und Sun von naivem Start mindestens in M1c.
- (c) GP-konsistentes gieriges MI als bedingte Zusatzbaseline, mit Vorab-Regel „falls `igreedy` unter den besten 3
  in E1.1“. Diese Regel muss vor E1.1 festgelegt werden, sonst ist die Wahl datengetrieben.
- (d) Gemeinsame GP-Entropie als sekundärer Informationsendpunkt (siehe §3.5).

---

## Abschnitte 4–6

Folgen in W1b: gelernte Trajektorien-Priors und Warm-Starts, Flow Matching und Few-Step-Generierung, Guidance und
Inferenzzeit-Skalierung, Positionierungstabelle, W6-Kandidaten.

## Anhang: Zählung (Abnahmekriterium W1a)

- Referenzen in §1–3 mit Link aus geprüfter Quelle ([P], [R] oder [B] mit DOI/arXiv/Proceedings-URL): **42**.
- Weitere [P]/[R]/[B] ohne gesicherten Link: etwa 30.
- [U] (unverifiziert, markiert): 2 Einträge, dazu 5 Labor-Zugehörigkeiten.
- Link-Klick-Prüfung: **offen** (Webzugang in dieser Sitzung gesperrt).
