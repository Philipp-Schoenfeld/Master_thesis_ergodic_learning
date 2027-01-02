# 03 Related Work: Stand der Forschung und Einordnung

Stand: 2026-12-20. Abschnitte 1–3: W1a (Claude Code). Abschnitte 4–6 (gelernte Warm-Starts, Flow Matching und
Few-Step-Generierung, Guidance und Inferenzzeit-Skalierung, Positionierungstabelle, W6-Rangliste): W1b (Claude Code).

Dieses Dokument **baut auf** `related_work/related_work_recherche.md` und `related_work/related_work.bib`
(Stand 2026-12-01) auf und wiederholt sie nicht. Neu sind:
- der Fokus auf die Forschungsfragen dieses Programms (RQ1 Active Sensing, RQ2 Prior),
- die Gruppen und Labore,
- die Metrik-Landkarte und die Liste der Baselines, die ein Gutachter erwarten würde,
- die IPP-Klassiker, die bisher fehlten.

## Quellenprüfung am 20.12.2026

**[W]** kennzeichnet die im [Prüfregister](related_work_check/W1c_verification.md) verlinkte Fassung.
Für Preprints gelten die Autorenliste und das Einreichungsjahr auf arXiv. Eine spätere Konferenzzuordnung
ist dadurch nicht belegt. Bei abweichenden Angaben im Fließtext ist die verlinkte Fassung maßgeblich.
Das Register unterscheidet Metadaten von der inhaltlichen Einordnung. Die Rohdateien enthalten auch
Fehlzuordnungen der automatischen Titelsuche und eignen sich nicht als Bibliographie.
RevE bezeichnet den Übersichtsartikel von Sun et al. (§1.2), AK den Beitrag von Chen et al. (§3.5).
C-Nummern verweisen auf die projektinterne Evidenzkarte.

---

## 1. Ergodische Abdeckung: Metriken, Löser, Gruppen

### 1.1 Die Grundidee und die klassische spektrale Metrik

Ergodische Abdeckung verlangt, dass die **zeitgemittelte Aufenthaltsverteilung** einer Bahn einer Zieldichte φ
entspricht. Der Abstand heißt Ergodikmetrik. Mathew und Mezić definieren ihn als Sobolev-Norm negativer Ordnung über
Fourier-Koeffizienten. Darauf beruhen der SMC-Feedback-Regler und alle Fourier-basierten Trajektorienoptimierer:

- Mathew & Mezić, „Spectral Multiscale Coverage: A uniform coverage algorithm for mobile sensor networks“, IEEE CDC
  2009, S. 7872–7877. [W] https://doi.org/10.1109/CDC.2009.5400401
- Mathew & Mezić, „Metrics for ergodicity and design of ergodic dynamics for multi-agent systems“, Physica D
  240(4–5), 2011, S. 432–442. [W] https://doi.org/10.1016/j.physd.2010.10.010
- Miller & Murphey, „Trajectory optimization for continuous ergodic exploration on the motion group SE(2)“, IEEE CDC
  2013, S. 4517–4522. [W] https://doi.org/10.1109/CDC.2013.6760585
- Miller, Silverman, MacIver & Murphey, „Ergodic Exploration of Distributed Information“, IEEE T-RO 32(1), 2016,
  S. 36–52. [W] https://doi.org/10.1109/TRO.2015.2500441
  Die Zieldichte ist dort eine *Expected Information Density* (Fisher-Information) aus dem Belief. Das ist die
  Vorlage für „Belief → Zielverteilung → ergodische Bahn“, also für die Missionen dieser Arbeit. Laut RevE
  (§6.2) schlägt Ergodik dort drei gierige Informations-Baselines und Random Walk und erreicht als einziges
  Verfahren 100 % Erfolg.
- Mavrommati, Tzorakoleftherakis, Abraham & Murphey, „Real-Time Area Coverage and Target Localization Using
  Receding-Horizon Ergodic Exploration“, IEEE T-RO 34(1), 2018, S. 62–80. [W]
  https://doi.org/10.1109/TRO.2017.2766265

**Bezug zur Arbeit.** `E_param` und `E_arclen` sind diese Fourier-Metrik (Mathew-Mezić-Gewichte, K = 8–10 Moden).
`E_param` mittelt über die Zeit der Bahnparametrisierung. `E_arclen` gewichtet nach Bogenlänge, das entspricht dem
Abfahren mit konstanter Geschwindigkeit.

**Befund für die Arbeit:** In der Literatur ist die Ergodikmetrik fast immer zeitparametrisiert, weil die Bahn aus
einer Dynamik mit Stellgröße entsteht. Unser Fall ist anders: geometrische B-Splines ohne Zeitgesetz. Erst dadurch
wird die Wahl zwischen `E_param` und `E_arclen` zu einer echten Modellierungsentscheidung. Die Thesis muss sie
begründen; das ist die offene Nutzerentscheidung aus dem Auftrag.

Nächste Verwandte zu Zeit und Strecke:
- Dong, Berger & Abraham, „Time Optimal Ergodic Search“, RSS 2023. [W]
  https://doi.org/10.15607/RSS.2023.XIX.082
- dieselben, „Time-optimal ergodic search: Multiscale coverage in minimum time“, IJRR 2024. [W]
  https://doi.org/10.1177/02783649241273597

### 1.2 Alternative Metriken (Metrik-Landkarte)

| Metrik | Kernpapier(e) | Stärke / Schwäche | In dieser Arbeit |
|---|---|---|---|
| Fourier/Sobolev (spektral) | Mathew & Mezić 2011 | analytisch, billig auf Rechtecken; Kosten wachsen exponentiell mit der Dimension; glättet scharfe Ränder | `E_param`/`E_arclen`, Solver-Ziel |
| Kernel-Ergodik | Sun, Gaggar, Trautman & Murphey, „Fast Ergodic Search With Kernel Functions“, IEEE T-RO 41, 2025, S. 1841–1860. [W] https://doi.org/10.1109/TRO.2025.3543298 | linear in der Dimension, Lie-Gruppen | nein |
| MMD-Ergodik | Hughes, Warren, Lee, Ramos & Abraham, „Ergodic Trajectory Optimization on Generalized Domains Using Maximum Mean Discrepancy“, arXiv 2410.10599 (ICRA 2025 laut bib). [W] https://arxiv.org/abs/2410.10599 | nur Samples, beliebige Domänen und Punktwolken | nein; strukturell ähnlich der Partikel-Konditionierung |
| Kernel Mean Embedding, unendlicher Horizont | Hughes & Abraham, „Infinite-Horizon Ergodic Control via Kernel Mean Embeddings“, arXiv 2604.01023, 2026. [W] https://arxiv.org/abs/2604.01023 | Langzeit-Coverage, Gedächtnis über Runden | konzeptionell nahe an der Coverage-Schuld über Runden |
| Numerische Konditionierung (Log-MMD) | Lahrach, Hughes & Abraham, „Search at Scale: Improving Numerical Conditioning of Ergodic Coverage Optimization for Multi-Scale Domains“, arXiv 2512.05229, 2025. [W] https://arxiv.org/abs/2512.05229 | Domänen mit mehreren Skalen | nein |
| Sinkhorn / optimaler Transport | Sun, Pinosky & Murphey 2025 (s. §2.2) führen eine Sinkhorn-Fluss-Variante ein. Grundlagen: Cuturi, „Sinkhorn Distances“, NeurIPS 2013 [W arXiv 1306.0895]; Feydy et al., AISTATS 2019 [W arXiv 1810.08278] | robust bei nicht-glatten Dichten mit unregelmäßigem Träger; bei Samples Kosten O(N²) je Iteration | ErgLoss im Training (Sinkhorn via `geomloss`) |
| Stein-/Score-basiert (KL) | Sun et al. 2025 (Stein-Variational-Gradient-Fluss als Referenzfluss) | braucht nur den Score, robust bei unnormierten Dichten | Sun-FM-Stein = Lehrer und Refiner (`sun_refine.py`) |
| Wärmeleitung/Potentialfeld (HEDAC) | Ivić, Crnković & Mezić, IEEE T-Cybernetics 47(8), 2017, S. 1983–1993. [W] https://doi.org/10.1109/TCYB.2016.2634400 · FEM-Variante mit Nebenbedingungen: Ivić, Sikirica & Crnković, Eng. Appl. of AI 116, 2022, 105441 [W] | Hindernisse natürlich, Feedback statt Optimierung | nein (mögliche Baseline, §3.6) |
| Laplace-Beltrami (Flächen, Meshes) | Dong, Xu, Gutow, Choset & Abraham, „Ergodic Exploration over Meshable Surfaces“, ICRA 2025, S. 13088–13094. [W] https://doi.org/10.1109/ICRA55743.2025.11127626 · Bilaloglu, Löw & Calinon, „Tactile Ergodic Coverage on Curved Surfaces“, IEEE T-RO 41, 2025, S. 1421–1435 [W] https://doi.org/10.1109/TRO.2025.3532513 | Geodäsie statt euklidischer Abstand | LBO-Spektralkonditionierung, `LB_Ergodic`; TSVEC nutzt LBO auf Punktwolken |
| Tensor-Train (hohe Dimension) | Shetty, Silvério & Calinon, „Ergodic Exploration Using Tensor Train“, IEEE T-RO 38(2), 2022, S. 906–921. [W] https://doi.org/10.1109/TRO.2021.3087317 | SE(3)/Posen | nein |

**Überblick:** Sun, Bilaloglu, Rao, Ivić, Sartoretti, Fitzsimons, Abraham, Calinon & Murphey, „Ergodic Control and
Controlled Diffusion for Robot Learning: Review and Tutorial“, arXiv 2609.13295, 2026. [W]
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
| Murphey Lab, Northwestern Univ. (Center for Robotics and Biosystems; Angabe aus dem Sun-PDF) | T. Murphey, M. M. Sun, A. Pinosky, A. Prabhakar, J. Kwon; früher L. Miller, A. Mavrommati, I. Abraham | Begründer der ergodischen Trajektorienoptimierung; EID; Kernel-Ergodik; Flow-Matching-Ergodik (LQR); volumetrische Ergodik | **Lehrer und Refiner** (Sun FM-Stein); Vergleich mit Sun vom Betreuer gewünscht |
| Abraham Lab, Yale Univ. (Angabe aus dem Sirigiri-PDF) | I. Abraham, C. Hughes, D. Dong, C. Lerch, D. Lee | Stein Variational Ergodic Search, MMD-Ergodik, zeitoptimale Ergodik, CBF-Sicherheit, Meshes | Adam-SVGD baut auf SVES auf |
| F. Ramos, Univ. Sydney / NVIDIA (Angabe aus dem Sirigiri-PDF) | F. Ramos, S. Sirigiri | Stein-Methoden (SV-MPC), SVES, Signatur-Kernel-ES; früher Bayes'sche Optimierung für IPP (Marchant & Ramos) | Brücke Stein ↔ IPP |
| [Calinon, Idiap](https://www.idiap.ch/~scalinon/cv.htm) [W] | S. Calinon, C. Bilaloglu, T. Löw, S. Shetty | HEDAC auf Flächen und Punktwolken, Tensor-Train, ergodische Imitation | LBO/Flächen, 3D-Ausblick |
| [Mezić, UCSB](https://me.ucsb.edu/people/igor-mezic) / [Ivić, Rijeka](https://riteh.uniri.hr/en/osoba/stefan-ivic/) [W] | I. Mezić, S. Ivić | spektrale Metrik, SMC, HEDAC, Suchstrategien (MH370) | Metrikgrundlage |
| Choset, CMU Robotics Institute | H. Choset, E. Ayvali, H. Salman, A. Rao, G. Sartoretti ([NUS](https://cde.nus.edu.sg/me/staff/sartoretti-guillaume-a/) [W]) | stochastische TO für Ergodik mit Hindernissen, spektrale Multi-Agent-Zuteilung (RL), maßerhaltende Flüsse | Hindernis-Benchmarks; gelernte Spektralzuteilung |
| [Chalvatzaki, PEARL, TU Darmstadt](https://pearl-lab.com/people/georgia-chalvatzaki/) [W] | G. Chalvatzaki, J. Li, Y. Jin, S. Teng, D. Gong | TSVEC: präkonditioniertes SE(3)-SVGD für Punktwolken-Coverage | **nachgelagerter Solver** der Arbeit |
| [Kochenderfer, Stanford](https://hai.stanford.edu/people/mykel-kochenderfer) [W] | L. Dressel, M. Kochenderfer | wann Ergodik für Informationsgewinn optimal ist; gelernte Informationskarten | **Kernfrage RQ1** |
| Pishro-Nik, UMass Amherst (Angabe aus dem PDF) | E. Aghazadeh u. a. | gelernte Pushforward-Maps (OT-CFM) für ergodische Bahnen | engste Konkurrenz beim „gelernten Ergodischen“ |

---

## 2. Ergodische Suche mit Stein-Methoden und Flow-Matching-Lösern

### 2.1 Stein Variational Gradient Descent über Trajektorien

- Liu & Wang, „Stein Variational Gradient Descent: A General Purpose Bayesian Inference Algorithm“, NeurIPS 29,
  2016. [W] https://arxiv.org/abs/1608.04471
- **Lee, Lerch, Ramos & Abraham, „Stein Variational Ergodic Search“ (SVES), RSS 2024.** [W]
  https://doi.org/10.15607/RSS.2024.XX.001 · arXiv 2406.11767 [W]
  - Ergodische TO wird als Inferenz über Trajektorien formuliert. SVGD optimiert eine Menge von Kandidatenbahnen
    parallel auf der GPU. Der Kernel stößt die Kandidaten voneinander ab und hält die Menge vielfältig.
  - Grundlage von `exploration/common/adam_svgd.py`.
  - **Wichtig für RQ2:** Die Kopplung der Kandidaten über den Kernel ist der *gewollte* Mechanismus von SVES. Unser
    Befund R1-B2 („SVGD koppelt Batch-Kandidaten“) beschreibt also das Verfahren selbst und keinen Fehler. Die
    Konsequenz im Plan ist trotzdem richtig: Ein Ensemble mit N = 16 Kandidaten ist ein anderes Verfahren als
    16 unabhängige Läufe. Verschiedene Inits dürfen deshalb nicht in denselben Batch.
- Sirigiri, Hughes, Abraham & Ramos, „Diversifying Parallel Ergodic Search: A Signature Kernel Evolution Strategy“,
  NeurIPS 2025. [W]
  - Der Signatur-Kernel ersetzt den punktweisen RBF-Kernel von SVES und verteilt die Kandidaten besser.
  - Eine ableitungsfreie ES-Variante kommt hinzu.
  - Baseline `SigKernel_CMA` im Repo.
- **Li, Jin, Teng, Gong & Chalvatzaki, „Stein Variational Ergodic Surface Coverage with SE(3) Constraints“ (TSVEC),
  arXiv 2603.09458, 2026.** [W] https://arxiv.org/abs/2603.09458
  - Präkonditioniertes SE(3)-SVGD als *sampling-as-optimization* für Coverage von Punktwolken-Flächen.
  - Laut Abstract liegt die Schwierigkeit in der nicht-konvexen Landschaft und in den SE(3)-Nebenbedingungen. Der
    Präkonditionierer soll die Konvergenz beschleunigen.
  - Genau hier setzt der gelernte Warm-Start an (RQ2.2): Er soll die Iterationen bis zur Zielqualität senken.
- Weitere Stein-TO (Kontext):
  - Lambert, Fishman, Fox, Boots & Ramos, „Stein Variational Model Predictive Control“, CoRL 2020. [W]
    https://arxiv.org/abs/2011.07641
  - Power & Berenson, „Constrained Stein Variational Trajectory Optimization“, IEEE T-RO 40, 2024. [W]
    https://arxiv.org/abs/2308.12110
- Ayvali, Salman & Choset, „Ergodic Coverage In Constrained Environments Using Stochastic Trajectory
  Optimization“, IROS 2017. [W]
  https://arxiv.org/abs/1707.04294
  STOMP-artige stochastische TO mit Hindernissen. Methodisch der Vorläufer der Sampling-Löser.

### 2.2 Flow Matching als Steuerung (nicht als gelerntes Netz)

- **Sun, Pinosky & Murphey, „Flow Matching Ergodic Coverage“, RSS 2025.** [W]
  https://www.roboticsproceedings.org/rss21/p051.pdf [W] · arXiv 2504.17872 [W]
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
| Aghazadeh, Malekzadeh, Ghasemi & Pishro-Nik, „Ergodic Trajectory Design by Learned Pushforward Maps: Provable Coverage via Conditional Flow Matching“, arXiv 2605.13063, 2026 [W]. https://arxiv.org/abs/2605.13063 | OT-CFM-Map, die eine analytische, gleichmäßig ergodische Latentbahn auf eine Zieldichte schiebt | Laut Abstract „once trained for a given target density“: **eine Map je Zieldichte**. Hier konditioniert *ein* Netz auf beliebige Dichten, gibt glatte B-Splines aus und plant belief-getrieben neu. Eine Übertragung derselben Map auf wechselnde Beliefs ist damit nicht gezeigt. |
| Rao, Sartoretti & Choset, „Learning Heterogeneous Multi-Agent Allocations for Ergodic Search“, ICRA 2024, S. 12345–12352 [W]. https://doi.org/10.1109/ICRA57147.2024.10611297 | RL-Zuteilung von Spektralbändern auf Agenten | lernt die Aufgabenverteilung im Spektralraum, nicht die Bahn |
| Dressel & Kochenderfer, „Using Neural Networks to Generate Information Maps for Mobile Sensors“, CDC 2018 [W]. https://arxiv.org/abs/1809.10012 | CNN erzeugt die Informationskarte (Zieldichte) | lernt *was* abgedeckt wird, nicht *wie* |
| (W1b) Chen u. a., „3D-CovDiffusion: 3D-Aware Diffusion Policy for Coverage Path Planning“, arXiv 2510.03011 [W] | Diffusion Policy erzeugt Abdeckungspfade aus Punktwolken | nächster Verwandter für „Punktwolke → Abdeckungsbahn“, aber **nicht ergodisch** (geometrische Vollabdeckung, keine Zieldichte) |

**Stütze aus dem Review (W1b) [RevE, Schlussabschnitt vor dem Literaturverzeichnis; Zeile ~6515 der extrahierten Textfassung]:** Sun et al. 2026 nennen die
Verbindung moderner gelernter (Imitations-)Policies mit ergodischer Steuerung ausdrücklich als offene Herausforderung
und schlagen vor, Stein-Formulierungen könnten „den gelernten Score von Diffusionsmodellen direkt nutzen“. Das stützt
die Lücke, die diese Arbeit besetzt, und liefert eine Zukunftsidee (§6.6, verworfen für W6).

**Positionierung (Satzbaustein, EN):**
> The reviewed methods include per-instance trajectory optimization and learned maps fitted to individual
> target densities. We study whether one density-conditioned B-spline generator can supply useful initial
> trajectories for Stein solvers as the belief changes, and measure its benefit at matched travel distances
> and end-to-end compute budgets.

**Nachtrag 02.01.2027:** Die zweite Suche fand sechs weitere nahe Arbeiten, darunter MADP (Diffusions-Policy für wechselnde Dichten, arXiv 2509.17244) und MUFM-RPL (Flow Matching für ergodische Abdeckung, ACC 2026, Inhalt noch ungelesen). Die aktuelle Abgrenzung steht in [13_literature_deep_dive.md](13_literature_deep_dive.md), Abschnitte 4 und 7.

**W1c-Neuheitsprüfung (2026-12-20, arXiv-API, 18 Abfragen, 280 Treffer, 243 verschiedene arXiv-Versionskennungen;
`related_work_check/novelty_queries*.txt`, `novelty_arxiv*.csv`).** Gesucht wurde mit ergodic × {flow matching,
diffusion, learned/learning, amortized, neural/generative, imitation, warm start, Stein variational} sowie mit
IPP/Active Sensing/Coverage Path Planning × {diffusion, flow matching}. **In den gesichteten Treffern fand sich kein über Zieldichten amortisierter Generator ergodischer Bahnen mit nachgelagerter Stein-Verfeinerung.** Neu gefundene nächste
Verwandte, alle [W], Titel und Autoren über die arXiv-API geprüft:

| Arbeit | Was | Unterschied |
|---|---|---|
| Xu, Bilaloglu, Li & Calinon, „Ergodic Imitation for Adaptive Exploration around Demonstrations“, arXiv 2605.13996, 2026 | Ergodische Steuerung, deren Zieldichte aus Demonstrationen gebildet wird, für adaptive Exploration bei Fehlanpassung | kombiniert Imitation und Ergodik, die Bahn wird aber weiter je Instanz per ergodischer Steuerung erzeugt; kein amortisierter Generator |
| Brown & Prabhakar, „Language-guided Ergodic Control for Precise Search Specifications“, arXiv 2612.10000, 2026 | Sprache legt Suchregionen und Suchintensität (die Zieldichte) fest | lernt wie Dressel & Kochenderfer 2018, *was* abgedeckt wird, nicht *wie* |
| Silva, Kiran & Ayanian, „Anisotropic Diffusion-Driven Ergodic Coverage in Multi-Robot Systems“, arXiv 2605.24125, 2026 | anisotrope Wärmeleitungs-Ergodik (HEDAC-Linie) | klassischer Löser, kein Lernen |
| Schneyer u. a., „ErgoSurf: Ergodic Control for the Coverage of Unknown Surfaces“, arXiv 2608.06208, 2026; Beber, Bilaloglu, Lamon u. a., „Autonomous Ergodic Robotic Palpation for Elastic Mapping of Curved Soft Tissues“, arXiv 2611.34670, 2026 | Ergodik auf (unbekannten) Flächen, Kontaktaufgaben | Flächen-Ergodik ohne gelernten Prior; relevant für den 3D-Ausblick |
| Sarkar u. a., „DiffVAS: Diffusion-Guided Visual Active Search in Partially Observable Environments“, arXiv 2605.15519, 2026 | Diffusion für visuelle aktive Suche | informationsgetrieben, nicht ergodisch (gehört zu §3.6) |
| Gu, Meng, Lin, Wu & Kuang, „Generative Spectrum Cartography: Unified Reconstruction and Active Sensing via Diffusion Models“, arXiv 2512.20108, 2025 | Diffusions-Prior für Rekonstruktion und Messauswahl | Diffusion als Belief-Prior, nicht als Bahngenerator (§3.6) |

**Grenze der Recherche.** Ergänzend zur arXiv-API wurden für 2025–2026 die Begriffe „learned ergodic“,
„ergodic flow matching“, „ergodic diffusion policy“, „amortized ergodic coverage“ und „informative path planning“
mit „diffusion“ und „flow matching“ im Web gesucht. Eine vollständige Scholar-Auswertung liegt nicht vor.
[DIFF-IPPO](https://arxiv.org/abs/2606.16780) erzeugt bereits globale Bahnen aus Belief-Karten und bewertet
die Objektdetektion. [Aghazadeh et al.](https://arxiv.org/abs/2605.13063) trainieren für eine vorgegebene Dichte.
Der engere Beitrag ist der Test eines über wechselnde Dichten geteilten Priors als Ergodik-Warmstart.
Die Suche belegt keinen Erstanspruch.

---

## 3. Informative Path Planning (IPP) und Active Sensing

### 3.1 Klassische Abdeckung (Lawnmower)

- Choset, „Coverage of Known Spaces: The Boustrophedon Cellular Decomposition“, Autonomous Robots 9(3), 2000,
  S. 247–253. [W]
- Galceran & Carreras, „A survey on coverage path planning for robotics“, RAS 61(12), 2013, S. 1258–1276. [W]
  https://doi.org/10.1016/j.robot.2013.09.004

CPP will jeden Punkt einmal überdecken (mengenbasiert). Ergodik will Aufenthaltszeit proportional zur Dichte
(verteilungsbasiert). Bei uniformem φ und gleichmäßigem Lawnmower fallen beide zusammen. Lawnmower ist deshalb
die natürliche Baseline für frühe Runden, in denen der Belief noch fast uniform ist.

### 3.2 GP-basiertes IPP und Submodularität

- Krause, Singh & Guestrin, „Near-optimal sensor placements in Gaussian processes: theory, efficient algorithms and
  empirical studies“, JMLR 9, 2008, S. 235–284. [W]
  Begründet die Wahl über gegenseitige Information (MI) bei GPs und die (1 − 1/e)-Garantie des gierigen Verfahrens
  über Submodularität.
- Krause & Guestrin, „Nonmyopic active learning of Gaussian processes: an exploration–exploitation approach“, ICML
  2007, S. 449–456. [W]
- Singh, Krause, Guestrin, Kaiser & Batalin, „Efficient planning of informative paths for multiple robots“, IJCAI
  2007, S. 2204–2211. [W] Journal-Fassung: Singh, Krause, Guestrin & Kaiser, „Efficient Informative Sensing using
  Multiple Robots“, JAIR 34, 2009 [W] https://doi.org/10.1613/jair.2674 (für Zitate die Journal-Fassung bevorzugen)
- Binney, Krause & Sukhatme, „Optimizing waypoints for monitoring spatiotemporal phenomena“, IJRR 32(8), 2013,
  S. 873–888. [W]
- Low, Dolan & Khosla, „Information-theoretic approach to efficient adaptive path planning for mobile robotic
  environmental sensing“, ICAPS 2009. [W]
- Golovin & Krause, „Adaptive Submodularity: Theory and Applications in Active Learning and Stochastic
  Optimization“, arXiv 1003.3967, 2010. [W] https://arxiv.org/abs/1003.3967

- Hollinger & Sukhatme, „Sampling-based robotic information gathering algorithms“ (RIG-Tree/Graph), IJRR 33(9),
  2014, S. 1271–1287. [W] https://doi.org/10.1177/0278364914533443 Nicht-kurzsichtig, budgetiert, asymptotisch
  optimal.
- Hitz, Galceran, Garneau, Pomerleau & Siegwart, „Adaptive continuous-space informative path planning for online
  environmental monitoring“, JFR 34(8), 2017, S. 1427–1449. [W]
- Popović, Vidal-Calleja, Hitz, Chung, Sa, Siegwart & Nieto, „An informative path planning framework for UAV-based
  terrain monitoring“, Autonomous Robots 44(6), 2020, S. 889–911. [W]
- Ma, Liu & Sukhatme, „Informative planning and online learning with sparse Gaussian processes“, ICRA 2017,
  S. 4292–4298. [W]
- Arora & Scherer, „Randomized algorithm for informative path planning with budget constraints“, ICRA 2017,
  S. 4997–5004. [W]
- Übersicht: Bai, Shan, Chen, Liu & Englot, „Information-Driven Path Planning“, Current Robotics Reports, 2021.
  [W] https://doi.org/10.1007/s43154-021-00045-6
- Übersicht: Popović, Ott, Rückin & Kochenderfer, „Learning-based methods for adaptive
  informative path planning“, Robotics and Autonomous Systems, 2024, Art. 104727. [W]
  https://doi.org/10.1016/j.robot.2024.104727 · arXiv 2404.06940
- (W1c, neu, relevant für RQ1 Lawnmower gegen IPP) Jakkala, Agarwal, O'Kane & Akella, „Informative Path Planning with
  Guaranteed Estimation Uncertainty“, arXiv 2602.05198, 2026 [W]. Laut Abstract: Boustrophedon-Lawnmower garantiert
  geometrische Abdeckung, misst aber in vorhersagbaren Regionen zu oft; IPP nutzt räumliche Korrelation. Das ist genau
  der Zielkonflikt der RQ1-Baselines.

### 3.3 Akquisition im Stil der Bayes'schen Optimierung

- Srinivas, Krause, Kakade & Seeger, „Gaussian Process Optimization in the Bandit Setting: No Regret and Experimental
  Design“ (GP-UCB), ICML 2010. [W]
  Die Zieldichte dieser Arbeit, φ = μ + κσ mit κ-Annealing (`acquisition.ucb_density`, `kappa_schedule`), ist eine
  normierte UCB-Akquisition.
- Jones, Schonlau & Welch, „Efficient Global Optimization of Expensive Black-Box Functions“ (EI), J. Global
  Optimization 13(4), 1998, S. 455–492. [W] https://doi.org/10.1023/A:1008306431147
- Frazier, Powell & Dayanik, „A Knowledge-Gradient Policy for Sequential Information Collection“, SIAM J. Control
  Optim. 47(5), 2008, S. 2410–2439. [W] https://doi.org/10.1137/070693424
- Hennig & Schuler, „Entropy Search for Information-Efficient Global Optimization“, JMLR 13, 2012, S. 1809–1837.
  [W] https://jmlr.org/papers/v13/hennig12a.html
- Marchant & Ramos, „Bayesian optimisation for intelligent environmental monitoring“, IROS 2012, S. 2242–2249, und
  „Bayesian optimisation for informative continuous path planning“, ICRA 2014, S. 6136–6143. [W]
  https://doi.org/10.1109/ICRA.2014.6907763
- Morere, Marchant & Ramos, „Sequential Bayesian optimization as a POMDP for environment monitoring with UAVs“, ICRA
  2017, S. 6381–6388. [W]
- Bai, Wang, Chen & Englot, „Information-theoretic exploration with Bayesian optimization“, IROS 2016, S. 1816–1822.
  [W]

RevE (§6.2) ordnet ein: BO-Akquisition, optimale Versuchsplanung (A/D/E-Optimalität) und Belief-Space-Planung sind
**keine Alternativen** zur Ergodik. Sie liefern deren Zieldichte; die Ergodik macht daraus eine fahrbare Bahn.
- Kaelbling, Littman & Cassandra, Artificial Intelligence 101(1), 1998, S. 99–134. [W]
  https://doi.org/10.1016/S0004-3702(98)00023-X
- Platt, Tedrake, Kaelbling & Lozano-Pérez, RSS 2010. [W]
  https://www.roboticsproceedings.org/rss06/p37.html

Im Repo gibt es dazu schon alternative Zieldichten: `phi_ei`, `phi_mi`, `phi_lse`, `phi_eid` in
`exploration/common/acquisition.py`. Das ergibt eine billige Sensitivitätsachse „welche Akquisition wird ergodisch
abgedeckt“.

### 3.4 Informationstheoretische Planer

- Charrow, Kahn, Patil, Liu, Goldberg, Abbeel, Michael & Kumar, „Information-theoretic planning with trajectory
  optimization for dense 3D mapping“, RSS 2015. [W]
  Trajektorienoptimierung direkt auf MI, das nächste kontinuierliche Gegenstück zur ergodischen TO.
- Charrow, Liu, Kumar & Michael, „Information-theoretic mapping using Cauchy-Schwarz quadratic mutual information“,
  ICRA 2015, S. 4791–4798. [W]
- Zhang, Henderson, Sze & Karaman, „FSMI: fast computation of Shannon mutual information for information-theoretic
  mapping“, IJRR 39(9), 2020, S. 1155–1177. [W]
- MacDonald & Smith, „Active sensing for motion planning in uncertain environments via mutual information
  policies“, IJRR 38(2–3), 2019, S. 146–161. [W]
- Schlotfeldt, Thakur, Atanasov, Kumar & Pappas, „Anytime planning for decentralized multi-robot active information
  gathering“, RA-L 3(2), 2018, S. 1025–1032. [W]
- Vergassola, Villermaux & Shraiman, „‘Infotaxis’ as a strategy for searching without gradients“, Nature 445, 2007,
  S. 406–409. [W] https://doi.org/10.1038/nature05464
  Gieriger Entropieabbau, die Mutter der „max-entropy greedy“-Baselines.

### 3.5 Belief-Modelle: GP und Attentive Kernel

- Rasmussen & Williams, „Gaussian Processes for Machine Learning“, MIT Press 2006. [W]
- **Chen, Khardon & Liu, „AK: Attentive Kernel for Information Gathering“, RSS 2022.** [W]
  https://arxiv.org/abs/2205.06426 [W]
  Nicht-stationärer Kernel: gelernte Mischung von RBF-Basiskerneln verschiedener Längenskala plus
  Instanz-Selektion. Laut Abstract verlassen sich IPP-Verfahren auf die Unsicherheit des Modells, und stationäre
  Kernel unterschätzen sie in heterogenen Feldern. Das ist der zweite Kernel der RQ1-Missionen (`ak_belief.py`).
- Paciorek & Schervish, „Nonstationary covariance functions for Gaussian process regression“, NeurIPS 2003. [W]
  [W] https://papers.nips.cc/paper_files/paper/2003/hash/326a8c055c0d04f5b06544665d8bb3ea-Abstract.html

- **W1c-Korrektur (Jahr korrigiert):** Chen, Khardon & Liu, „Adaptive Robotic Information Gathering via
  non-stationary Gaussian processes“, IJRR, **2023**. [W] https://doi.org/10.1177/02783649231184498
- (W1c, neu) Chen, Liu & Khardon, „POAM: Probabilistic Online Attentive Mapping for Efficient Robotic Information
  Gathering“, RSS 2024. [W] https://doi.org/10.15607/RSS.2024.XX.019. Online-Variante des AK; relevant, falls der
  AK-Fit je Runde als Kostenfaktor diskutiert wird.

**Ehrliche Benennung (Bezug zu Protokollpunkt 3a.5):** In der IPP-Literatur ist „Information“ die gemeinsame
(joint) MI bzw. Entropiereduktion des GP-Posteriors. Krause et al. 2008 und Charrow et al. 2015 rechnen mit
log det der Kovarianz, nicht mit der Summe der Randvarianzen. Unsere `uncertainty_proxy` (Summe der Randvarianzen)
und die räumliche KL zwischen aufeinanderfolgenden normierten Beliefs (`belief_change`) sind daher **Proxys**.
Ein Vergleich mit der IPP-Literatur über „Informationsgewinn“ braucht die gemeinsame GP-Entropie. Der Plan sieht
sie in W3-0 `belief_metrics` vor (aus den Beobachtungen neu berechnet); sie sollte als sekundärer Endpunkt
mitlaufen.

### 3.6 Gelernte IPP- und Explorationsplaner

- Rückin, Jin & Popović, „Adaptive Informative Path Planning Using Deep Reinforcement Learning for UAV-based Active
  Sensing“, ICRA 2022, S. 4473–4479. [W] https://doi.org/10.1109/ICRA46639.2022.9812025
- Cao u. a., „CAtNIPP: Context-Aware Attention-based Network for Informative Path Planning“, CoRL 2022, PMLR 205 (2023).
  [W] https://proceedings.mlr.press/v205/cao23b.html
- Cao, Hou, Wang u. a., „ARiADNE: A Reinforcement learning approach using Attention-based Deep Networks for
  Exploration“, ICRA 2023. [W] https://arxiv.org/abs/2301.11575
- Diffusionsbasierte IPP/Active Search (2025/26, sehr nah):
  - Lew, Cao, Tan & Sartoretti, „AID: Agent Intent from Diffusion for Multi-Agent Informative Path Planning“, arXiv
    2512.02535. [W] https://arxiv.org/abs/2512.02535
  - Karaf, Sautenkov, Martynov & Tsetserukou, „DIFF-IPPO: Diffusion-Based Informative Path Planning with Open-Vocabulary Belief Maps“, arXiv 2606.16780. [W]
    https://arxiv.org/abs/2606.16780
  - Banerjee & Schneider, „Cost-Aware Diffusion Active Search“, arXiv 2602.19538. [W]
    https://arxiv.org/abs/2602.19538
  - **Abgrenzung:** Ziel ist dort Informationsgewinn oder Return. Es gibt keine Ergodizität, keine Glattheit über
    B-Splines und keinen Warm-Start eines ergodischen Solvers.
- Ergodik bei Active Search:
  - Coffin, Abraham, Sartoretti, Dillstrom & Choset, „Multi-Agent Dynamic Ergodic Search with Low-Information
    Sensors“, ICRA 2022, S. 11480–11486. [W] https://doi.org/10.1109/ICRA46639.2022.9812037
    MI-basierte Zieldichte für binäre Sensoren.
  - Abraham, Prabhakar & Murphey, „An Ergodic Measure for Active Learning From Equilibrium“, IEEE T-ASE 18(3),
    2021, S. 917–931. [W] https://doi.org/10.1109/TASE.2020.3043636

### 3.7 Die Kernfrage von RQ1: Wann ist Ergodik für Informationsgewinn sinnvoll?

- **Dressel & Kochenderfer, „On the Optimality of Ergodic Trajectories for Information Gathering Tasks“, ACC 2018,
  S. 1855–1861.** [W] https://doi.org/10.23919/ACC.2018.8430857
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
| Nicht-kurzsichtiges samplingbasiertes IPP (RIG-Tree, MCTS) | Hollinger & Sukhatme 2014; Chen & Liu 2019 (Pareto-MCTS, RSS, [W]) | nein | nein | hoch (1–2 Tage, Tuning) | nicht aufnehmen. Ehrlich als Begrenzung nennen; der Vergleich lautet „ergodisch vs. kurzsichtig-informationsgierig“ |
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

## 4. Gelernte Trajektorien-Priors und Warm-Starts

Grundlage: `related_work.bib` §8 und §12 sowie `related_work_recherche.md` §4.2 und §6. Hier wiederhole ich sie nicht,
sondern sortiere nach der Frage von RQ2: *Was misst die Literatur, wenn sie behauptet, ein gelernter Prior
beschleunige einen Optimierer, und was übernehmen wir davon?*

### 4.1 Gedächtnis- und Regressions-Warm-Starts (vor den generativen Modellen)

- Mansard, Del Prete, Geisert, Tonneau & Stasse, „Using a Memory of Motion to Efficiently Warm-Start a Nonlinear
  Predictive Controller“, ICRA 2018. [W]
- Lembono, Paolillo, Pignat & Calinon, „Memory of Motion for Warm-Starting Trajectory Optimization“, IEEE RA-L 5(2),
  2020, S. 2594–2601. [W]
- Ichter, Harrison & Pavone, „Learning Sampling Distributions for Robot Motion Planning“, ICRA 2018. [W]
- Qureshi, Simeonov, Bency & Yip, „Motion Planning Networks“, ICRA 2019. [W]
- **Kernaussage:** Eine Datenbank oder ein Regressor liefert für ein neues Problem eine Startlösung nahe an der
  Lösung früherer, ähnlicher Probleme. Schwäche: Regression mittelt über Moden. Lembono et al. setzen deshalb auf
  Mischmodelle bzw. mehrere Kandidaten. Das ist die Motivation für generative statt regressive Priors.
- **Bezug:** Unser `selfsup` ist ein solcher Ein-Schritt-Regressor (ein Vorwärtsdurchlauf, 7 ms für einen Kandidaten,
  `bench_cells.csv`). Unsere CFM/DiT-Netze sind generativ. RQ2 vergleicht also genau diese beiden Familien.

### 4.2 Diffusions- und Flow-Priors für Bewegungsplanung und Trajektorienoptimierung

| Arbeit | Was | Was gemessen wird | Unterschied zu dieser Arbeit |
|---|---|---|---|
| Janner, Du, Tenenbaum & Levine, „Planning with Diffusion for Flexible Behavior Synthesis“ (Diffuser), ICML 2022 [W] | Temporales 1D-U-Net über ganze Zustands-Aktions-Folgen; Planen = Sampling mit Belohnungs-Gradienten-Guidance und Inpainting von Start/Ziel | Return in Offline-RL, Planungserfolg | Erfinder des „temporalen U-Nets“, das unsere U-Net-Variante übernimmt. Ziel: Return/Ziel, kein Verteilungsfunktional |
| Ajay, Du, Gupta, Tenenbaum, Jaakkola & Agrawal, „Is Conditional Generative Modeling all you need for Decision-Making?“ (Decision Diffuser), ICLR 2023 [W] | Konditionierung über CFG statt Guidance-Gradienten | Return | Vorbild für Konditionierung + CFG |
| **Carvalho, Le, Baierl, Koert & Peters, „Motion Planning Diffusion: Learning and Planning of Robot Motions with Diffusion Models“ (MPD), IROS 2023** [W] https://arxiv.org/abs/2308.01557 [W] | Diffusions-Prior über erfolgreiche frühere Pläne; neue Aufgaben über Kosten-Guidance (Kollision, Glattheit) beim Sampling, „Planen als Inferenz“ | Erfolgsrate, Kollisionsfreiheit, Glattheit, Planungszeit gegen klassische TO | **Nächster methodischer Vorgänger.** Laut Abstract: „Learning priors on trajectory distributions can help accelerate robot motion planning optimization“. MPD löst Reaching mit Hindernissen; hier: Abdeckung einer Dichte |
| Carvalho, Le, Kicki, Koert & Peters, „Motion Planning Diffusion: Learning and Adapting Robot Motion Planning with Diffusion Models“, IEEE T-RO 41, 2025, S. 4881–4901 [W] https://arxiv.org/abs/2412.19948 | Journal-Fassung; B-Spline-Parametrisierung laut Abstract | wie oben, dazu Adaption | Begründet die B-Spline-Ausgabe und den MPD-Layer (`kernel_size=3`) |
| Nguyen, Le, Pham, Huber, Peters & Vu, „FlowMP: Learning Motion Fields for Robot Planning with Conditional Flow Matching“, IROS 2025, S. 11291–11297 [W] https://doi.org/10.1109/IROS60139.2025.11246537 | CFM mit Dynamik zweiter Ordnung (Beschleunigung explizit oder implizit im Lernziel) | Glattheit, Erfolg | Glattheit kommt bei FlowMP aus dem Lernziel, hier aus der B-Spline-Parametrisierung (und geht bei Sun-Verfeinerung verloren, C23) |
| Ye & Gombolay, „Efficient Trajectory Forecasting and Generation with Conditional Flow Matching“ (T-CFM), IROS 2024, S. 2816–2823 [W] https://arxiv.org/abs/2403.10809 | CFM für Vorhersage und Erzeugung von Trajektorien; laut Abstract als schnellere Alternative zu Diffusion motiviert | Genauigkeit, Sampling-Zeit | Beleg, dass CFM mit wenigen Schritten für Trajektorien reicht (deckt sich mit C9: 16 Euler-Schritte genügen) |
| **Huang, Sundaralingam, Mousavian, Murali, Goldberg & Fox, „DiffusionSeeder: Seeding Motion Optimization with Diffusion for Rapid Motion Planning“, CoRL 2024, PMLR 270 (2025)** [W] | Diffusion erzeugt aus Tiefenbildern *mehrere* Seeds für einen GPU-Bewegungsoptimierer (cuRobo); wenige Optimierer-Iterationen | Erfolgsrate und Planungszeit **inklusive** Optimierer | **Strukturgleiches Vorbild für „CFM-Prior + kurzes SVGD“.** Unterschiede: Erfolg ist dort binär (kollisionsfrei, Ziel erreicht), hier kontinuierlich (Abstand zu R\*) |
| Anjian Li, Zihan Ding, Adji Bousso Dieng & Ryne Beeson, „DiffuSolve: Diffusion-based Solver for Non-convex Trajectory Optimization“, arXiv 2403.05571, 2024 [W] https://arxiv.org/abs/2403.05571 | Konditionale Diffusion als Warm-Start für nichtkonvexe TO; „DiffuSolve+“ mit Constraint-Verletzungsterm im Training [W] | Anteil zulässiger/lokal optimaler Lösungen, Zeit | Analog zu unserem ErgLoss auf x̂₁. Evaluationsrahmen (Erfolg/Zeit *nach* Solver) = Vorbild für E2.2 |
| Tian, Zheng & Liang, „Warm-Starting Optimization-Based Motion Planning for Robotic Manipulators via Point Cloud-Conditioned Flow Matching“, arXiv 2510.03460, 2025 [W] https://arxiv.org/abs/2510.03460 | Punktwolkenkonditioniertes Flow Matching als Warm-Start | Planungszeit, Erfolg | **Strukturell am ähnlichsten** (Punktwolke → Flow Matching → Optimierer). Unterschied: Reaching statt Abdeckung |
| **Idoko, Jadhav & Singh, „Flow-Opt: Scalable Centralized Multi-Robot Trajectory Optimization With Flow Matching and Differentiable Optimization“, IEEE T-ASE 23, 2026, S. 10656–10675** [W] https://doi.org/10.1109/TASE.2026.3696443 | Flow-Matching-Generator (DiT mit permutationsinvarianten Encodern [W]) plus differenzierbarer Safety-Filter mit gelernter Initialisierung | Erfolg, Glattheit, Rechenzeit über Roboterzahl | Vorbild für λ₀-Kopf und selbstüberwachten Generator. Multi-Roboter-Reaching, keine Abdeckung |
| Briden, Choi, Yun, Linares & Cauligi, „Constraint-Informed Learning for Warm Starting Trajectory Optimization“ (TOAST), arXiv 2312.14336, 2023 [W] https://arxiv.org/abs/2312.14336 | Vorhersage primaler **und dualer** Größen für TO-Warm-Starts | Iterationen, Zulässigkeit | Nächster Verwandter des λ₀-Kopfs |

### 4.3 Amortisierte Optimierung (der theoretische Rahmen)

- **Amos, „Tutorial on Amortized Optimization“, Foundations and Trends in Machine Learning 16(5), 2023,
  S. 592–732.** [W] Unterscheidet *regressionsbasierte* Amortisierung (Netz lernt Lösungen eines Solvers) und
  *zielbasierte* (Netz minimiert das Optimierungsziel direkt). Übertragen: CFM/DiT auf Lehrerbahnen = regressionsbasiert,
  `selfsup` = zielbasiert. Diese Begriffe sollte die Arbeit verwenden.
- Sambharya, Hall, Amos & Stellato, „Learning to Warm-Start Fixed-Point Optimization Algorithms“, JMLR 25(166), 2024,
  S. 1–46 [W]; dieselben, „End-to-End Learning to Warm-Start for Real-Time Quadratic Optimization“, L4DC 2023 [W].
  Training durch ausgerollte Solver-Iterationen. Entspricht dem Unroll-/DFL-Verlust im Repo (`SolverUnroll`).
- Amos & Kolter, „OptNet“, ICML 2017 [W]; Amos u. a., „Differentiable MPC for End-to-end Planning and Control“,
  NeurIPS 2018 [W]; Donti, Rolnick & Kolter, „DC3“, ICLR 2021 [W]; Mandi u. a., „Decision-Focused Learning:
  Foundations, State of the Art, Benchmark and Future Opportunities“, JAIR 80, 2024 [W]; Demelas, Le Roux, Lacroix &
  Parmentier, „Predicting **Accurate** Lagrangian Multipliers for Mixed Integer Linear Programs“ (W1c: Titel
  korrigiert, arXiv 2310.14659 [W]), ICML 2024, PMLR 235 [W]. OptNet (arXiv 1703.00443), Diff-MPC (1810.13400), DC3
  (2104.12225), DFL-Survey (2307.13565), Sambharya L4DC (2212.08260) und JMLR (2309.07835): [W] über arXiv.
  Kontext für λ₀ und DFL. Für RQ1/RQ2 dieses Programms nur am Rand relevant.

### 4.4 Generative Policies (nur zur Einordnung der Architektur)

- Chi, Feng, Du, Xu, Cousineau, Burchfiel & Song, „Diffusion Policy: Visuomotor Policy Learning via Action
  Diffusion“, RSS 2023 [W]; Journal-Fassung IJRR 2024 [W] https://doi.org/10.1177/02783649241273668.
  1D-Temporal-CNN-U-Net mit FiLM. Robuster gegenüber Hyperparametern als die Transformer-Variante [W].
- Jiang, Fang, Roy, Lozano-Pérez, Kaelbling & Ancha, „Streaming Flow Policy“, CoRL 2025, PMLR 305, S. 238–257 [W].
  Aktionstrajektorie = Flusstrajektorie; Aktionen werden während der Integration gestreamt.
- Gao, Zhao, Lee, Chuang, Zhou, Wang, Zhao, Zhang & Soltani, „VITA: Vision-to-Action Flow Matching Policy“, ICLR 2026
  [W] https://arxiv.org/abs/2507.13231. **Namenskollision** mit der Bezeichnung „VITA“ in `CLAUDE.md`
  (siehe `related_work_recherche.md` §8): in der Arbeit einen eigenen Namen wählen.
- Black, Brown, Driess, Esmail, Equi, Finn u. a., „π0: A Vision-Language-Action Flow Model for General Robot
  Control“, arXiv 2410.24164, 2024 [W] https://arxiv.org/abs/2410.24164. Flow-Matching-Aktionsexperte, nicht-uniforme t-Verteilung.
- Ze, Zhang, Zhang, Hu, Wang & Xu, „3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D
  Representation“, RSS 2024 [W arXiv 2403.03954]. Kompakter MLP-Punktwolken-Encoder genügt [W].
  Relevant für die Partikelkonditionierung.

### 4.5 Was die Warm-Start-Literatur misst, und was dieses Programm daraus folgert

1. **Zeit wird end-to-end gemessen, inklusive Inferenz.** DiffusionSeeder und DiffuSolve berichten Planungszeit
   einschließlich Generator. Bei uns ist das nicht vernachlässigbar. Nach `bench/bench_cells.csv` (RTX 2070 SUPER):
   - dit630 braucht für 16 Kandidaten 0,33 s (1 Kandidat 0,17 s), old500/unet630 je ~0,77 s;
   - Adam-SVGD mit 25 Iterationen für 16 Kandidaten braucht 0,055 s.

   **Bei kurzen Verfeinerungsbudgets dominiert die Inferenz** (dit630 ≈ 6× Adam@25, U-Nets ≈ 14×). Iterationszahlen
   allein überschätzen den Vorteil des Priors. Das bestätigt die Wahl gemessener Wanduhrzeit (P10/§3a.11) und erklärt C18
   („bei gleicher Rechenzeit gewinnt kein Netz gegen lintsvec“, dort nur modelliert). Daraus folgt die W6-Variante V2
   (billigere Inferenz, §6.6).
2. **Erfolg ist dort binär, hier kontinuierlich.** Reaching-Arbeiten zählen „zulässig und am Ziel“. Für Abdeckung gibt
   es kein natürliches Erfolgskriterium. Deshalb die Schwellen 2×/1,5×/1,1× R\* und die Ausfallrate im Plan (E2.2).
   In der Arbeit begründen, warum diese Schwellen das Analogon zur Erfolgsrate sind.
3. **Mehrere Seeds sind Standard.** DiffusionSeeder speist mehrere Seeds in einen parallelen Optimierer ein, MPD sampelt
   Batches. Die faire Einheit ist daher ein Ensemble gleicher Größe (RQ2.2 primär N = 16), nicht ein Einzelkandidat.
   Bei SVGD koppelt der Kernel die Kandidaten (§2.1, R1-B2).
4. **Die Diversität des Priors ist bei uns strukturell begrenzt.** Unser Lehrer speichert eine Bahn je
   (Dichte, Start), obwohl im Mittel 32 zulässige Kandidaten vorlagen (`01_synthese.md` T6). MPD und DiffusionSeeder
   trainieren auf vielfältigeren Demonstrationen. Best-of-N kann deshalb nur Diversität ausnutzen, die aus Rauschen und
   Augmentierung kommt.
5. **Verteilungsverschiebung im Einsatz.** Im Active Sensing konditioniert das Netz auf Beliefs. 52–79 % der Runden sind
   diffuse Ziele (C20), die im Trainingsdatensatz kaum vorkommen. In der Warm-Start-Literatur fehlt diese Form der
   Verschiebung (dort: neue Hindernisse/Szenen). Sie ist ein eigener Befund dieser Arbeit (RQ1.4).

**Satzbaustein (EN):**
> Learned warm starts for trajectory optimization are typically evaluated on reaching tasks with a binary success
> criterion (DiffusionSeeder, DiffuSolve, MPD, Flow-Opt). Coverage has no such criterion; we therefore measure the
> end-to-end wall time, including network inference, needed to reach fixed multiples of a best-known reference, and
> report it for equal-size candidate ensembles.

---

## 5. Flow Matching, Few-Step-Generierung und glatte Repräsentationen

### 5.1 Grundlagen

- Lipman, Chen, Ben-Hamu, Nickel & Le, „Flow Matching for Generative Modeling“, ICLR 2023 [W].
- Liu, Gong & Liu, „Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow“, ICLR 2023 [W].
- Albergo & Vanden-Eijnden, „Building Normalizing Flows with Stochastic Interpolants“, ICLR 2023 [W].
- Tong, Fatras, Malkin, Huguet, Zhang, Rector-Brooks, Wolf & Bengio, „Improving and generalizing flow-based generative
  models with minibatch optimal transport“, TMLR 2024 [W] (OT-CFM; Baseline `OT_CFM` im Repo).
- Pooladian, Ben-Hamu, Domingo-Enrich, Amos, Lipman & Chen, „Multisample Flow Matching“, ICML 2023 [W].
- Lipman, Havasi, Holderrieth, Shaul, Le, Karrer, Chen, Lopez-Paz, Ben-Hamu & Gat, „Flow Matching Guide and Code“,
  arXiv 2412.06264, 2024 [W] https://arxiv.org/abs/2412.06264 [W]. Tutorial-Referenz für Notation.
- Kerrigan, Migliorini & Smyth, „Functional Flow Matching“, AISTATS 2024 [W]. Trajektorien als Funktionen.
  Alternative zur B-Spline-Diskretisierung.
- ten Brinke, Minartz & Menkovski, „STFlow: Data-Coupled Flow Matching for Geometric Trajectory Simulation“, ICML 2026,
  PMLR 306, S. 9856–9873 [W]. Datengekoppelte Quellverteilung.
- Cheng & Schwing, „The Curse of Conditions“, arXiv 2503.10636 [W]. **Minibatch-OT-Kopplung versagt im
  konditionalen Fall** (die Kopplung ignoriert die Bedingung). Für unser stark konditioniertes Setting spricht das gegen
  OT-CFM als „einfache Verbesserung“. Daraus wird keine W6-Variante.

### 5.2 Few-Step-Generierung

- Song, Meng & Ermon, „Denoising Diffusion Implicit Models“, ICLR 2021 [W arXiv 2010.02502]; Salimans & Ho,
  „Progressive Distillation for Fast Sampling of Diffusion Models“, ICLR 2022 [W arXiv 2202.00512].
- Song, Dhariwal, Chen & Sutskever, „Consistency Models“, ICML 2023 [W].
- Frans, Hafner, Levine & Abbeel, „One Step Diffusion via Shortcut Models“, ICLR 2025 [W]. Konditionierung auf die
  Schrittweite, ein bis wenige Schritte ohne separates Distillationsstadium.
- Geng, Deng, Bai, Kolter & He, „Mean Flows for One-step Generative Modeling“ (MeanFlow), arXiv 2505.13447, 2025 [W]. Ein Schritt ohne Distillation über die mittlere

  Geschwindigkeit.
- Robotik (alle drei [W] über arXiv): Zhang, Liu, Fan u. a., „FlowPolicy: Enabling Fast and Robust 3D Flow-based
  Policy via Consistency Flow Matching“, arXiv 2412.04987; Li, Sun & Chen, „One-Step Flow Policy: Self-Distillation for
  Fast Visuomotor Policies“, arXiv 2603.12480; Dong, Zhang, Zhang u. a., „From Flow to One Step: Real-Time Multi-Modal
  Trajectory Policies via Implicit …“ (IMLE-Distillation; Titel in der arXiv-Antwort gekürzt), arXiv 2603.09415. Bekannter Zielkonflikt: Consistency-Verfahren mitteln über
  Moden, Distillation kann Diversität kosten.
- Karras, Aittala, Aila & Laine, „Elucidating the Design Space of Diffusion-Based Generative Models“ (EDM),
  arXiv 2206.00364, 2022 [W]. Heun-Integrator als Standard.

**Eigene Evidenz aus dem Repo (entscheidend für W6):**
- Stage A (`evaluation_full_matrix/stageA_model_probes/results/stageA_dev_summary.md`, 25 Dev-Formen, vorab
  registriert, Holm über 8 Tests): Midpoint und Heun bei **gleichen 16 Netzauswertungen** sind nach 200 Adam-Iterationen
  nicht besser als Euler. Verhältnis E_arclen: dit630 1,12 / 1,13, unet630 1,12 / 0,96, alle p_Holm ≥ 0,24. Roh ist
  das mittlere E_arclen mit Midpoint/Heun sogar **schlechter** (×1,29–1,56, explorativ).
- Interval-CFG (C3) und CFG = 1 (C4) sind ebenfalls nicht signifikant verschieden (0,91–1,05), aber **CFG = 1 halbiert
  die Sampling-Zeit** (×0,55; ein Netzaufruf statt zwei je Schritt).
- C9 (Phase 0): 16 Euler-Schritte genügen; ab 25 Schritten keine Änderung.
- **Folgerung:** Ein besserer Integrator ist für dieses Setting abgehakt (negativ). Distillation oder Consistency
  bräuchte neues Training und adressiert nur die Inferenzzeit. Die billigsten Hebel für die Zeit sind CFG = 1 und das
  Caching der Konditionierung (K/V einmal pro Planungsaufruf statt je Schritt/Kandidat/Zweig, schon in
  `sampler_variants.py`, mit Äquivalenztest). Das ist V2 in §6.6.

### 5.3 Glatte Repräsentationen und B-Spline-Policies

- de Boor, „A Practical Guide to Splines“, Springer, revidierte Ausgabe 2001 [W]; Piegl & Tiller, „The NURBS Book“, 2. Aufl. 1997 [W].
- Flash & Hogan, „The coordination of arm movements: an experimentally confirmed mathematical model“, J. Neurosci.
  5(7), 1985, S. 1688–1703 [W] (Minimum Jerk); Mellinger & Kumar, „Minimum snap trajectory generation and control for
  quadrotors“, ICRA 2011, S. 2520–2525 [W].
- Usenko, von Stumberg, Pangercic & Cremers, „Real-time trajectory replanning for MAVs using uniform B-splines and a 3D
  circular buffer“, IROS 2017 [W]; Zhou, Gao, Wang, Liu & Shen, „Robust and Efficient Quadrotor Trajectory Generation
  for Fast Autonomous Flight“, IEEE RA-L 4(4), 2019, S. 3529–3536 [W].
- **Yang, Jing, Qu, Zhao & Su, „ABPolicy: Asynchronous B-Spline Flow Policy for Real-Time and Smooth Robotic
  Manipulation“, arXiv 2602.23901, 2026** [W] https://arxiv.org/abs/2602.23901. Flow Matching direkt auf
  B-Spline-Kontrollpunkten. Stützt die Wahl des Ausgaberaums.
- Zhou u. a., „BEAST: Efficient Tokenization of B-Splines Encoded Action Sequences for Imitation Learning“, arXiv 2506.06072, 2025
  [W] https://arxiv.org/abs/2506.06072.
- Balasubramanian, Melendez-Calderon, Roby-Brami & Burdet, „On the analysis of movement smoothness“, J. NeuroEng.
  Rehabil. 12:112, 2015 [W]. Glattheitsmetriken (SPARC, Ruck) für RQ2.4.
- **Bezug RQ2.4:** In der Literatur ist Glattheit eine Eigenschaft der *Ausgabe* (B-Spline, MPD/ABPolicy) oder ein
  Term im Lernziel (FlowMP). Unser Befund C23/C24: Ein nachgeschalteter Löser, der auf der dichten Punktbahn statt auf
  den Kontrollpunkten optimiert (Sun FM-Stein, 201 Punkte), **zerstört** die Glattheit. Adam/TSVEC optimieren die
  Kontrollpunkte (prüfen in E2.6). Die Arbeit sollte das als Designregel formulieren: *verfeinern im Raum des Priors*.

### 5.4 Aufgabenverluste im Training

- Bastek, Sun & Kochmann, „Physics-Informed Diffusion Models“, ICLR 2025 [W] https://arxiv.org/abs/2403.14404.
  Residuenverlust auf erzeugten Samples während des Trainings. **Methodisch nächster Verwandter des CFM+ErgLoss.**
- DiffuSolve+ (§4.2) mit Constraint-Verletzungsterm [W]. Unser Unroll-Verlust ist das Analogon zu Sambharya et al.
- Für dieses Programm keine W6-Variante (Training). Als verwandte Arbeit für das Methodenkapitel nötig.

---

## 6. Inferenzzeit-Guidance und -Skalierung

### 6.1 Guidance-Familien

| Familie | Literatur | Im Repo | Evidenz hier |
|---|---|---|---|
| Classifier-Guidance (Gradient eines Klassifikators/Kostenterms) | Dhariwal & Nichol, „Diffusion Models Beat GANs on Image Synthesis“, NeurIPS 2021 [W]; Diffuser (Belohnungs-Gradient) [W]; MPD (Kollisions- und Glattheitskosten) [W] | Hindernisabstoßung beim Sampling (`flow_matching_cond_particles_start.py`, auf verrauschtem x statt x̂₁, `C_claude_notes.md` C1) | Hindernisse: nur `narrow_gate` klarer Vorteil, `u_trap` Fehlschlag (C27). Die Rampe wird bei wenigen Schritten nicht voll erreicht (`01_synthese.md` S4) |
| Classifier-Free Guidance | Ho & Salimans, „Classifier-Free Diffusion Guidance“, arXiv 2207.12598, 2022 [W] https://arxiv.org/abs/2207.12598 | CFG w = 2 (Null-Token für die Partikel, Start bleibt im Null-Zweig) | C4: CFG = 1 nicht signifikant schlechter, halbe Sampling-Zeit |
| Interval-Guidance | Kynkäänniemi u. a., „Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models“, NeurIPS 2024, arXiv 2404.07724 [W] | `sampler_variants.py` | C3 n.s.; Ersparnis nur ~20 % (`01_synthese.md` Z. 62) |
| Guidance über die Endpunktschätzung x̂₁ (posterior-sampling-artig) | Chung, Kim, McCann u. a., „Diffusion Posterior Sampling for General Noisy Inverse Problems“, ICLR 2023, arXiv 2209.14687 [W, vorher U/A] | `guide` auf x̂₁ = x + (1−t)v; **`svgd_inference.py`** (TSVEC-SVGD auf x̂₁ während der Integration); **`belief_guidance.py`** (Ergodik plus geschlossene GP-Informationsreduktion entlang der Kandidatenbahn) | iSVGD bringt nach 25 It. nichts (C25: 0,170 vs 0,173, +0,2 s/Plan). **`belief_guidance.py` ist in `run_mission_eval.py` als Opt-in verdrahtet, aber in keinem Bericht ausgewertet** (Volltextsuche in allen `*.md`: kein Treffer außer dem Plan) |
| Autoguidance / Model-Guidance | Karras u. a., „Guiding a Diffusion Model with a Bad Version of Itself“, 2024 (arXiv 2406.02507) [W]; Tang, Bao, Chen & Guo, „Diffusion Models without Classifier-free Guidance“, 2025 (arXiv 2502.12154) [W] | nein | nicht relevant (zweites Netz oder neues Training; Nutzen in der Bildgenerierung belegt, nicht für Trajektorien) |

### 6.2 Inferenzzeit-Skalierung und Best-of-N

- Ma, Tong, Jia, Hu, Su u. a., „Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps“, 2025,
  https://arxiv.org/abs/2501.09732 [W]. Suche über Rauschen/Kandidaten mit einem Verifizierer statt mehr ODE-Schritten.
- In der Robotik ist „mehrere Seeds und dann die besten nehmen“ Teil von DiffusionSeeder (§4.2) und MPD.
- **Eigene Evidenz:** `05_cluster_bestand_daten_plan.md` Kontrolle 1 (Dev, gepaart, ein Seed, unkorrigiert):
  - Auswahl nach E_arclen statt E_param senkt die rohe E_arclen um den Faktor ×0,60 bei allen drei Netzen;
  - nach 200 Adam-Iterationen noch ×0,82 (unet2), ×0,85 (DiT-6) und ×0,96 (dit630), p = 0,016–0,030;
  - bester von 16 Kandidaten statt des gewählten: dit630 0,45 statt 0,72.

  Die Auswahlregel ist also ein großer, billiger Hebel. Sie ist aber auf den VAL-Formen entdeckt worden (§3a.7) und
  muss auf CONF25 bestätigt werden.
- **Achtung, Rechenzeit:** Best-of-16 kostet 16 Kandidaten Inferenz (dit630 0,33 s statt 0,17 s, also ×2; U-Nets 0,77 s statt 0,11–0,13 s, also ×6–7). Der faire
  Gegner ist „N = 1 plus mehr Solver-Iterationen bei gleicher gemessener Zeit“, nicht N = 1 bei gleichen Iterationen.

### 6.3 Belief-gesteuerte Generierung (die Idee mit dem größten Neuheitswert)

- Informationsgetriebene Akquisition (§3.3–3.4) und ergodische Abdeckung sind in der Literatur getrennte Ziele. Ein
  generativer Planer, dessen Sampling während der Integration *gleichzeitig* auf das ergodische Planungsziel und die
  erwartete GP-Varianzreduktion entlang der Bahn gelenkt wird, ist mir aus den geprüften Quellen nicht bekannt.
  Die nächsten Arbeiten sind DIFF-IPPO/AID/CDAS (§3.6, informationsgetrieben, ohne Ergodik) und MPD (Kosten-Guidance,
  ohne Belief). W1c (arXiv-Suche, §2.3) hat keine solche Arbeit gefunden. Die nächsten neuen Treffer, DiffVAS und
  Generative Spectrum Cartography, nutzen Diffusion informationsgetrieben ohne ergodisches Ziel. Die Aussage gilt
  mit dem Vorbehalt aus §2.3 (begrenzte Suchabdeckung).
- `belief_guidance.py` setzt genau das um. Die Informationsreduktion ist ein Schur-Komplement, hängt nur von den
  Messorten ab und ist deshalb vor der Fahrt geschlossen differenzierbar. Gewichtet wird sie mit derselben Λ_k wie die
  Metrik. Die „Information“ ist hier die Reduktion der Varianz der Fourier-Koeffizienten des Ziels, eine korrekte
  gemeinsame Größe (keine Summe von Randvarianzen). Das passt zur ehrlichen Benennung in §3.5.
- Vorsicht aus der eigenen Evidenz: iSVGD (C25) zeigt, dass Guidance auf x̂₁ bei kurzen Budgets nichts bringen kann. C20
  zeigt aber, dass die Mehrheit der Runden diffuse Ziele hat. Dort hat der Ergodik-Term wenig Struktur, der
  Informationsterm aber schon. Wenn Belief-Guidance irgendwo hilft, dann dort.

### 6.4 Positionierungstabelle

Legende: ● ja · ◐ teilweise/indirekt · ○ nein · ? nicht geprüft. Spalten: **Ziel** (was optimiert wird),
**Prior** (gelerntes generatives/regressives Modell), **Amort.** (ein Modell über viele Zielinstanzen), **AS**
(belief-getriebene Neuplanung), **NB** (Nebenbedingungen: Hindernisse/Start/SE(3)/Dynamik), **Glatt** (Glattheit
durch Parametrisierung oder Ziel garantiert), **Schnell** (Echtzeit bzw. wenige Netzauswertungen).
Die Zellen für fremde Arbeiten stammen aus Abstract/Titelseite (wo [W]) bzw. aus `related_work_recherche.md`. Vor der
Übernahme in die Arbeit jede Zelle gegen das Paper prüfen.

| Arbeit | Ziel | Prior | Amort. | AS | NB | Glatt | Schnell |
|---|---|---|---|---|---|---|---|
| Mathew & Mezić 2011 (SMC-Feedback) | ergodisch (Fourier) | ○ | – (kein Lernen nötig) | ◐ (Ziel austauschbar) | ◐ Dynamik | ○ | ● |
| Miller u. a. 2016 / Mavrommati u. a. 2018 (ergodische TO, receding horizon) | ergodisch, Info-Dichte | ○ | ○ | ● | ● Dynamik | ◐ Steuerkosten | ◐ |
| Lee u. a. 2024 (SVES) / Sirigiri u. a. 2025 | ergodisch | ○ | ○ | ● (MPC / aktive Wahrnehmung) | ◐ | ○ | ◐ (GPU-parallel) |
| Sun, Pinosky & Murphey 2025 (FM-Ergodik) | ergodisch (Stein/Sinkhorn-Fluss) | ○ | ○ | ◐ (LQR-Kern online-fähig, Fokus statisch) | ● LQ-Dynamik | ◐ Steuerkosten | ◐ |
| Li u. a. 2026 (TSVEC) | ergodisch auf Flächen (LBO) | ○ | ○ | ○ | ● SE(3) | ◐ Glättungsterm | ○ |
| Aghazadeh u. a. 2026 (Pushforward-CFM) | ergodisch | ● | ○ (je Dichte) | ○ | ◐ weiche Strafen (No-Fly) | ◐ Beschleunigungsstrafe | ● nach Training |
| Carvalho u. a. 2023/2025 (MPD) | Ziel erreichen, Kollisionen | ● Diffusion | ● | ○ | ● Hindernisse (Guidance) | ● B-Spline (T-RO) | ◐ |
| Nguyen u. a. 2025 (FlowMP) | Ziel erreichen | ● CFM | ● | ○ | ◐ | ● 2. Ordnung | ◐ |
| Huang u. a. 2024 (DiffusionSeeder) | Ziel erreichen | ● Diffusion | ● | ○ | ● über Optimierer | ◐ über Optimierer | ● |
| Idoko u. a. 2026 (Flow-Opt) | Multi-Roboter-Reaching | ● FM | ● | ○ | ● Safety-Filter | ◐ Optimierer/Filter | ● |
| Yang u. a. 2026 (ABPolicy) | Imitation (Manipulation) | ● FM | ● | ○ | ○ | ● B-Spline | ● |
| Chen, Khardon & Liu 2022 (AK + IPP) | Information (GP) | ○ | – | ● | ◐ Budget | ○ | ◐ |
| Cao u. a. 2022 (CAtNIPP) / Rückin u. a. 2022 | Information | ● RL-Policy | ● | ● | ◐ Budget | ○ | ● |
| DIFF-IPPO / AID / CDAS / SearchDiffusion (2025/26) | Information / Suche | ● Diffusion | ● | ● | ◐ Budget/Hindernisse (Maske/Guidance) | ○ (Wegpunkte) | ◐ (iteratives Denoising, z. B. 20 Schritte) |
| **Diese Arbeit** | **ergodisch (E_param und E_arclen)** | **● CFM/DiT, selbstüberwacht** | **● über Dichten und Beliefs** | **● je Runde neu** | **◐ Start fest, Hindernisse über Guidance/Reparatur** | **● B-Spline (geht bei Sun-Verfeinerung verloren, C23)** | **● 16 Euler-Schritte, 0,17–0,77 s für 1–16 Kandidaten** |

**Lesart:** Keine geprüfte Arbeit hat zugleich ein ergodisches Ziel, einen über Zielinstanzen amortisierten
generativen Prior und belief-getriebene Neuplanung. Die Ergodik-Löser sind nicht amortisiert. Die amortisierten Priors
lösen Reaching oder Imitation. Die gelernten IPP-Planer optimieren Information ohne Ergodik und ohne Glattheitsgarantie.
Diese Abgrenzung gilt für die Treffer aus §2.3. Eine Gegenprobe mit Google Scholar
vor der Abgabe bleibt empfohlen.

### 6.5 Was ein ML-Gutachter zum Generator fragen wird (Checkliste für die Arbeit)

- EMA der Gewichte (fehlt im Training, `C_claude_notes.md` C1) und die t-Verteilung (uniform). Als Begrenzung nennen.
- CFG-Gewicht begründen. C4 zeigt keinen signifikanten Nutzen von w = 2 gegenüber w = 1.
- OT-Kopplung: warum nicht? → Cheng & Schwing (§5.1).
- Few-Step: warum Euler mit 16 Schritten? → C9 und Stage A (§5.2).
- Diversität: Best-of-M-Kurve über M ∈ {1, 4, 16} (E2.6, V1).
- Fairer Vergleich U-Net gegen DiT: Parameterverteilung und Zeiteinbettung unterscheiden sich (`C_claude_notes.md` C1).
  Die Modellwahl ist eine Nutzerentscheidung; die Unterschiede werden als Begrenzung genannt, nicht neu trainiert.

### 6.6 W6-Kandidaten: Rangliste mit Hypothese, Kosten und Evidenz

Höchstens 3 Varianten werden ausgeführt (Plan §4). Jede bekommt vor dem Lauf in `decisions.md` Hypothese, primären
Endpunkt, Akzeptanz und Kosten. Ablauf jeweils: Screening auf VAL, Konfiguration einfrieren, Bestätigung auf CONF25.

| Rang | Variante | Hypothese (vorab) | Primärer Endpunkt / Akzeptanz | Kosten | Evidenz dafür / dagegen |
|---|---|---|---|---|---|
| **1** | **V1 Best-of-N nach E_arclen** (Auswahl unter N rohen Kandidaten nach E_arclen gegen das Planungsziel; in RQ1 gegen das Belief-Ziel, nie gegen die Wahrheit) | (a) N = 16 senkt log(E_arclen/R\*) roh um ≥ 20 % gegenüber N = 1. (b) **Bei gleicher gemessener Wanduhrzeit** ist „Best-of-16 + Adam@K“ nicht schlechter als „N = 1 + Adam@K′“ (K′ so, dass die Zeiten gleich sind; Nichtunterlegenheitsgrenze 5 %) | (a) wie F2a; (b) Zeitpaarung nach P10. Akzeptiert, wenn (a) auf CONF25 einseitig mit Holm signifikant ist und (b) die Grenze einhält | gering: Daten aus E2.6 (Pools N ∈ {1, 16} sind schon geplant), Zusatzzeit < 1 GPU-h für die Zeitpaarung | **dafür:** Kontrolle 1 (×0,60 roh, ×0,82–0,96 nach 200 It.); bester von 16 dit630 0,45 vs 0,72. **dagegen:** auf VAL entdeckt (SEL); Inferenz für 16 Kandidaten kostet das 2- bis 7-fache |
| **2** | **V2 Billigere Inferenz bei gleicher Qualität:** CFG = 1 plus gecachte Konditionierung (`sampler_variants.py`, mit dessen Äquivalenzprüfung) | Sampling-Zeit für 16 Kandidaten ≤ 60 % der Basis (Euler 16, CFG 2), und E_arclen nach Adam@25 im Äquivalenzband ±5 % | Äquivalenztest (TOST auf dem formweise gemittelten log-Verhältnis, ±5 %) plus gemessene Zeit; dann Neuberechnung der Zeit-bis-Schwelle (E2.2T) mit dem schnelleren Sampler als Sensitivität | gering: ~1–2 h (Code existiert, Einbindung als Flag in den W4-0-Runner, 1 GPU-h) | **dafür:** Stage A C4: Zeit ×0,55, P1 0,91–1,05 n.s.; Inferenz dominiert kurze Budgets (§4.5). **dagegen:** Äquivalenz ist mit 25 Formen nur grob nachweisbar; Stage A lief auf VAL |
| **3** | **V3 Belief-Guidance beim Sampling** (`belief_guidance.py`, β > 0) im blinden Missionsprotokoll | Bei RQ1 sinkt die RMDT um ≥ 10 % gegenüber `dit630+A25` bei gleicher gemessener Planungszeit; der Effekt liegt vor allem in diffusen Runden (G0) | RMDT (F1-Definition), formgeclusterte Paarung; sekundär: Belief-Änderung je Meter und gemeinsame GP-Entropie | mittel bis hoch: ~0,5 Tag Einbindung in `run_blind_missions.py` (W3-1) plus Tests, ~5 GPU-h (25 VAL × 2 Kernel × 3 Seeds, ein β plus β = 0 als Kontrolle) | **dafür:** größter Neuheitswert (§6.3); der Code existiert; zielt auf die Runden, in denen der Prior laut C20 nichts beitragen kann. **dagegen:** iSVGD (C25) ohne Nutzen; Guidance-Gradienten kosten Zeit pro Schritt; β ist ein freier Parameter (nur einen Wert vorab festlegen: β = 1, Voreinstellung im Code) |
| 4 (Reserve, keine W6-Variante) | **Kürzere Verfeinerung mit Abbruchregel** (Adam stoppt, wenn E_arclen über 5 Iterationen um < 1 % fällt) | Gleiche Endqualität (±5 %) mit ≤ 60 % der Iterationen gegenüber festen 100 | rein offline auf den gespeicherten E2.2-Kurven auswertbar | sehr gering (Analyse) | C19: Nutzen des Priors nur bei ~25 It.; C26: TSVEC diffundiert nach ~50 It. wieder nach oben. Wird als Teil von E2.2 ausgewertet, nicht als eigene Variante |
| verworfen | Integrator höherer Ordnung (Heun/Midpoint) | – | – | – | Stage A negativ (§5.2), roh sogar schlechter |
| verworfen | Consistency/Shortcut/MeanFlow-Distillation | – | – | Training (Tage) | adressiert nur die Inferenzzeit; V2 erreicht ×0,55 ohne Training |
| verworfen (Cluster/Zukunft) | Multimodale Lehrerdaten (Top-k statt Top-1 speichern, T6) | – | – | Neugenerierung + 180-Epochen-Training | im 2-Wochen-Rahmen lokal nicht machbar; unter „needs your action“/Ausblick |
| verworfen (Zukunft) | Stein-Verfeinerung mit dem gelernten Score als Prior-Term (Vorschlag aus RevE) | – | – | Methodenentwicklung | interessant, aber ohne Vorarbeiten im Repo; Ausblick |

**Entscheidung (protokolliert in `decisions.md`):** W6 führt V1, V2 und V3 in dieser Reihenfolge aus. V1 und V2 hängen
nur am RQ2-Runner (W4-0), V3 am blinden Missionsrunner (W3-1) und an dessen Review. Die Abbruchregel (Rang 4) wird
ohne eigene Läufe in E2.2 ausgewertet.

---

### 6.7 Nachtrag W1d: Unabhängiger Literatur-Gegencheck und Stand-Abgleich (Antigravity, 24.12.2026)

Vollständiges Review: [reviews/related_work_crosscheck_r1.md](reviews/related_work_crosscheck_r1.md) (Urteil: `approve`).

**Fünf ergänzende verifizierte 2025/2026-Quellen (Web-Prüfung 24.12.2026):**
- **Informationsgeführte Diffusion für Active Search (§3.6 / §6.3):** Karaf, Plotnikov, Kotcov & Tsetserukou, „SearchDiffusion: Information-Guided Diffusion Planning for Object Search“, arXiv:2611.24375, Nov. 2026 [W] https://arxiv.org/abs/2611.24375. Nächster Nachbar zu V3 (Belief-Guidance): konditioniert Diffusion auf gelernte räumliche Utility-Karten mit Informations- und Geometrie-Guidance (inkl. Quadruped-Versuchen), bleibt aber Objektsuche statt ergodischer Verteilungsabdeckung, ohne B-Spline-Garantie und ohne Stein-Warmstart.
- **Sicherheits-/Hindernis-Guidance für Flow Matching (§6.1):** Yang, Jang & Han, „SafeFlowMatcher: Safe and Fast Planning using Flow Matching with Control Barrier Functions“, ICLR 2026 (arXiv:2509.24243) [W] https://arxiv.org/abs/2509.24243, sowie Liu, Zhang & You, „AegisFlow: Training-Free Non-Myopic Path-Safe Guided Flow Matching“, arXiv:2610.39825, Okt. 2026 [W] https://arxiv.org/abs/2610.39825. Adressieren exakt die Schwäche kurzsichtiger Hindernis-Guidance auf verrauschtem `x_t` (C27 / `u_trap`) ohne Neutraining; zentrale Ausblicksreferenzen für E1.5/E2.3.
- **Zeitliches Warm-Starting des Flow-Priors über Planungsrunden (§4.5 / §5.2):** Kang, Kim, Wang, Zhao & Lee, „WarmPrior: Straightening Flow-Matching Policies with Temporal Priors“, arXiv:2605.13959, Mai 2026 [W] https://arxiv.org/abs/2605.13959. Ersetzt $\mathcal{N}(0, I)$ im Flow Matching durch einen zeitlichen Prior aus vorherigen Aktionssequenzen — komplementär zu unserem Ansatz (wir warm-starten den Stein-Solver aus dem FM-Modell; WarmPrior warm-startet den FM-Quellprior über Runden).
- **Begriffliche Abgrenzung (§2.3 / §5.1):** Brunswic, Clemente, Yang, Sigal, Rasouli & Li, „Ergodic Generative Flows“, ICML 2025, PMLR 267, S. 5649–5668 (arXiv:2505.03561) [W] https://arxiv.org/abs/2505.03561. Nutzt „ergodisch“ im Sinne dynamischer Systeme für universelle Diffeomorphismen/Imitationslernen, **nicht** für räumliche Roboter-Coverage (in der Thesis analog zu „VITA“ in §4.4 kurz abgrenzen).

**Abgleich mit dem Projektstand vom 24.12.2026:**
- **§3.8 Baselines:** `gpmi1`/`gpmi4` (GP-konsistentes gieriges MI, E1.8) sowie TSVEC und Sun im Active Sensing (E1.4) sind implementiert, unabhängig geprüft (#91, #105) und in `gpu_sequence.ps1` eingereiht.
- **§6.5 ML-Gutachter-Checkliste:** Das Fehlen von EMA und die ungleiche Trainingsbasis gelten nur für die Bestandscheckpoints (`old500`, `dit630`, `unet630`). Die neue Architekturstudie W8 (`07_architecture_study.md`) trainiert alle 9 Backbones und 14 Variantenachsen im gemeinsamen Harness mit EMA.
- **§6.6 W6-Varianten:** V1 wurde auf gespeicherten Daten ausgewertet und nach der vorab registrierten Zeitgleichheitsregel verworfen (geprüft #77); V2 ist auf VAL und CONF25 ausgewertet und vorläufig angenommen (ungeprüft, `11_w6_varianten.md`); V3 wartet in `gpu_sequence.ps1`.
- **§1.2 Nicht-Fourier-Metrik:** Der empfohlene explorative Gegencheck der RQ2-Rangfolge mit einer sample-basierten Metrik (Sinkhorn/MMD via `geomloss`/`ErgLoss`) steht noch aus und bleibt als CPU-Robustheitsprüfung vorgesehen.

---
