# 13 Literatur-Tiefensuche: Zusammenführung der zwei Suchläufe (Woche 3, Teil A)

- **Stand:** 02.01.2027 (Nachtrag 10:00 Uhr) · **Autoren:** Claude Code (#173, §§1–7) / Antigravity (Nachtrag `r7`-Quellensättigung, 21-Volltexte-Extraktion §§4a–4b & Gesamt-Bibliografie `13_thesis_master.bib`) · **Prüfung:** Suchlauf 2, Zusammenführung, 10 Kernarbeiten und Neuheitsaussage [unabhängig geprüft](reviews/literature_deep_dive_review_r1.md) (Antigravity, 02.01.2027); Nachtrag §§4a–4b + `r7`-Sättigung + Kernmatrix + `13_thesis_master.bib` (Antigravity) und 13 Einträge aus Suchlauf 1 bleiben zur Nichtautor-Prüfung (Codex/Claude Code) offen (§8).
- **Grundlage:** [Suchlauf 1, Antigravity](13_literature_antigravity_search.md) und Suchlauf 2, Claude Code ([Protokoll und Anfragen](literature_second_pass/)). Der Bestand aus [03_related_work.md](03_related_work.md) wird nicht wiederholt, ist aber zusammen mit `related_work/related_work.bib` und `13_literature.bib` in der bereinigten Gesamt-Bibliografie [13_thesis_master.bib](13_thesis_master.bib) zusammengeführt.
- **Literaturdatei:** [13_literature.bib](13_literature.bib) mit **138** Einträgen (133 aus beiden Läufen + 5 per CrossRef/arXiv verifizierte Nachverfolgungs-Einträge aus den gelesenen Volltexten; `bibtex`-Prüfung mit `0` Fehlern und `0` Warnungen, `138/138` Einträge mit verifiziertem Link/DOI/arXiv). Strukturierte Extraktionsmatrix der 25 Kernarbeiten (Anspruch, Gegner, Metriken, Tests, Prior-Evidenz, Übernahme/Grenze, Lesetiefe): [core_papers_matrix.csv](literature_second_pass/core_papers_matrix.csv).
- **Lesetiefe:** Für **alle 21 offen zugänglichen Kernarbeiten** der 25er-Matrix (`19` arXiv-PDFs + `2` RSS-2026-Proceedings-PDFs, Abschnitte 4a und 4b) wurden am 02.01.2027 die vollständigen PDF-Volltexte gelesen und strukturiert extrahiert. Nur die **4 hinter Bezahlschranken liegenden IEEE-/ACC-Arbeiten** (`MUFM-RPL`, `Ghasemi`, `Malekzadeh`, `Yin`) sowie die übrigen Randeinträge basieren auf Metadaten und Abstracts.

## 1. Kurzfassung

1. **Die Lücke besteht nach beiden Suchen weiter, ist aber enger als bisher beschrieben.** Keiner der 21 gelesenen Volltexte oder übrigen Abstracts beschreibt die Kombination aus ergodischem Ziel, einem einzelnen dichtekonditionierten Netz für viele Zieldichten, B-Spline-Ausgabe und anschließender Stein-Verfeinerung. Jeder einzelne Baustein ist veröffentlicht.
2. **Sechs nahe Arbeiten fehlten in Suchlauf 1 und in `03`** (Abschnitt 4). Am wichtigsten sind MADP (eine Diffusions-Policy für statische Voronoi-Verteilung, geprüft auf wechselnden Dichten) und MUFM-RPL (Flow Matching für verteilte Multi-UAV-Ergodik mit Residual Policy Learning; Metadaten und Kurzfassung über DBLP/Semantic Scholar geprüft, Volltext hinter Paywall offen).
3. **Die Warm-Start-Literatur stützt unseren kritischen Befund.** WARP zeigt für ein anderes Problem, dass berichtete Gewinne verschwinden, sobald die einfache Vergleichsinitialisierung richtig gewählt ist. Das entspricht unserem Ergebnis mit `tsp_fill`.
4. **Die Suche ist nicht vollständig.** Für die enge Kernfrage brachten auf arXiv drei Runden nacheinander nichts Neues. Die nächsten Konkurrenten kamen aber über OpenAlex und Zitationsketten, und dort fehlen wegen Zugriffsgrenzen Anfragen.

## 2. Suchprotokoll

Alle Anfragen stehen in [search_log.csv](literature_second_pass/search_log.csv), die Treffer in `hits.jsonl` (nur lokal, nicht im Repo). Die Anfragen selbst sind als `queries_r1.txt` bis `queries_r6.txt` gesichert. Ich habe meine Auswahl eingefroren und committet (2ca570830), bevor ich die Liste von Antigravity las.

| Runde | Inhalt | Quelle | Anfragen (davon fehlgeschlagen) | Treffer |
|---|---|---|---:|---:|
| r1 | breite Anfragen zu allen Themen aus Teil A | arXiv / OpenAlex | 56 (0) / 56 (0) | 435 / 764 |
| c1 | Zitate vor- und rückwärts, 23 Kernarbeiten | Semantic Scholar | 46 (3) | 2 007 |
| r2 | Umfeld der nächsten Konkurrenten, dünne Themen | arXiv / OpenAlex | 62 (3) / 62 (18) | 286 / 310 |
| c2 | Zitate, 5 Arbeiten | Semantic Scholar | 10 (0) | 243 |
| r3 | Vokabular der neuen Konkurrenten | arXiv | 25 (1) | 78 |
| c3 | Zitate, 12 neue Arbeiten | Semantic Scholar | 24 (0) | 863 |
| r4 | Wiederholung fehlgeschlagener Anfragen | arXiv | 21 (0) | 48 |
| r5 | Sättigungsrunde A | arXiv | 23 (2) | 78 |
| c4 | Zitate von LPAC und Baeuerle et al. | Semantic Scholar | 4 (0) | 93 |
| r6 | Sättigungsrunde B | arXiv | 24 (2) | 38 |
| r7_missing4 | Nachholung der 4 unbeantworteten arXiv-Anfragen (Antigravity, 02.01.) | arXiv | 4 (0) | 34 |
| r7_cr_oa18 | Nachholung der 18 OpenAlex-429-Anfragen (Ersatzquelle CrossRef) | CrossRef | 18 (0) | 180 |
| r7_cr_sat_r5 | Mehrfachquellen-Sättigung A (`queries_r5.txt`, CrossRef) | CrossRef | 23 (0) | 230 |
| r7_cr_sat_r6 | Mehrfachquellen-Sättigung B (`queries_r6.txt`, CrossRef) | CrossRef | 24 (0) | 240 |

Dazu kommen 6 Textanfragen an Semantic Scholar und 1 an OpenAlex in r4, die alle an der Zugriffsgrenze scheiterten. Zusammen ergibt das 3 703 verschiedene Titel aus r1–r6 plus 684 geprüfte Einträge aus r7 (`r7_missing4` + CrossRef, Protokoll in [search_log_crossref_r7.csv](literature_second_pass/search_log_crossref_r7.csv)).

**Was die Runden zur Sättigung sagen (aktualisiert nach `r7`):**

- `r4`, `r5`, `r6` und `r7_missing4` (`4/4` erfolgreich, `34` Rohtreffer, davon 31 Warteschlangen-/RL-/Funk-Treffer und 3 bereits bekannte Ergodik-Arbeiten) lieferten auf **arXiv** `0` neue direkte Wettbewerber zur Kernfrage.
- OpenAlex blockierte am 02.01.2027 weiter mit `HTTP 429`; als zweite bibliographische Quelle (IEEE, RSS, Elsevier, Springer, NeurIPS/ICRA/IROS) deckte **CrossRef** alle 18 offenen r2-Anfragen (`18/18`) sowie beide Sättigungsrunden `r5` (`23/23`) und `r6` (`24/24`) fehlerfrei ab (`0` neue direkte Wettbewerber in beiden aufeinanderfolgenden Runden; relevante Randtreffer wie `PH-FM` Ocean Eng. 2026 und `KaDDP` ICCAS 2026 liegen außerhalb der ergodischen Abdeckung).
- Das vorgegebene Kriterium (**zwei aufeinanderfolgende Runden ohne neuen relevanten Kernfund über zwei Quellen: arXiv + CrossRef**) ist damit für die Kernfrage erfüllt (mit dem offengelegten Vorbehalt, dass CrossRef nur bibliographische Felder und keine Abstracts durchsucht und OpenAlex weiterhin `429` meldet).

**Offen geblieben:**

- Direkte Volltext-/Abstract-Suche bei OpenAlex (`429`) und IEEE Xplore (nur über CrossRef, frühere OpenAlex-Runden und Semantic Scholar abgedeckt).
- Nachverfolgung aus den Volltexten (neu in `13_literature.bib` ergänzt, alle per CrossRef/arXiv-API geprüft): `lanca2025dynamic` (IEEE RA-L 10(12), 2025), `hughes2026motionfields` (RSS 2026), `jakkala2026greedycover_rss` (RSS 2026), `jakkala2026schurmi` (IROS 2026) und `puthumanaillam2026keyed` (`arXiv:2603.14056`, One-Step Keyed Drift Fields). Zudem bestätigt sich `arXiv:2609.13295` (Sun, Bilaloglu, ..., Calinon, Murphey, angenommen in *Foundations and Trends in Robotics*, bereits in `03`) als kanonischer Übersichtsartikel.

## 3. Vergleich der beiden Trefferlisten

| Größe | Wert |
|---|---:|
| Suchlauf 1 (Antigravity) | 38 Arbeiten |
| Suchlauf 2 (Claude Code), eingefrorene Auswahl | 101 Arbeiten |
| in beiden | 16 |
| zusammen | 123 |
| Anteil der Schnittmenge an allen (Jaccard) | 0,13 |
| Arbeiten aus Suchlauf 1, die in den Rohtreffern von Suchlauf 2 stehen | 26 von 38 |

- **Die 0,13 untertreibt die Übereinstimmung.** Beide Listen hatten andere Regeln: Suchlauf 1 nahm auch schon bekannte Arbeiten auf (drei mit neuem Fundort, zwei aus `related_work.bib`), Suchlauf 2 nur unbekannte.
- Eine Hochrechnung auf die Gesamtzahl relevanter Arbeiten wäre deshalb nicht belastbar. Ich gebe keine an.
- **Nur in Suchlauf 1 und nicht in meinen Rohtreffern (12):** vor allem die klassischen neuronalen Tourenplaner (Kool, POMO, iMTSP, NICO-TSP), das Correlated Orienteering Problem, CoCo, SafeFlow, SafeFlowMPC und SOPPI.
- **Nur in Suchlauf 2 (85):** vor allem die nahen Konkurrenten, weitere Ergodik-Arbeiten, IPP-Planer und Warm-Starts aus der Raumfahrt.
- Nach dem Einfrieren kamen 10 Arbeiten aus c3, r5 und c4 dazu ([Liste](literature_second_pass/selected_titles_late.txt)). Sie zählen nicht zur Überschneidung.

**Gegenprüfung von Suchlauf 1 (Claude Code als Nichtautor):**

- 25 der 38 Einträge ließen sich mit API-Daten abgleichen. Bei 23 stimmen Titel und Autoren. Bei zwei (LieSpline-DP, Schmidtobreick et al.) war nur die Autorenliste gekürzt. Sie ist jetzt vollständig.
- Die übrigen 13 sind **nicht gegengeprüft**: die 12 oben genannten und die Dissertation von Miller, für die nur ein Titeltreffer vorliegt ([Ergebnis je Eintrag](literature_second_pass/crosscheck_antigravity.json)).
- **Zwei Fundorte per Websuche (Antigravity, 02.01.2027) geklärt:** Für **Aghazadeh et al. (`2605.13063`)** bestätigt sich kein NeurIPS-2026-Nachweis → weiter als **arXiv-Preprint** zitieren. Für **SplineFlow** (Rathod, Liò, Zhang, *Flow Matching for Dynamical Systems with B-Spline Interpolants*) bestätigt sich **NeurIPS** (`neurips.cc`, CISPA, arXiv, GitHub `santanurathod/SplineFlow`).
- Korrigiert: Celestini et al. 2024 (2410.23916) ist in IEEE RA-L 9(11) erschienen und kein reines Preprint.

## 4. Die nächsten Konkurrenten

| Arbeit | Was sie schon zeigt | Unterschied zu dieser Arbeit | Gefahr für die Neuheit |
|---|---|---|---|
| **MADP**: Vatnsdal et al., *Scalable Multi Agent Diffusion Policies for Coverage Control*, ICRA 2026, [2509.17244](https://arxiv.org/abs/2509.17244) | Diffusions-Policy lernt von einem Experten mit vollem Wissen. Geprüft mit wechselnder Zahl, Lage und Breite der Dichten | Verteilt Roboter im Raum statt eine Bahn ergodisch zu führen; laut Abstract keine Splines und keine Verfeinerung | **hoch** für „ein generatives Modell für viele Dichten“ |
| **MUFM-RPL**: Gao et al. (Hao Gao, Yanjing Huang, Siyi Zhou, Yang Shi, Yun Gao), *Multi-UAV Flow Matching for Distributed Ergodic Coverage with Residual Policy Learning*, ACC 2026, S. 2645–2650 (Web-Nachtrag 02.01.2027: DBLP/Semantic Scholar) | Formuliert verteilte Multi-UAV-Ergodik als Flow-Matching-Verteilungsabgleich mit Residual Policy Learning (Kollisionsvermeidung, Energie, Konvergenz) | Verteilte Multi-UAV-Regelung statt dichtekonditioniertem B-Spline-Warm-Start für Stein-Löser; Volltext aber weiter ungelesen | **mittel bis hoch (Volltext vor Abgabe prüfen)** |
| **Aghazadeh et al.**, *Learned Pushforward Maps*, 2026, [2605.13063](https://arxiv.org/abs/2605.13063) | Flow Matching für beweisbar ergodische Bahnen | Training je Zieldichte und Nebenbedingungen | hoch für „Flow Matching + Ergodik“ |
| **Ghasemi et al.**, *Tiny Flow Matching*, IEEE MLSP 2026, [DOI](https://doi.org/10.1109/mlsp68619.2026.11772581) | Kleine Version dieser Karten für eingebettete Rechner, sechs Zielverteilungen | Der Abstract nennt kein dichtekonditioniertes Netz | mittel; belegt schnelle Arbeit dieser Gruppe |
| **Malekzadeh et al.**, *Polar-Grid Graph Attention*, VTC 2026, [DOI](https://doi.org/10.1109/vtc2026-fall68024.2026.11758542) | Netz liest die Dichte und wählt einen Startwinkel für einen festen ergodischen Planer, verglichen bei gleichem Bahnbudget | Eine Steuergröße statt einer ganzen Bahn | **hoch** für „dichtekonditioniertes Lernen für ergodische Bahnen“ |
| **Baeuerle et al.**, *Rapid AI-based generation of coverage paths*, 2025, [2505.03560](https://arxiv.org/abs/2505.03560) | Netz liest die Zielfläche und gibt direkt die Bahn aus, **ohne Trainingslabels**, als Ersatz für einen Optimierer | Pastenauftrag statt Ergodik; kein generatives Modell im Abstract erwähnt | hoch für die Idee hinter `selfsup` |
| **Yin et al.**, *Diverse Motion Planning with Stein Diffusion Trajectory Inference*, ICRA 2025, [DOI](https://doi.org/10.1109/icra55743.2025.11127953) | Diffusions-Prior plus SVGD für Bahnen, auch für neue Umgebungen | Bewegungsplanung zu einem Ziel, keine Abdeckung | hoch für „gelernter Prior + Stein-Löser“ |

Die Arbeiten von Aghazadeh, Ghasemi und Malekzadeh stammen von denselben Autoren um H. Pishro-Nik. Auch die [Dissertation von Malekzadeh](https://doi.org/10.7275/59060) (UMass Amherst, 2026) behandelt Drohnenbahnen für vorgegebene Dichten. Vor der Abgabe sollte man diese Gruppe noch einmal prüfen.

Die Reihe zur gelernten Coverage Control (Gosrich et al. [2109.15278](https://arxiv.org/abs/2109.15278), LPAC [2401.04855](https://arxiv.org/abs/2401.04855), Cervino et al. [2409.11311](https://arxiv.org/abs/2409.11311), MADP) fehlte bisher ganz in `03`.

### 4a. Strukturierte Volltext-Extraktion der 10 offenen arXiv-Kernarbeiten (Nachtrag Antigravity, 02.01.2027, Gegenprüfung offen)

Alle zehn offen zugänglichen arXiv-Volltexte (PDFs) aus den Abschnitten 4 und 5 wurden vollständig gelesen, um Eingaben, Dichtekonditionierung, Trainings-/Inferenzkosten, Baselines und echte Überlappung mit dieser Thesis jenseits der Abstracts festzustellen:

| Arbeit (PDF) | Eingabe & Modell | Dichtekonditionierung & Trainingskosten | Gegner, Metriken & Zeitmessung | Schärfung gegenüber dieser Thesis |
|---|---|---|---|---|
| **Aghazadeh et al.** (`2605.13063`, 55 S., Preprint) | **Unkonditionales** SiLU-MLP `(s, y) ∈ ℝ³ → ℝ²` (4 Lagen / 199K Param. synth., 12 Lagen / 920K Milano); OT-CFM mit 30–50 RK4-Schritten auf radialer Rückfahr-Bahn auf Kreisring `D_δ` | **Keine Dichtekonditionierung (§5 S. 9)!** Training pro einzelner Zieldichte & Nebenbedingung: `4–12 min` CPU (synth.) bzw. **`≈100 min` auf RTX 2080 Ti** für eine Milano-Dichte (3 000 Epochen) | Gegner: TOES, Time-warp, OT, SAC, FMEC-Stein/Sinkhorn (beide degenerieren auf Milano mit `ρ = −0,12 / −0,08`); kein `tsp_2opt`/`tours16`, kein Finite-Horizon-Warm-Start. Asymptotische `O(1/√K)`-Abdeckung über `K = 128–300` Zyklen | **Kein amortisierter Dichte-Prior:** Für jede neue Zieldichte wäre `~100 min` Neutraining nötig (vs. `0,19 s` Einzelvorwärtspass bei `dit630_c1`, Faktor `~3·10⁴`). Kein glatter B-Spline-Einmalpfad, keine Stein-Verfeinerung |
| **MADP**, Vatnsdal et al. (`2509.17244v2`, ICRA 2026, 8 S.) | 4-Kanal-Lokalraster `32×32` → 3-Lagen-CNN → 8-Lagen-Spatial-Transformer (RoPE) + 50-Schritt-DDIM für Einzelschritt-Geschwindigkeit `u_i(t)` (`N = 32` Schwarm) | Imitationslernen auf 70k Schritten eines allwissenden **Voronoi/Lloyd-CVT**-Experten (1 000 Epochen, RTX 3090); generalisiert auf kleinere `σ` und 50 US-Städte | Gegner: nur DCVT und LPAC-K3; **kein** schneller geometrischer Gegner, keine Zeitparität. Inferenz **`0,36 ± 0,006 s` je Zeitschritt** auf RTX 3090 (`~216 s` für 600 Schritte) | Löst **statische Multi-Agent-Voronoi-Positionierung** (`∑ ∫_{V_i} ‖x_i−v‖² Φ`), **keine** zeitgemittelte ergodische Bahnplanung, keine B-Splines, keinen Löser-Warm-Start |
| **Baeuerle et al.** (`2505.03560`, 3 S.) | Kleines deterministisches 2D-CNN + MLP (`Conv2D 32/8/1 → Dense 64/256/12`) auf binärer Grundriss-Maske → **6-Punkt-Polygonzug** (`12` Skalare) | Label-frei über ein **eingefrorenes vortrainiertes Surrogat-Qualitäts-ANN** (Strömung + Lufteinschlüsse), nicht über exakte analytische Verlustfunktion | Gegner: nur eigener langsamer Optimierer `TIMtrace` (bis 1 Woche Rechenzeit) vs. `< 1 s` Inferenz auf 4 Produktgeometrien; keine schnelle Heuristik | **Deutlich schwächere Überlappung als der Abstract vermuten ließ:** deterministische 6-Punkt-Polylinie auf Binärmasken; Warm-Start wird in §V nur als Ausblick erwähnt, nicht getestet |
| **WARP**, Suri et al. (`2605.05728`, **NeurIPS 2026 Eval. & Datasets**, 29 S.) | Heterogenes EPD-GNN (6,4 M Param., `K = 15` Blöcke ohne Knoten-Residuals) für AC-OPF `case118` (`(x, λ, z, µ)`) | Dual-gelabelter IPOPT-Datensatz (5 000 Instanzen, ~3 h A100); per-Variable-Normierung entscheidend | Gegen fairen Löser-Standard `(l+u)/2` (22,6 IPOPT-Schritte) **verliert jeder reine Primal-Warm-Start** (`+7,8 %`, selbst exaktes Orakel `x*` verschlechtert auf `23,7` bzw. divergiert `>50`); erst voller Primal-Dual-Barrier-Zustand spart **76 %** (5,4 Schritte; Orakel 85 %, 3,3) | **Stärkster methodischer Kronzeuge:** (1) stützt unsere `tours16`-Fairnesskorrektur, (2) erklärt strukturell, warum rein primale Warm-Starts auf beschränkten Lösern an Grenzen stoßen und wann ein `λ₀`-Dualkopf nötig wird |
| **Takubo et al.** (`2606.17317v2`, IEEE iSpaRo 2026, 8 S.) | Kausaler Transformer + Linear- oder **Flow-Matching-Decoder** für 3D-Raummanipulator (Stage-2-SCP) | 90k/10k/5k SCP-Optima; **FM-Decoder schlägt Linear-Decoder besonders bei wenig Daten** und braucht nur **`n_flow = 1` Euler-Schritt** (`4–10` Schritte verschlechtern) | 300 neue Szenarien auf **Jetson AGX Orin**: `−32 %` SCP-Schritte, **`−16 %` Gesamtzeit** (`3,54` vs. `4,20 s` inkl. `0,76 s` Inferenz), gleiche Endkosten. Bei Abbruch nach Zulässigkeit drückt CT/FM das **`p99`-Quantil um 7,5×** (`1,62` vs. `12,16`) | Stützt direkt unsere Ein-/Wenig-Schritt-Befunde (W6/E2.6) sowie das Berichten von **`q90`/`p99`-Ausreißern** neben dem Median |
| **MISO**, Sharony et al. (`2411.02158v2`, ICRA 2026, 20 S.) | Transformer mit `K = 32` Ausgaben (WTA- und Mixture-Loss) für Cart-Pole (DDP), Reacher (MPPI), Driving (iLQR) | Ein Netz erzeugt multimodale Startpools in nahezu konstanter Inferenzzeit; zwei Modi: Einzel-Optimierer (best-of-`K`) und parallele Optimierer | Explizite **Garantie (§4.2, Tab. 7–8):** Aufnahme der Standard-Initialisierung in den Kandidatenpool garantiert `≤` Standardkosten in jedem Lauf | Direkte theoretische Grundlage für unseren gemischten Pool **`mix1`** (`tours16[0]` + `dit630_c1[:15]`) in `#175` |
| **GLENS**, Li et al. (`2606.00366`, 38 S.) | Diffusionsmodell (Neighborhood Structure Model) + U-Net-Guidance (Solver Behavior Model) auf den letzten `k` Löser-Iterierten | Kostenlose Datenaugmentation aus Löser-Zwischenschritten (`k = 10` gefiltert); 2-Roboter-Navigation mit SNOPT | Senkt Median-Lösezeit auf 20 Testfällen von `39,12 s` (Uniform) / `12,54 s` (DiffuSolve) auf **`9,76 s`** (`85,5 %` lokale Optima, `< 1 s` für 1 000 Samples auf L40) bei erhaltener Modusvielfalt | Liefert das Diversity-Maß (`distinct_good_count` in `#175`) und den Ausblick, SVGD-Zwischenschritte als freie Trainingsdaten zu nutzen |
| **ProxPI**, Im et al. (`2609.00941`, 12 S.) | Sampling-basiertes MPPI mit weichem Proximalterm `α‖V − U_p‖²` statt Prior-zentriertem Warm-Start | Theoretischer Beweis (Prop. 1 + `χ²`-Schranke Gl. 20): Prior-Zentrierung verwirft Löser-Korrekturen bei jedem Replan — auch bei beliebig großem Rollout-Budget | 5 Roboterplattformen (bis G1-Humanoid): Bei OOD-Fehlanpassung fällt Warm-Start auf **`0,000` Fortschritt**, während ProxPI (`0,895–0,989`) Vanilla-MPPI erreicht oder schlägt | Erklärt mechanistisch unsere OOD-Hohlring-Ausfälle (`rings`) und begründet, den gelernten Prior nicht exklusiv als einzigen Start zu erzwingen |
| **Jakkala et al.** (`2611.16877`, 19 S.) | Theoretische GP-Fehlerschranken + `GreedyCover` (submodulares Set-Cover auf prädiktiver Varianz + **TSP-Routing**) | Offline-GP-IPP mit Attentive Kernel (SRTM, 4 Karten, 102 Messpunkte); **§VIII.C:** Online-IPP braucht zusätzlich epistemische Hyperparameter-Unsicherheit | Benchmark gegen MI, Schur-MI, B-/D-Optimal, CMA-ES, BO, SGP, GD, POMDP und **Ergodic Control (Miller 2016)**: `GreedyCover` schlägt/erreicht alle kontinuierlichen Verfahren in **`< 1 s`** | Unabhängige theoretische Stütze unseres RQ1-Hauptbefunds (`tsp_ucb`/`gpmi1` vor Ergodik auf statischen Feldern) und Erklärung des AK-Verhaltens im Online-Fall |
| **Ibrahimzade et al.** (`2612.07807`, 7 S.) | Dynamisches `SMC-U` auf vereinigtem Varianzreduktions-Ziel für gekoppelte Strömungs- und Schadstofffahnen-Schätzung | 90 gehaltene 6-h-Missionen (720 Messungen, 3 Strömungstypen, unbekannte Poisson-Freisetzungen); `500 s` Rechenzeit/Mission (12/90 > 30 s Limit) | Schlägt Boustrophedon (`0,761×`) und `G-U` (`0,794×`, `−20,6 %`). **Wichtiges Volltextdetail (§III.A):** `G-U` ist nur ein **lokal-myopischer 100-m-Gitter-Planer**, kein globaler `tsp_ucb` oder `gpmi1` | Präzisiert das Gegenbeispiel: Ergodik schlägt dort einen lokal-myopischen Planer bei **zeitlich veränderlichen, advektierten Fahnen** — kein Widerspruch zu unserem Befund auf statischen Feldern |

**Einordnung der vier Paywall-Arbeiten (nur Abstract/Metadaten geprüft):** `Ghasemi et al.` (MLSP 2026) ist eine reine Niedrigrang-SVD-Kompression (`0,76 MB → 0,032 MB`, `99,45 %` Korrelation) des unkonditionalen `Aghazadeh`-Modells (kein neuer Dichte-Prior). `Malekzadeh et al.` (VTC2026-Fall) kodiert stückweise konstante Dichten auf einem Polargitter, sagt aber **nur einen einzelnen Startwinkel** für einen festen Executor voraus. `Yin et al.` (ICRA 2025, S. 15610–15616) kombiniert Diffusion + SVGD + GPMP + Path Signatures für **Start-Ziel-Bewegungsplanung**, nicht für ergodische Dichteabdeckung. Nur bei **`MUFM-RPL`** (Gao et al., ACC 2026, S. 2645–2650) bleibt mangels Volltext offen, ob bzw. wie es über wechselnde Dichten konditioniert.

### 4b. Volltext-Extraktion der 11 übrigen offenen Kernarbeiten (9 arXiv + 2 RSS 2026, Antigravity 02.01.2027, Gegenprüfung offen)

Um alle 21 frei zugänglichen Arbeiten der 25er-Kernmatrix vollständig statt nur nach Abstracts zu prüfen, wurden auch die verbleibenden 9 arXiv-PDFs (einschließlich des offenen Preprints `arXiv:2503.11235` zu Lança et al.) sowie die 2 offenen RSS-2026-Proceedings-PDFs gelesen:

| Arbeit (PDF) | Kernmethode & Befund aus dem Volltext | Exakte Kennzahlen (PDF) | Einordnung für diese Thesis |
|---|---|---|---|
| **SplineFlow**, Rathod et al. (`2601.23072v3`, NeurIPS 2026, 52 S.) | Ersetzt lineare CFM-Interpolanten durch **B-Spline-Interpolanten über Beobachtungszeitpunkte** für kontinuierliche ODE/SDE-Dynamiken (6 Dynamiksysteme + 2 Zell-Datensätze) | Theorem 3.1: `O(n⁻ᵐ)` statt `O(n⁻²)`; **`147–597×` schnelleres Training** als LatentODE (`190–279 s` vs. `28k–121k s`) bei kleinerem MSE über `p ∈ {0..0,75}` | **Wichtige Korrektur zur Abstract-Lesung:** erzeugt **keine** robotischen B-Spline-Kontrollpunkt-Bahnen; theoretische Glattheitsstütze für B-Splines im Flow Matching, kein direkter Wettbewerber |
| **SteinSQP**, Li & Chalvatzaki (`2607.12732v1`, TU Darmstadt, 12 S.) | Eingebettetes Kernel-Space-Stein-Newton-SQP (matrixfreies PDHG in JAX) + Ensemble-Merit-Globalisierung + Neustart unzulässiger Partikel | **100 % Zulässigkeit (`1 680/1 680`)** auf allen 5 Aufgaben (CSVTO `45 %` auf Panda/Push-box); bis **`108×` schneller** als serielles IPOPT (`2,61` vs. `282,6 s` auf Panda); `39–271×` kleineres `MMD²` (Annulus) | Direkte Nachbargruppe an der **TU Darmstadt**. Kein gelernter Prior, keine Ergodik; bestätigt ausdrücklich (§VI.C), dass Kernabstoßung konvergierte Ensembles in Bewegung hält (wie unsere `#57`-TSVEC-Diagnose) und Multistart die Startstreuung erbt |
| **SVIP**, Naveed et al. (`2511.09836v1`, L4DC 2026 / PMLR, 18 S.) | JAX-parallelisierte SVGD-Bahnplanung auf räumlich inhomogen zerfallender *Clarity* (normierte Differentialentropie) + harter **gatekeeper**-Sicherheitsfilter (`6 s` Horizont) | `100` Hindernisläufe (4 Umgebungen): Kollisionszeit von **`2,94 %`** (Soft-Penalty) auf **`0,0 %`** (gatekeeper); Laufzeit **`70 ms` SVGD + `40 ms` Filter** (`~100 ms` auf Quadrotor) vs. `0,7 s` für `genTISD` | Nächster aktiver SVGD-Verwandter (ohne gelernten Prior, zeitlich zerfallende Clarity). Erklärt, warum weiche Strafterme Restkollisionen hinterlassen, während ein harter Filter sie auf `0 %` drückt |
| **DARE**, Cao et al. (`2410.16687`, ICRA 2025, 7 S.) | Attention-Encoder + Diffusions-Policy, trainiert auf optimalen Ground-Truth-Frontier-TSP-Demonstrationen über partiellen 2D-Belegungskarten | `100` Szenarien (Tab. I): Optimal `499 ± 61 m`, `TARE Local 558 ± 67 m (+11,8 %)`, **`DARE 563 ± 71 m (+12,8 %)`**, `ARiANDE 579 ± 82 m`, `Utility 585 m`, `NBVP 645 m`, `Nearest 652 m` (`p = 0,16` vs. TARE) | Exakte empirische Parallele zu unserem RQ1-Ergebnis: generative Erkundung schlägt einfache Heuristiken/RL, erreicht aber höchstens Gleichstand mit starken klassischen Planern |
| **Ekşi & Kumbasar** (`2608.20662v1`, IDAP 2026, 8 S.) | Trainingsfreie physikinformierte BO über **1 Bézier-Kontrollpunkt** (`10 s/Start`) als Warm-Start für SCP-Hopping auf Asteroid 433 Eros | `20 × 10 = 200` Läufe (Tab. IV): SCP-Schritte **`8,8 → 5,9`**, einziger Konvergenzabbruch beseitigt (Gerade durchdringt Körper bis `4,5 km`); `8/10` Seeds treffen den `1,30-kg`-Korridor vs. `2,1 kg` | Stützt unabhängig sowohl die `WARP`/`tours16`-Lehre (starke trainingsfreie geometrische Initialisierer) als auch die Multi-Start-Beckenwahl |
| **FEO**, Zheng et al. (`2512.08661v2`, IEEE T-RO, 20 S.) | Gemeinsame SE(3)-Bahn- und dynamische Sensor-Footprint-Optimierung auf Punktwolken-Informationskarten mit analytischer Gradienten-Wiederverwendung | Ergodizität gegenüber Punktsensor um **`57 % / 76 % / 15 % / 62 %`** (gegen festen Footprint `57 / 74 / 66 %`, bis 1 Größenordnung auf 3D-Terrain + Drohne) gesenkt, gleichzeitig schneller | Klare Abgrenzung unserer festen Punktsensor-Annahme (`ds = 5/64`) in den Thesis-Grenzen |
| **LPAC**, Agarwal et al. (`2401.04855v5`, IEEE T-RO, 20 S.) | Dezentrales CNN + GNN + MLP, per Imitationslernen auf allwissendem Voronoi/CVT-Experten trainiert | `100` Umgebungen × `900` Schritte (Fig. 8–9): `LPAC-K3` schlägt dezentrales und zentrales CVT in normierten Voronoi-Kosten und beobachteter Fläche | Bestätigt im Volltext, dass die Coverage-Control-Linie (`Gosrich → LPAC → Cervino → MADP`) statische Multi-Roboter-Partitionierung statt ergodischer Bahn-Warm-Starts löst |
| **KDP**, Puthumanaillam & Ornik (`2603.14056v1`, 12 S.) | Amortisiert Trajektorien-Diffusion in **1 Schritt (`NFE = 1`)** mittels bedingungsgekoppeltem Driftfeld (Anziehung im Key-Raum + Abstoßung generierter Samples) | Maze2D **`124×` schneller** (`0,031` vs. `3,848 s`), AntMaze **`118×`** (`0,052` vs. `6,153 s`), Adroit `45–82×`, bei gleichen/höheren Scores; ohne Abstoßung/Keying Kollaps `90,7 → 1,05 / 2,91` (Tab. 4) | Stützt direkt unsere W8-Ein-/Wenig-Schritt-Befunde (`GF2`–`GF5`): zeigt mechanistisch, dass fehlende Abstoßung bei 1-Schritt-Generatoren zum Diversitätskollaps führt |
| **Hughes et al.** (`RSS 2026`, `p136`, 11 S.) | Strömungsadaptive **MMD**-ergodische Abdeckung auf zeitlich veränderlichen Strömungsfeldern (Ozean, soziale Ströme), auch unteraktuiert & open-loop | `30` Wirbel-Szenarien (75 Partikel, mittl. Strömung `2,56 m/s`): besucht bis **`98,67 %`** in `10 s` bei nur `0,5 m/s` (`19 %`) Roboterlimit; Hardware: Crazyflie 2.1 + 8 Spheros, Unitree Go2 | Stützt unsere MMD-Metrik-Gegenprüfung (`§7a`) und zeigt, dass RSS-2026-Ergodik dynamische Strömungsfelder adressiert |
| **GreedyCover**, Jakkala et al. (`RSS 2026`, `p183`, 11 S.) | Dreistufig: **(i) AK-GP vorab aus Pilotdaten fitten** (`544` ASV-Messpunkte), (ii) binäre Varianz-Überdeckungsmengen, (iii) submodulares GCB + TSP | Bikriterielle Garantie `½(1 − 1/e)`; schlägt `HexCover` und `Continuous-SGP` auf SRTM (`45N, 123W`) über Varianzratios `0,90 → 0,50` bei weniger Punkten, kürzerer Strecke und kleinerer Laufzeit | **Wichtige Nuance zu RQ1:** `GreedyCover` setzt eine **vorherige Pilotfahrt zum Fitten der AK-Längenskalen** voraus, während unsere RQ1-Missionen völlig blind (`0` Messpunkte) starten |
| **Lança, Jakac, Calinon & Ivić** (`2503.11235v1`, IEEE RA-L 2025, 8 S.) | Koppelt **FEM-HEDAC**-Potenzialsteuerung (Netgen/NGSolve, Dubins-Agenten) mit **FVM-OpenFOAM**-Advektions-Diffusions-Sensierungs-PDE ($\partial_t m = D\nabla^2 m - w\cdot\nabla m - \Gamma m$) für driftende Seeziele | Cavity-Flow (`3` Agenten, `1 000` Ziele): **`≈50 %` höhere Detektionsrate $\kappa$** als statisches HEDAC; Unije-Channel-SAR (`95,9 km²`, `5` UAVs, $D = 5\,\text{m}^2/\text{s}$): **`922` vs. `883/1 000` (+4,4 %)**, $\eta = 0,919 \approx \kappa = 0,922$ (ohne Diffusion `0,986` vs. `0,883`); Schrittzeit `< 3 s` CPU | Rein physik-/PDE-basierte Multi-Agent-Ergodik ohne gelernten Prior (bekanntes Strömungsfeld $w$); bestätigt die Bereichsgrenze dynamischer Felder neben Ibrahimzade et al. und Hughes et al. |

## 5. Was wir aus den übrigen Arbeiten übernehmen

### 5.1 Nutzen gelernter Startwerte

| Arbeit | Wie der Nutzen gezeigt wird | Bedeutung für uns |
|---|---|---|
| WARP, Suri et al. 2026, [2605.05728](https://arxiv.org/abs/2605.05728) | Frühere Arbeiten meldeten 30–46 % weniger Schritte gegen einen schwachen Startwert. Gegen den üblichen Startwert des Lösers bleibt bei rein primalen Vorhersagen kein Gewinn. Mit Dualvariablen sinkt die Schrittzahl im Orakelversuch von 23 auf 3 | **Stärkste Stütze für unser Protokoll mit `tsp_fill`.** Spricht auch für den λ₀-Kopf. Anderes Problem (Stromnetze, Innere-Punkte-Löser) |
| Takubo et al. 2026, [2606.17317](https://arxiv.org/abs/2606.17317) | 300 neue Szenarien auf eingebetteter Hardware: bis 32 % weniger Schritte, 16 % weniger Zeit, gleiche Endkosten, **weniger sehr schlechte Fälle** | Vorbild für den Bericht: Zeit, Endkosten und schlechte Fälle getrennt. Der Zeitgewinn ist kleiner als der Schrittgewinn |
| MISO, Sharony et al., ICRA 2026, [2411.02158](https://arxiv.org/abs/2411.02158) | Mehrere Startlösungen, Auswahl vor oder parallele Optimierung (beide Läufe) | Test B1 mit gemischtem Pool |
| GLENS 2026 [2606.00366](https://arxiv.org/abs/2606.00366), AmorGS 2023 [2308.03960](https://arxiv.org/abs/2308.03960), Beeson et al. 2024 [2412.20023](https://arxiv.org/abs/2412.20023) | Startwerte sollen schnell konvergieren **und** viele verschiedene Minima treffen. GLENS lernt zusätzlich aus Zwischenschritten des Lösers | Zahl verschiedener guter Lösungen als zweite Messgröße. Zwischenschritte der SVGD-Läufe als billige Trainingsdaten (Ausblick) |
| ProxPI, Im et al. 2026, [2609.00941](https://arxiv.org/abs/2609.00941) | Ein unpassender Prior hält den Planer fest. Als weicher Zusatzterm erreicht er auch außerhalb der Trainingsdaten wieder das Niveau ohne Prior | Passt zu den Hohlring-Ausfällen: den Prior als einen Kandidaten von mehreren nutzen |
| Ekşi & Kumbasar 2026, [2608.20662](https://arxiv.org/abs/2608.20662) | Startwert aus kurzer Bayes-Optimierung, **ohne Training**, besser als die Gerade | Einfache Startwerte sind auch anderswo stark |
| Lembono et al. 2020 [2001.11751](https://arxiv.org/abs/2001.11751), Banerjee et al. 2020 [DOI](https://doi.org/10.1109/aero47225.2020.9172293) | Frühe gelernte Startwerte, z. B. 9,5 auf 3,0 Schritte | Ursprung des Vorgehens |

### 5.2 Ergodik, Active Sensing und Tourenplanung

| Arbeit | Kernaussage | Bedeutung für uns |
|---|---|---|
| Jakkala et al. 2026, [2611.16877](https://arxiv.org/abs/2611.16877) | Die Vorhersagevarianz ist das theoretisch richtige Ziel für GP-Messplanung. GreedyCover schlägt im Benchmark bekannte Informationsmaße | Erklärt, warum `gpmi1` stark ist. **GreedyCover fehlt als Baseline** und gehört in die Grenzen |
| Ibrahimzade et al. 2026, [2612.07807](https://arxiv.org/abs/2612.07807) | In 90 Simulationen schlägt ergodische Messung einen gierigen Planer **mit demselben Zielwert** um 20,6 % | **Gegenbeispiel zu unserem RQ1-Ergebnis**, aber bei zeitlich veränderlichen Feldern. Unsere Aussage gilt nur für ruhende Felder |
| Wong et al. [2503.10853](https://arxiv.org/abs/2503.10853), Silva & Ayanian [2605.21719](https://arxiv.org/abs/2605.21719); SAGE [2608.19671](https://arxiv.org/abs/2608.19671); Mendoza et al. [2604.04280](https://arxiv.org/abs/2604.04280) | Ergodische Planung auf Graphen, mit Rückmeldung, mit wandernden Zielen | Stärken der Ergodik liegen oft bei wechselnden Zielen und vielen Robotern, die wir nicht testen |
| Sulana et al. 2026 [2610.21823](https://arxiv.org/abs/2610.21823); Zheng et al., T-RO [2512.08661](https://arxiv.org/abs/2512.08661) | Zeitoptimale Suche mit Rückweg; bewegter Sensorbereich | Zeitoptimale Ergodik und reale Sensoren als Grenze und Ausblick |
| Clarity-SVGD, Naveed et al. 2025, [2511.09836](https://arxiv.org/abs/2511.09836) | SVGD plant informative Bahnen mit Sicherheitsprüfung | Nächster Verwandter von `dit630+S60` ohne gelernten Prior |
| DARE 2024 [2410.16687](https://arxiv.org/abs/2410.16687), FLEX 2026 [2612.36295](https://arxiv.org/abs/2612.36295), GUIDE 2025 [2509.19916](https://arxiv.org/abs/2509.19916) | Diffusion oder Flow Matching für Erkundung unbekannter Karten | Generative Planer aus dem Belief sind etabliert. DARE meldet Gleichstand mit klassischen Planern, keinen Vorsprung |
| Hitz et al. 2017 [DOI](https://doi.org/10.1002/rob.21722), Ott et al. 2024 [2404.18374](https://arxiv.org/abs/2404.18374), IA-TIGRIS 2025 [2502.15961](https://arxiv.org/abs/2502.15961) | Kontinuierliche oder baumbasierte Messplanung | Fehlende klassische Baselines benennen |
| Waterberry Farms 2023, [2305.06243](https://arxiv.org/abs/2305.06243) | Benchmark, der Planer und Belief-Modell gemeinsam bewertet | Anker für die Trennung nach Kernel (RBF, AK) |
| Joshi et al. 2020 [2006.07054](https://arxiv.org/abs/2006.07054); Seo et al. 2026 [DOI](https://doi.org/10.1109/access.2026.3717897) | Übertragung neuronaler Tourenplaner auf andere Größen; gelernte Scanreihenfolge plus 2-opt | Ein gelernter Tourenplaner wäre der natürliche Gegner von `tsp_fill`. Nicht getestet |

Die Extraktion zu den 22 Arbeiten, die nur Suchlauf 1 fand, steht dort in Abschnitt 3. Eine maschinenlesbare Gesamtextraktion über alle **25 Kernarbeiten** — davon **21 mit vollständiger PDF-Volltextextraktion** (`19` arXiv + `2` RSS 2026, Abschnitte 4a und 4b) und nur **4 Paywall-Einträge** (`abstract_only`: `MUFM-RPL`, `Ghasemi`, `Malekzadeh`, `Yin`), jeweils mit expliziter Spalte `read_depth` — liegt in [core_papers_matrix.csv](literature_second_pass/core_papers_matrix.csv). Alle übrigen Arbeiten stehen nur in der Literaturdatei.

## 6. Folgerungen für die Tests (#174, #175)

1. **B1 (gemischter Pool) bleibt der beste Kandidat.** MISO und ProxPI stützen die Idee, GLENS die Messgröße. Vorschlag: zusätzlich zur Energie den Anteil sehr schlechter Fälle und die Zahl verschiedener guter Lösungen vorab festlegen (umgesetzt in `#175` als `q90`-KI und `distinct_good_count`).
2. **Bei jedem Vergleich den besten einfachen Startwert mitführen.** WARP (und Ekşi & Kumbasar) zeigen, was sonst passiert (umgesetzt mit `tours16` und `tsp_2opt`).
3. **B2 (viele Dichten gleichzeitig, `T3`) hat eine direkt quantifizierte Lücke.** Aghazadeh et al. trainieren je Zieldichte (`4–12 min` CPU synth. bzw. `≈100 min` RTX 2080 Ti für eine Milano-Dichte, §4a), während ein amortisiertes Modell eine neue Dichte in `~0,19 s` bedient.
4. **`tsp_fill` im Batch fair umsetzen**, also mit `2-opt` und mehreren CPU-Kernen (`T3`). Sonst entsteht der Vorteil durch die Umsetzung.
5. **Zeitlich veränderliche Felder** wären das Gebiet, in dem Ergodik laut Ibrahimzade et al. und Hughes et al. (RSS 2026) gewinnt. Für den 09.01. ist das zu groß und gehört in den Ausblick.

## 7. Neuheit: was die Thesis sagen kann

**Haltbar (Vorschlag):**

> In zwei getrennten Suchläufen samt CrossRef-Sättigungsprüfung und Volltextlektüre aller 21 offen zugänglichen Kernarbeiten (Januar 2027) fanden wir keine Arbeit, die ein einzelnes dichtekonditioniertes Flow-Matching-Modell für B-Spline-Bahnen als Startwert für Stein-basierte ergodische Löser nutzt und dessen Nutzen bei gleicher Rechenzeit gegen starke einfache Startwerte misst. Die Volltextprüfung bestätigt zudem, dass die scheinbar nächsten Arbeiten entweder pro Dichte neu trainieren (`Aghazadeh et al.`, `≈100 min` GPU/Dichte), statische Multi-Agent-Voronoi-Positionierung statt ergodischer Bahnen lösen (`MADP`, `LPAC`), B-Splines nur als zeitliche Fluss-Interpolanten in ODE/SDE-Dynamiken einsetzen (`SplineFlow`), oder nur deterministische 6-Punkt-Polylinien über ein Surrogat-ANN vorhersagen (`Baeuerle et al.`).

**Nicht haltbar:**

- „Erste Verbindung von Flow Matching und Ergodik“ (Aghazadeh et al.).
- „Erstes generatives Modell für Abdeckung bei wechselnden Dichten“ (MADP).
- „Erster gelernter Prior für einen Stein-Löser“ (Yin et al.).
- „Erstes Netz, das ohne Labels aus einem Zielgebiet eine Bahn erzeugt“ (Baeuerle et al.).
- „Es existiert keine Arbeit …“ wie im Entwurf von Suchlauf 1, Abschnitt 5. Die Suche belegt nur, dass wir keine gefunden haben.

**Der stärkste eigene Beitrag** ist nach dieser Suche der faire Vergleich: gleiche Rechenzeit, gleiche Strecke, starke einfache Gegner und die Grenzen des Priors.

## 8. Offene Punkte (Stand 02.01.2027 nach Volltext- & `r7`-Nachtrag)

1. **Paywall-Volltexte vor Thesis-Abgabe (über TU-Darmstadt-Bibliothek):** vor allem **`MUFM-RPL`** (ACC 2026, S. 2645–2650) sowie zur Abrundung `Yin et al.` (ICRA 2025), `Malekzadeh et al.` (VTC2026-Fall) und `Ghasemi et al.` (MLSP 2026). Alle **21 offen zugänglichen Kernarbeiten** der 25er-Matrix (`19` arXiv + `2` RSS 2026) sind in den Abschnitten 4a und 4b vollständig gelesen und extrahiert.
2. **Nichtautor-Gegenprüfung der 13 Einträge aus Suchlauf 1** (`crosscheck_antigravity.json`, durch Codex oder Claude Code) sowie Nichtautor-Prüfung dieses `r7`/§§4a–4b/Matrix-Nachtrags (Antigravity).
3. **OpenAlex-Volltext-/Abstract-Suche:** blieb am 02.01.2027 durch `HTTP 429` blockiert; die 4 unbeantworteten arXiv-Anfragen wurden erfolgreich nachgeholt (`r7_missing4`), und die 18 fehlenden OpenAlex-Anfragen sowie beide Sättigungsrunden `r5`/`r6` wurden ersatzweise vollständig über CrossRef (`65/65`, `0` neue direkte Wettbewerber) abgeschlossen.

## 9. Reproduktion

```powershell
$l = "Kontext/2026-12-19_autonome_forschung/literature_second_pass"; $b = "Kontext/2026-12-19_autonome_forschung"
.venv\Scripts\python.exe thesis_architecture\research_2026_12\lit_search.py query --queries $l/queries_r5.txt --sources openalex --limit 30 --round r7 --out $l
.venv\Scripts\python.exe thesis_architecture\research_2026_12\lit_compile.py overlap --first $b/13_literature_antigravity.bib --second $b/13_literature_claude.bib
.venv\Scripts\python.exe thesis_architecture\research_2026_12\lit_compile.py merge --inputs $b/13_literature_antigravity.bib $b/13_literature_claude.bib $b/13_literature_late.bib --out $b/13_literature.bib
.venv\Scripts\python.exe -m pytest thesis_architecture\research_2026_12\tests\test_lit_tools.py
```
