# 13 Literatur-Tiefensuche: Zusammenführung der zwei Suchläufe (Woche 3, Teil A)

- **Stand:** 02.01.2027 · **Autor:** Claude Code (#173). **Prüfung:** Suchlauf 2, Zusammenführung, 10 Kernarbeiten und Neuheitsaussage [unabhängig geprüft](reviews/literature_deep_dive_review_r1.md) (Antigravity, 02.01.2027); 13 Einträge aus Suchlauf 1 und Volltextlektüre bleiben offen (§8).
- **Grundlage:** [Suchlauf 1, Antigravity](13_literature_antigravity_search.md) und Suchlauf 2, Claude Code ([Protokoll und Anfragen](literature_second_pass/)). Der Bestand aus [03_related_work.md](03_related_work.md) wird nicht wiederholt.
- **Literaturdatei:** [13_literature.bib](13_literature.bib) mit 133 Einträgen aus beiden Läufen.
- **Lesetiefe:** Von den Arbeiten wurden nur Metadaten und, soweit verfügbar, Abstracts gelesen. **Kein Volltext wurde gelesen.** Zahlen in den Tabellen stammen aus den Abstracts.

## 1. Kurzfassung

1. **Die Lücke besteht nach beiden Suchen weiter, ist aber enger als bisher beschrieben.** Keiner der gelesenen Abstracts beschreibt die Kombination aus ergodischem Ziel, einem Netz für viele Zieldichten, B-Spline-Ausgabe und anschließender Stein-Verfeinerung. Jeder einzelne Baustein ist veröffentlicht.
2. **Sechs nahe Arbeiten fehlten in Suchlauf 1 und in `03`** (Abschnitt 4). Am wichtigsten sind MADP (eine Diffusions-Policy, geprüft auf wechselnden Dichten) und MUFM-RPL (Flow Matching für ergodische Abdeckung mit mehreren Drohnen). Von MUFM-RPL liegt nur der Titel vor.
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

Dazu kommen 6 Textanfragen an Semantic Scholar und 1 an OpenAlex in r4, die alle an der Zugriffsgrenze scheiterten. Zusammen ergibt das 3 703 verschiedene Titel.

**Was die Runden zur Sättigung sagen:**

- r4, r5 und r6 lieferten auf arXiv keine neue Arbeit zur Kernfrage. r5 brachte eine Randarbeit zur Coverage Control (arXiv 2409.11311).
- c4 lieferte noch zwei Randarbeiten: Netze, die Klebe- oder Pastenbahnen für eine Zielfläche planen.
- Das vorgegebene Kriterium (zwei Runden ohne relevanten Fund **über mehrere Quellen**) ist damit **nicht erfüllt**. Erfüllt ist es nur für arXiv und die enge Kernfrage.
- Die Aussage „Sättigung 2/2“ in Suchlauf 1 war zu stark: Die Arbeiten aus Abschnitt 4 tauchten dort nicht auf.

**Offen geblieben:**

- 18 Anfragen, die nur bei OpenAlex fehlschlugen (bei arXiv liefen sie), und alle Anfragen aus r3, r5 und r6, die bei OpenAlex gar nicht gestellt wurden.
- 4 Anfragen ohne jede Antwort: `ergodic AND policy AND demonstration`, `search path planning AND probability AND transformer`, `spectral multiscale coverage`, `trajectory AND target distribution AND neural AND search AND unmanned`.
- IEEE Xplore wurde nicht direkt durchsucht, sondern nur über OpenAlex und Semantic Scholar.
- Websuche und Seitenabruf waren in dieser Sitzung nicht freigegeben.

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

Die Extraktion zu den 22 Arbeiten, die nur Suchlauf 1 fand, steht dort in Abschnitt 3. Alle übrigen Arbeiten stehen nur in der Literaturdatei.

## 6. Folgerungen für die Tests (#174, #175)

1. **B1 (gemischter Pool) bleibt der beste Kandidat.** MISO und ProxPI stützen die Idee, GLENS die Messgröße. Vorschlag: zusätzlich zur Energie den Anteil sehr schlechter Fälle und die Zahl verschiedener guter Lösungen vorab festlegen.
2. **Bei jedem Vergleich den besten einfachen Startwert mitführen.** WARP zeigt, was sonst passiert.
3. **B2 (viele Dichten gleichzeitig) hat eine passende Lücke.** Aghazadeh et al. trainieren je Dichte. Ein Vergleich mit deren Trainingszeit braucht aber den Volltext.
4. **`tsp_fill` im Batch fair umsetzen**, also mit mehreren CPU-Kernen. Sonst entsteht der Vorteil durch die Umsetzung.
5. **Zeitlich veränderliche Felder** wären das Gebiet, in dem Ergodik laut Ibrahimzade et al. gewinnt. Für den 09.01. ist das zu groß und gehört in den Ausblick.

## 7. Neuheit: was die Thesis sagen kann

**Haltbar (Vorschlag):**

> In zwei getrennten Suchläufen (Januar 2027, nicht erschöpfend, überwiegend Abstracts) fanden wir keine Arbeit, die ein einzelnes dichtekonditioniertes Flow-Matching-Modell für B-Spline-Bahnen als Startwert für Stein-basierte ergodische Löser nutzt und dessen Nutzen bei gleicher Rechenzeit gegen starke einfache Startwerte misst.

**Nicht haltbar:**

- „Erste Verbindung von Flow Matching und Ergodik“ (Aghazadeh et al.).
- „Erstes generatives Modell für Abdeckung bei wechselnden Dichten“ (MADP).
- „Erster gelernter Prior für einen Stein-Löser“ (Yin et al.).
- „Erstes Netz, das ohne Labels aus einem Zielgebiet eine Bahn erzeugt“ (Baeuerle et al.).
- „Es existiert keine Arbeit …“ wie im Entwurf von Suchlauf 1, Abschnitt 5. Die Suche belegt nur, dass wir keine gefunden haben.

**Der stärkste eigene Beitrag** ist nach dieser Suche der faire Vergleich: gleiche Rechenzeit, gleiche Strecke, starke einfache Gegner und die Grenzen des Priors.

## 8. Offene Punkte

1. **MUFM-RPL** Volltext (ACC 2026, S. 2645–2650) beschaffen und lesen (Web-Metadaten/Kurzfassung am 02.01.2027 bestätigt: verteilter Multi-UAV-Flow-Matching-Abgleich + Residual Policy Learning; genaue Konditionierung auf wechselnde Dichten bleibt bis zur Volltextlektüre offen).
2. Volltexte von MADP, Aghazadeh et al., Yin et al. und Baeuerle et al. lesen, vor allem zu Eingaben, Gegnern und Zeitmessung.
3. Die offenen Anfragen aus Abschnitt 2 nachholen, sobald OpenAlex und arXiv wieder antworten.
4. Die 13 nicht gegengeprüften Einträge aus Suchlauf 1 klären (die beiden NeurIPS-Fundorte wurden am 02.01.2027 per Websuche geklärt: Aghazadeh et al. bleibt Preprint, SplineFlow ist NeurIPS).

## 9. Reproduktion

```powershell
$l = "Kontext/2026-12-19_autonome_forschung/literature_second_pass"; $b = "Kontext/2026-12-19_autonome_forschung"
.venv\Scripts\python.exe thesis_architecture\research_2026_12\lit_search.py query --queries $l/queries_r5.txt --sources openalex --limit 30 --round r7 --out $l
.venv\Scripts\python.exe thesis_architecture\research_2026_12\lit_compile.py overlap --first $b/13_literature_antigravity.bib --second $b/13_literature_claude.bib
.venv\Scripts\python.exe thesis_architecture\research_2026_12\lit_compile.py merge --inputs $b/13_literature_antigravity.bib $b/13_literature_claude.bib $b/13_literature_late.bib --out $b/13_literature.bib
.venv\Scripts\python.exe -m pytest thesis_architecture\research_2026_12\tests\test_lit_tools.py
```
