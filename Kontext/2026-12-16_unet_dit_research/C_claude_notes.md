# Track C (Claude Code) — eigene Verifikation und Recherche, 2026-12-16

## C1. Am Code / an den Daten selbst nachgemessen

Skripte: `scratchpad/facts.py`, `scratchpad/clamp.py` (lokal, `.venv`, CPU). Zahlen reproduzierbar.

| Befund | Messung | Bewertung |
|---|---|---|
| Parameterverteilung U-Net (87,5 M) | bot1 15,4 M, bot2 15,4 M, enc3 13,0 M, bot_cross_attn 12,4 M, self_attn 9,4 M, dec1 9,4 M → **52,5 M (60 %) arbeiten auf 7 Tokens, mit enc3 (13→7) 65,5 M (75 %)**; dec1 läuft schon auf 13 Tokens (Korrektur nach Antigravity-Review; ursprünglich hier fälschlich 86 % inkl. dec1) | Kapazität sitzt an der Stelle mit der geringsten Auflösung; Größenvergleich U-Net vs. DiT damit nicht fair |
| DiT (40,0 M) | 39,0 M in 12 Blöcken, gleichmäßig über alle 25 Tokens | sauber |
| U-Net-Zeiteinbettung, t ∈ [0,1] ungeskaliert | nur **15 von 192** Frequenzen drehen über t ∈ [0,1] um mehr als 0,5 rad; 48 um mehr als 0,1 rad | kein Bug im engeren Sinn (eine glatte Funktion von t bleibt lernbar), aber ~3/4 der Kanäle sind praktisch konstant. Die DiT (1000·t) hat 106/128 aktive Frequenzen |
| Fourier-Merkmale der Partikel (scale 1.0) | ‖W‖ je Frequenz: Median 1,1, 95 % 2,5, max 3,4 **Perioden pro Einheitsquadrat** | sehr niederfrequent; Tancik et al. (2020) empfehlen für [0,1]-Koordinaten deutlich größere σ (~10). Schmale Peaks (Buchstaben, Ringe) muss das Token-MLP selbst „schärfen“ |
| Augmentierung clampt nach Rotation/Skalierung/Verschiebung auf [0,1] | auf dem LM-Datensatz (6.816 Train-Bahnen): **70,1 % der augmentierten Bahnen haben ≥ 1 geclampten Kontrollpunkt, 13,2 % aller Kontrollpunkte werden geclampt** (Produktionsbereiche rot ±20°, scale 0,75–1,25, trans ±0,08) | Zielbahn wird nicht-rigide verzerrt (Randsegmente plattgedrückt) und ist danach kein Solver-Optimum mehr für die transformierte Dichte → Label-Rauschen. Wichtiger, bisher übersehener Punkt |
| Datensatz | `transfer/ergodic_dataset_lm_nxi25.db`: train 6.816 Zeilen / 2.272 Dichten (~3 Starts pro Dichte), val 48, val_flat 72, val_start 96; Solver `lm_teacher` mit Kandidaten-Auswahl (`selected_cand`) | **genau eine Zielbahn pro (Dichte, Start)**. Die Bedingungsverteilung ist im Datensatz praktisch deterministisch; „Multimodalität“ lernt das Modell nur über Nachbarschaft von Bedingungen + Augmentierung. Folgen für OT-Kopplung, CFG und Diversitätsargumente |
| Teacher-Auswahl | `lm_teacher` (`lm_K16_cont_o2_w15`, n_init 30, Pool aus 3 Polish-Stufen): im Mittel **32 zulässige Kandidaten pro Bedingung (1–90), gespeichert wird nur einer** | Multimodale Zieldaten wären ohne neue Methode erzeugbar (Top-k statt Top-1 speichern), erfordern aber Neugenerierung |
| ErgLoss-Präzision | ergodic_metric.py:249–253 rechnet explizit in float32 trotz bf16-Autocast | bf16-Bedenken unbegründet |
| Uniforme Parametergewichte im ErgLoss | ergodic_metric.py:72, 88 (`.mean(dim=1)`), 111 (`a = 1/T`) | bestätigt |
| Inpaint-Überschreib-Bug aus dem Deep-Dive (start.py:467) | ist behoben: `inpaint = start_b is not None and (inpaint_start or getattr(model,'start_inpaint',False))` | alte Behauptung veraltet |
| Hindernis-Abstoßung auf verrauschtem x | start.py:494 `curve_repulsion_grad(x, …)`; `guide` dagegen auf x + (1−t)v (start.py:501) | bestätigt |
| U-Net-Cross-Attention nicht null-initialisiert, kein Gate | start.py:134–155; FlowHead-Ausgang ebenfalls nicht null | bestätigt; DiT ist sauber null-initialisiert (dit.py:235–244) |
| CFG-Null-Zweig | null token ersetzt alle 256 Partikel-Tokens; **Startpunkt bleibt im Null-Zweig erhalten** (start.py:478–483) | sinnvoll (Start ist hart), aber CFG verstärkt damit nur den Partikel-Anteil – sollte in der Arbeit so benannt werden |
| Training | AdamW 1e-4, wd 1e-4, Cosine, bf16-Autocast (auch um Sinkhorn), Grad-Clip 1.0, **kein EMA**, t ~ U[0,1], unabhängige Kopplung, p_drop 0,1 | Standard-Rezept von 2023; Abweichungen vom 2024–26-Standard: EMA, t-Verteilung |

## C2. Literatur (selbst recherchiert, mit Quellen)

**Direkt verwandte Ergodik-Arbeiten (Related Work, Pflicht):**
- Sun, Pinosky, Murphey, *Flow Matching Ergodic Coverage*, RSS 2025, arXiv 2504.17872 — per-Instanz-Optimierung (LQ-Flow-Matching, Fourier/Stein/Sinkhorn-Flüsse), **nichts wird über Zielverteilungen gelernt**; Zeitgewichtung uniform (1/T ∫ dt), keine Bogenlänge. Das ist der Teacher-Kern der Datengenerierung.
- Sun, Kwon, Murphey, *Scalable Coverage Trajectory Synthesis on GPUs as Statistical Inference*, RSS-2025-Workshop, arXiv 2511.11514 — ebenfalls per Instanz, GPU-parallel.
- Aghazadeh et al., *Ergodic Trajectory Design by Learned Pushforward Maps: Provable Coverage via Conditional Flow Matching*, arXiv 2605.13063 (Mai 2026; als NeurIPS-2026-Poster gelistet) — lernt mit OT-CFM eine Pushforward-Abbildung **pro Zieldichte** (MLP, unkonditioniert), Trajektorie = Abbildung einer analytischen Latenz-Bahn; Konvergenzschranke O(1/√K). Unterschied zur Thesis: **nicht amortisiert über Dichten**, kein Warm-Start für einen Solver. → Abgrenzung: die Thesis ist (soweit gefunden) die amortisierte, dichte-konditionierte Variante.
- Chen et al., *3D-CovDiffusion: 3D-Aware Diffusion Policy for Coverage Path Planning*, arXiv 2510.03011 (IROS 2026 laut HF-Checkpoint) — Coverage-Pfade aus Punktwolken per Diffusion Policy; nicht ergodisch, aber nächster Verwandter für „Punktwolke → Coverage-Bahn“.

**Warm-Start-Literatur:**
- Li et al., *DiffuSolve*, arXiv 2403.05571 — konditionale Diffusion als Warm-Start für nichtkonvexe TrajOpt; „DiffuSolve+“ fügt im Training einen Constraint-Verletzungs-Term hinzu (Analogon zu unserem ErgLoss auf x1_hat); 2–11× Effizienzgewinn. Evaluationsrahmen (Erfolgsrate/Zeit nach Solver) ist das Vorbild für unsere Phase-1-Metrik.
- Idoko, (Jadhav), Singh, *Flow-Opt*, arXiv 2510.09204, IEEE T-ASE 2026 — DiT-Generator mit **permutationsinvarianten Encodern** für Roboter/Karte + gelernter Initialisierung für den Safety-Filter-Solver.

**Backbone/Conditioning:**
- Peebles & Xie, DiT (ICCV 2023): adaLN-Zero schlägt Cross-Attention und In-Context-Conditioning.
- Dasari et al., *The Ingredients for Robotic Diffusion Transformers*, arXiv 2410.10088: naive Cross-Attention-Transformer-Policies sind schwer zu trainieren, adaLN-Zero stabilisiert.
- Chi et al., *Diffusion Policy* (RSS 2023, arXiv 2303.04137): CNN-U-Net robuster gegen Hyperparameter, Transformer empfindlicher (Dropout/WD aufgabenabhängig). → Für kleine Daten ist U-Net-als-Default **nicht** veraltet; unser U-Net-Problem ist die konkrete Dimensionierung, nicht die Familie.
- Ze et al., *3D Diffusion Policy* (DP3, arXiv 2403.03954): **kompakter MLP-Punktwolken-Encoder schlägt PointNet++/PointNeXt/Point Transformer**; Folgearbeiten bestätigen. → Ein großer Set-Transformer/Perceiver ist kein Selbstläufer; eher kleine Änderungen (Fourier-Skala, Dichte-Gewichtung) zuerst.

**Training/Sampling:**
- Kynkäänniemi et al., *Applying Guidance in a Limited Interval…*, NeurIPS 2024, arXiv 2404.07724: CFG am Anfang schädlich, am Ende unnötig, in der Mitte nützlich. Zero-retrain.
- Cheng & Schwing, *The Curse of Conditions*, arXiv 2503.10636: **Minibatch-OT-Kopplung versagt im konditionalen Fall** (bedingungsblinde Kopplung → schiefer Prior, Train/Test-Mismatch), Abhilfe C2OT. → Die Empfehlung „Minibatch OT-CFM“ aus dem Deep-Dive ist für unser stark konditioniertes Setting so nicht haltbar.
- Li & He, *Back to Basics (JiT)*, arXiv 2511.13720, CVPR 2026: x-Prädiktion schlägt v/ε **bei hochdimensionalen Patches**; bei kleinen Patches sind alle Ziele ok. Unser Ausgang (25×2) ist niedrigdimensional → höchstens schwacher Effekt erwartet. Interessant aber: der ErgLoss arbeitet ohnehin auf x1_hat, eine x1-Parametrisierung würde Loss und Ausgabe zusammenführen.
- Geng et al., *MeanFlow*, NeurIPS 2025, arXiv 2505.13447: 1-NFE ohne Distillation. Robotik-Pendants: FlowPolicy (Consistency-FM, arXiv 2412.04987), One-Step Flow Policy (arXiv 2603.12480), Flow-to-One-Step (IMLE-Distillation, arXiv 2603.09415). Bekannter Zielkonflikt: Consistency-Methoden mitteln über Moden, Distillation kann Diversität kosten.
- π0 (arXiv 2410.24164): Flow-Matching-Aktionsexperte mit Beta-verteilter Zeit (mehr Gewicht auf verrauschte Zeiten); Richtung je nach Zeitkonvention in Sekundärquellen widersprüchlich → nur als „nicht-uniforme t-Verteilung ist Standard“ zitieren.

## C3. Vorläufige eigene Thesen (zur Diskussion mit den Peers)

1. Die größten *billigen* Hebel liegen nicht in einer neuen Architektur, sondern in (a) Daten-Augmentierung ohne Clamping, (b) Metrik-Konsistenz (Bogenlänge) zwischen ErgLoss, Auswahl und Evaluation, (c) Sampler (Interval-CFG, Heun, KV-Cache).
2. Das U-Net ist nicht „schlechter, weil U-Net“, sondern überdimensioniert an der falschen Stelle (60–75 % der Parameter auf 7 Tokens) und schwächer konditioniert (Zeit). Ein faires Urteil U-Net vs. DiT braucht gleiche Parameterzahl und gleiche Zeiteinbettung.
3. Da es pro Bedingung nur eine Zielbahn gibt, ist „Diversität“ kein Lernziel des CFM, sondern ein Nebenprodukt. Diversität für den Downstream-Solver muss man explizit erzeugen (Seeds, Guidance, Repulsion) oder die Daten multimodal machen (mehrere Teacher-Kandidaten pro Bedingung speichern statt nur `selected_cand`).
4. OT-Kopplung, MeanFlow und Perceiver sind für dieses Setting (kleine Daten, 25 Tokens, 2D, Warm-Start-Einsatz) eher „over-hyped“; zuerst die obigen Punkte.
