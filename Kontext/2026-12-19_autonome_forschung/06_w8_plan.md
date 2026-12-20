# W8 Architekturstudie: Plan und Präregistrierung (Stand 20.12.2026, Claude Code)

Grundlage: Auftrag §5a (`00_auftrag_spec.md`), `Kontext/2026-12-16_unet_dit_research/01_synthese.md` (Befunde A1–A6,
K1–K8, T1–T10, Stufe B, Prüfer-Checkliste §6), `03_unet2_plan.md`, `04_unet2_pilot_ergebnisse.md`,
`05_cluster_bestand_daten_plan.md` (P2-Lernkurven bis 13 320 Updates), Worktree `unet2-worktree` (nur gelesen).
Status: **Plan, noch kein Training.** Die Präregistrierung steht in `decisions.md` (Eintrag „W8 Präregistrierung“)
und gilt ab ihrem Zeitstempel; jedes W8-Training liegt danach.

## 0. Was es schon gibt (nicht neu bauen)

| Baustein | Ort | Stand |
|---|---|---|
| `MatchedTrainer` (Mikrobatches = Gradientenakkumulation, FP16-Replay, EMA, Meilenstein-Snapshots, Seed, `--max_updates`, Resume mit Init-Prüfsumme, Manifest) | Worktree `thesis_architecture/flow_matching_runner_start.py` (+709 Zeilen ggü. `38fa187a`) | von Antigravity/Claude/Codex reviewt (E3b/E3c, Nachtrag A/B); `unet2-dev` ist identisch |
| unet2-Modell, Cache-API, Factory | Worktree `flow_matching_cond_particles_unet2.py`, `particle_model_factory.py`, `model_zoo.py` | Tests 11/11, 8/8, 15/15, 5/5 |
| Stufe-A-Harness mit `cfg_mode`/`kv_storage` | Worktree `evaluation_full_matrix/stageA_model_probes/` | auf dem Forschungsbranch nur die ältere Fassung |
| P1/P2-Lernkurven (unet2, DiT-6, DiT-12, altes U-Net) | Worktree `stageA_model_probes/results/e3b_p1_dev.csv`, `e3b_p2_dev.csv` | ein Seed, Dev = VAL |

**Übernahme:** Auf dem Forschungsbranch sind `flow_matching_runner_start.py`, `flow_matching_cond_particles_start.py`,
`model_zoo.py`, `model_registry.py`, `planner.py`, `visualize_checkpoint.py`, `apply_cfm_belief.py` und
`test_ias_logo_pipeline.py` seit `38fa187a` unverändert (geprüft mit `git diff --stat 38fa187a HEAD`). Der Worktree-Diff
lässt sich deshalb ohne Konflikt übernehmen: `git -C <worktree> diff 38fa187a -- <Dateien>` als Patch, neue Dateien
kopieren. Danach die Worktree-Tests auf dem Branch laufen lassen; alte Checkpoints müssen bitgleich laden
(`test_legacy_sampler_regression.py`). Der Worktree selbst bleibt unverändert.

**Zeitliche Einschränkung (siehe `decisions.md`, W8-Präregistrierung Punkt 10):** Geteilte Dateien (Sampler,
`model_registry.py`) werden erst geändert, wenn keine RQ1/RQ2-Läufe mit gelernten Planern mehr fortgesetzt werden müssen.
Abhängigkeit, die das betrifft: `flow_matching_cond_particles_unet2.py` importiert `ParticleTokenizer`, `StartEmbedding`
und `generate_particle_trajectories` aus `flow_matching_cond_particles_start.py`, und dessen Worktree-Fassung hat die
Cache-Weiche im Sampler. Die Modellklassen lassen sich also additiv übernehmen. Das Sampling der W8-Kandidaten läuft
dagegen über die eigene gemeinsame Schnittstelle `w8/formulations.sample()` und nicht über den Produktionssampler.
`DiT`-Bausteine (`Attention`, `TimestepEmbedder`, `modulate`, `dit_kwargs`) sind auf dem Branch unverändert vorhanden.

## 1. Kandidaten

Jede Zeile ändert genau eine Achse gegenüber der Referenz ihrer Familie. Ausnahme: „System“-Zeilen, die als solche
gekennzeichnet sind. s/Update: FP32, effektiver Batch 256, Mikrobatch 64, RTX 2070 SUPER. Werte mit „gem.“ sind in P0c
gemessen, alle übrigen geschätzt und werden in W8.2 gemessen. Screening-Zeit = 13 320 Updates × s/Update.

### 1a. Backbones (Konditionierung: Partikel-Tokens wie heute; Formulierung: CFM; Rezept LM630)

| ID | Kandidat | Warum dabei | Param. | s/Update | Screening |
|---|---|---|---|---|---|
| BB0 | DiT-12 (Rezept dit630) = **aktuelle Baseline** | bestes eingefrorenes Modell (P1-200 0,105) | 40,0 M | 0,647 gem. | 2,4 h |
| BB1 | altes 1D-U-Net (old500/unet630-Konfiguration) | Thesis-Ursprung, MPD-Linie | 87,5 M | 1,298 gem. | 4,8 h |
| BB2 | unet2 (25→13→25, Transformer-Bottleneck) | modernes schmales U-Net gleicher Größe wie DiT-6 | 19,8 M | 0,315 gem. | 1,2 h |
| BB3 | DiT-6 | parametergleich zu unet2; P2 unentschieden | 20,4 M | 0,370 gem. | 1,4 h |
| BB4 | U-ViT (lange Skip-Verbindungen zwischen flachen und tiefen Blöcken, Bao et al. 2023) | Transformer mit U-Net-Induktionsbias | ~20 M | ~0,40 | ~1,5 h |
| BB5 | MM-DiT (Bahn- und Bedingungs-Tokens in einer Sequenz, getrennte Gewichte je Modalität, Esser et al. 2024) | SOTA-Konditionierung durch gemeinsame Attention | ~20 M | ~0,60 (281 Tokens) | ~2,2 h |
| BB6 | Perceiver-IO-artig (latente Tokens lesen die Partikel per Cross-Attention, Bahn-Tokens fragen die Latents ab) | entkoppelt Rechenaufwand von der Partikelzahl (3D, viele Partikel) | ~20 M | ~0,35 | ~1,3 h |
| BB7 | Residual-MLP auf den 50 geflachten Kontrollpunkten (Bedingung über einen attention-gepoolten Partikel-Vektor, kein GAP) | Prüfung mit einer einfachen Baseline: die Ausgabe hat nur ~50 Dimensionen | ~10 M | ~0,15 | ~0,6 h |
| BB8 | Mamba-artiges 1D-SSM (bidirektionaler selektiver Scan in reinem PyTorch) + Partikel-Cross-Attention | SSM-Familie | ~20 M | ~0,45 | ~1,7 h |

**SSM/Mamba unter Windows (Entscheidung):** Das offizielle `mamba-ssm` braucht CUDA-Kernel und Triton, die es
unter Windows nicht offiziell gibt. Bei nur L = 25 Tokens ist ein selektiver Scan als Python-Schleife über 25 Schritte
(oder als paralleler Scan über `cumsum` im Log-Raum) in reinem PyTorch billig. **Machbar, BB8 wird gebaut.** Abweichung
von Mamba: kein Hardware-Kernel, gleiche Mathematik (Eingangsabhängige Δ, B, C; diskretisiertes A). Wird so benannt.

### 1b. Bedingungs-Encoder (auf dem besten Backbone R aus 1a, siehe §4)

| ID | Kandidat | Warum dabei | Kosten |
|---|---|---|---|
| CE0 | Partikel-Tokens, RFF σ = 1 (heute) | Referenz = R | – |
| CE1 | Attention-Pooling-Encoder: 2 ISAB-Blöcke (Set Transformer, Lee et al. 2019) + PointNet-Segmentierungsmuster (globaler, **per Attention** gepoolter Kontext an jeden Token angehängt); nie GAP | Mengenkontext je Token (Befund K-Abschnitt, 01 §4.2) | ~1,4 h |
| CE2 | Spektral-Tokenizer (`flow_matching_cond_spectral_crossattn.py`): K = 16 × 16 Kosinus-Koeffizienten der Dichte (Neumann-Laplace-Basis = ergodische Fourier-Basis), Frequenz-Positionskodierung | Thesis-Konzept (CLAUDE.md), spricht die Sprache des Solvers | ~1,4 h |
| CE3 | Hybrid: niederfrequente Spektralkoeffizienten im adaLN-Vektor + Partikel-Cross-Attention | Befund K6 (globales Dichtemerkmal ohne GAP) | ~1,4 h |
| CE4 | Dichtebild-Encoder: 64 × 64-Gitter, Patch-Embedding 8 × 8 → 64 Tokens (ViT-Stil) | dichte Repräsentation statt Stichprobe (Befund K2: kleine Peaks werden verfehlt) | ~1,4 h |
| CE5 | Multi-Skalen-Partikel-RFF (σ ∈ {1, 4, 16}) | Befund K1 (σ = 1 zu glatt für schmale Peaks) | ~1,2 h |

### 1c. Generative Formulierung (auf R)

| ID | Kandidat | Warum dabei | Kosten |
|---|---|---|---|
| GF0 | CFM, Euler 16, CFG 2 (heute) | Referenz = R | – |
| GF1 | Diffusion mit v-Prädiktion, Kosinus-Plan, DDIM 16 Schritte, CFG 2; Hilfs-Loss auf x̂0 mit derselben Rampe | fairer Diffusion-Vergleich im selben Harness | ~1,2 h |
| GF2 | Shortcut-Modell (Frans et al., ICLR 2025): Schrittweite als Bedingung, Selbstkonsistenz-Ziel auf ¼ des Batches; Auswertung mit 1, 2, 4 und 16 Schritten | Few-Step-Familie. Shortcut statt MeanFlow, weil er ohne JVP auskommt (Speicher, Stabilität unter 8 GB) und auf CFM aufsetzt. MeanFlow und Consistency kommen in die Liste „warum nicht X“ | ~1,8 h |
| GF3 | Deterministische Regression (MSE auf Kontrollpunkten, gleiches Netz, kein Rauscheingang) | Prüft, ob ein generatives Modell nötig ist | ~1,0 h |
| GF4 | Multi-Hypothesen-Regression: K = 16 Köpfe, Winner-takes-all + 5 % Gewicht auf allen Köpfen (gegen tote Köpfe) | Pool von 16 ohne Sampling, gleiche Poolgröße wie N = 16 | ~1,1 h |
| GF5 | Selbstüberwacht im Harness (nur ergodischer Verlust, Start-Inpainting, gleiches R) | `selfsup`-Idee ohne Lehrer; das eingefrorene `selfsup` läuft zusätzlich als externe Referenz | ~1,5 h |

### 1d. Trainingsverbesserungen (auf R, Befunde aus 01 §3.3)

| ID | Änderung | Befund |
|---|---|---|
| TR1 (=B1) | Augmentierung ohne Clamping: Transformation nach dem Rauschen verwerfen und neu ziehen (max. 8 Versuche, dann zur Identität hin abschwächen); Akzeptanzrate je Formfamilie loggen | T1: 70 % der Bahnen geclampt |
| TR2 (=B2) | Hilfs-Loss nur auf Beispielen mit behaltener Bedingung | T3: Null-Zweig lernt Kompromiss |
| TR3a (=B3a) | Hilfs-Loss echt in fp32 | T4 |
| TR3b (=B3b) | TR3a + Bogenlängen-Gewichte im Hilfs-Loss | T5: Metrik-Mismatch |
| (TR4) | Top-k-Lehrerbahnen je Bedingung | **nicht möglich:** die DB speichert eine Bahn je Bedingung (T6). Kommt mit Begründung in die Liste „warum nicht X“ |

EMA läuft in jedem Lauf mit (kein eigener Kandidat).

### 1e. System-Kandidat (gekennzeichnet)
SYS1 = R + jeder Achsen-Gewinner aus 1b–1d, dessen gepaartes Verhältnis zu R auf Q (§3) ein Bootstrap-KI mit oberer
Grenze < 1 hat. Ein Screening-Lauf, als System gekennzeichnet. Entfällt, wenn es höchstens einen solchen Gewinner gibt.

## 2. Harness (W8.1)

- **Code:** `thesis_architecture/research_2026_12/w8/` mit `candidates.py` (Name → Backbone, Encoder,
  Formulierung), `backbones_extra.py` (BB4–BB8), `encoders.py` (CE1–CE5), `formulations.py` (gemeinsame
  Schnittstelle `loss(model, batch)` und `sample(model, cond, n, steps, cfg)` für GF0–GF5), `train_w8.py` (dünne
  Hülle um den übernommenen `MatchedTrainer`, Fingerprint über `research_2026_12/fingerprint.py`), `eval_w8.py`
  (Stufe-A-Harness wiederverwenden). Die bestehenden Modellklassen werden importiert, nicht kopiert.
- **Daten:** `ergodic_dataset_lm_nxi25.db` (md5 29f189da…, 7032 Zeilen), Split `train` (6816 Bahnen, 2272 Dichten),
  256 Partikel uniform auf dem Träger, 25 Kopien je Bahn und Epoche (= 666 Updates je Epoche, wie P1/P2). LM-`val`
  dient nur zur Verlustüberwachung, nie zur Auswahl. **Leckage-Test:** Keine Trainingsdichte darf eine VAL- oder
  CONF25-Dichte sein (Hellinger auf 64 × 64 < 10⁻³ ⇒ Fehler). CONF25 ist schon geprüft (H > 0,1); für VAL wird es neu
  geprüft und das Ergebnis berichtet.
- **Rezept (alle Kandidaten gleich):** LM630 (λ_erg = 630 mit t²-Rampe, Sinkhorn blur 0,05), Start-Inpainting,
  CFG-Dropout 0,1, Augmentierung wie heute (außer TR1), AdamW lr 1e-4, Kosinus-Horizont 119 880 Updates (auch im
  Screening, damit das Screening der Anfang des vollen Laufs ist), effektiver Batch 256 als 4 × 64 akkumuliert, FP32,
  Gradienten-Clipping wie heute, EMA 0,999 und 0,9999 (beide gespeichert; Rohgewichte primär im Screening).
  GF1–GF5 übernehmen alles, was für ihre Formulierung definiert ist; Abweichungen stehen in `candidates.py`.
- **Seeds und Resume:** Screening Seed 42 (wie P1/P2), volle Läufe 42/43/44. Der volle Lauf mit Seed 42 setzt den
  Screening-Lauf fort (gleicher Fingerprint, gleiche Kosinus-Planung); das spart 13 320 Updates je Kandidat.
- **Logs je Lauf:** Parameter, s/Update (Median und p90, nach Aufwärmen), Wanduhrzeit, Spitzenspeicher nach
  Aufwärmen, warme GPU-Inferenz in ms (16 Kandidaten, gemessen mit `torch.cuda.synchronize`), Verlustanteile CFM/Erg,
  Anteil geclippter Updates.
- **Snapshots:** 1998, 3996, 6660, 9990, 11 655, 13 320 (Screening); danach alle 13 320 bis 119 880.
- **Tests (vor jedem Training):** (1) Akkumulation 4 × 64 = ein Batch 256 (Gradienten bis auf Gleitkomma-Reihenfolge
  gleich, ohne Dropout); (2) gleiche Seeds ⇒ gleiche Verluste in zwei Läufen; (3) Resume nach Abbruch = ununterbrochener
  Lauf; (4) Auswertung eines winzigen Checkpoints; (5) 50-Update-Smoke je Basis-Backbone; (6) Leckage-Test;
  (7) Zero-Init-Prüfung neuer Attention-Ausgänge (adaLN-Zero), kein GAP (Grep-Test auf `mean(dim=` über Tokens).
- **Parallel-Messung:** Zwei kleine Läufe (unet2) gleichzeitig gegen nacheinander. Bringt der Gesamtdurchsatz mindestens
  das 1,3-Fache, laufen Seeds kleiner Modelle paarweise. Das Ergebnis wird in `decisions.md` protokolliert. Sonst gilt:
  ein GPU-Job zur Zeit.

## 3. Auswertung und primäre Screening-Metrik

- **Formen:** Screening auf den 25 VAL-Formen, gleiche Starts, Partikel und Anfangsrauschen für alle Kandidaten
  (Stufe-A-Paarung). A und greek_upper_0 sind dieselbe Dichte und bilden einen Cluster (24 unabhängige Einheiten,
  wie P1). Bestätigung auf CONF25 (25 Einheiten).
- **Primäre Screening-Metrik Q (eine einzige):** Für jede Form wird aus 16 Kandidaten der mit dem kleinsten E_arclen
  ausgewählt und mit 200 Iterationen Adam verfeinert (β = 100, Bogenlängen-Gewichte; P1-200 nach Stufe A). Q ist der
  Median über die Formen des geometrischen Mittels von E_arclen über die Snapshots 9990, 11 655 und 13 320.
  Begründung: (a) In P2 springt ein einzelner Snapshot um bis zu 25 % (DiT-6: 0,110 → 0,138 zwischen 9990 und 13 320);
  das Mittel über drei späte Snapshots dämpft das. (b) Die Auswahl nach E_arclen war in Kontrolle 1 gepaart besser
  (×0,82–0,96) und entspricht der Einsatzregel. (c) Die RQ2-Endpunkte sind E_arclen-basiert.
- **Sekundär (immer berichtet, nie zur Auswahl):** dasselbe mit Auswahl nach E_param; E_param nach Verfeinerung in
  Parameterzeit; roh (ausgewählter Kandidat und Median aller 16); P1-25; Best-of-M nach Verfeinerung (M = 1, 4, 16);
  Diversität (mittlerer paarweiser RMS-Abstand der Kurven); Startfehler; Glattheit nach P12 (Beschleunigung und Ruck
  RMS in Parameterzeit und bei konstanter Geschwindigkeit, Krümmung p95, Randpunkte); Inferenz-ms; Q nach Formfamilie.
- **Wegen der offenen Metrikfrage** (E_param oder E_arclen, Entscheidung des Nutzers) wird die Auswahl aus §4 zusätzlich
  mit Q_param (Auswahl und Verfeinerung in Parameterzeit, Metrik E_param) nachgerechnet. Weicht die Menge ab, steht das
  im Bericht; ausgewählt wird nach Q.
- **Lernkurven:** Alle Snapshots mit reduziertem Protokoll (roh + P1-25, 16 Kandidaten), die drei späten zusätzlich mit
  dem vollen Protokoll. Achsen: Updates und Wanduhrzeit.

## 4. Ablauf und Auswahlregel

1. **Backbone-Screening** (BB0–BB8, 13 320 Updates, Seed 42). Der übernommene P2-Stand dient nur als
   Reproduzierbarkeitsprüfung: Weicht BB2 nach 13 320 Updates um mehr als 20 % von P1-200 = 0,104 ab, wird die Ursache
   geklärt, bevor es weitergeht.
2. **Referenz-Backbone R** = Backbone mit dem kleinsten Q. Liegen mehrere innerhalb von 5 %, entscheidet die warme
   Inferenzzeit. R wird in `decisions.md` eingefroren.
3. **Achsen-Screening** 1b–1d auf R, danach gegebenenfalls SYS1.
4. **Auswahl für volle Budgets:** BB0 (aktuelle Baseline, Rezept dit630) ist immer dabei. Dazu kommen die drei Kandidaten
   mit dem kleinsten Q (außer BB0, aus allen Familien). Als vierter kommt höchstens ein weiterer dazu, wenn zwei
   Bedingungen gelten: Er stammt aus einer Familie, die unter den drei noch fehlt, und sein gepaartes Verhältnis zum
   Drittplatzierten hat ein KI, das 1 enthält. Gleichstand (< 5 %) wird über die Inferenzzeit entschieden. Ergebnis
   in `decisions.md` einfrieren, bevor ein voller Lauf startet.
5. **Volle Budgets:** 119 880 Updates, Seeds 42/43/44, Auswertung auf VAL mit allen Metriken aus §3.
6. **Bestätigung CONF25 (Familie F8, Holm):** Primär testet jeder der k ≤ 4 Nicht-Baseline-Kandidaten Q_conf gegen BB0
   im Harness: je Form Mittel über die Seeds, Wilcoxon über 25 Formen, Cluster-Bootstrap-KI, Holm über k. Sekundär,
   außerhalb von Holm: gegen die eingefrorenen Checkpoints dit630, old500 und selfsup. Rezept und Datenhygiene
   unterscheiden sich dort, deshalb nur deskriptiv.
7. **Downstream:** Schlägt ein Kandidat auf CONF25 die eingefrorenen Modelle (Q_conf, KI < 1 gegen dit630), läuft er in
   den Kernzellen von E1.1 (VAL, 3 Seeds, RBF und AK; nur die gelernte Methode) und E2.1/E2.2 (Adam/TSVEC/Sun,
   N = 16). Der Effekt wird mit denselben Endpunkten wie RQ1/RQ2 berichtet.

## 5. Hypothesen (vorab, je Familie)

- **H-BB:** Kein Backbone ist im Screening um mehr als 10 % besser als BB0. BB2/BB3/BB4 liegen innerhalb von ±10 % von
  BB0 bei halber Inferenzzeit. BB7 ist um mehr als 20 % schlechter: Die Bedingung braucht Token-Attention, nicht die
  Ausgabe-Dimension. BB1 ist nicht besser, aber mindestens 2× langsamer.
- **H-CE:** CE1 und CE5 verbessern Q auf den Buchstaben/Glyphen um mindestens 10 % (schmale Peaks). CE2 ist insgesamt
  gleichauf (±10 %), auf Glyphen aber schlechter (K = 16 schneidet scharfe Kanten ab). CE4 ist gleichauf.
- **H-GF:** GF1 ≈ GF0 (±10 %). GF2 ist roh mit 1–2 Schritten schlechter, nach P1-200 innerhalb von 15 % von GF0. GF3 ist
  roh bei N = 1 konkurrenzfähig, Best-of-16 aber klar schlechter (Diversität ≈ 0). GF4 erhält die Diversität. GF5 ist
  roh bei E_arclen gut, hat aber einen größeren Startfehler und ist nach Verfeinerung nicht besser.
- **H-TR:** TR1 verbessert Q um mindestens 5 %. TR2 ist neutral. TR3b senkt roh E_arclen und erhöht roh E_param.
Alle Screening-Aussagen sind explorativ (ein Seed). Kausal zählen nur die vollen Budgets mit drei Seeds und F8.

## 6. Kriterien „warum nicht X“ (vorab)

Eine SOTA-Familie aus `03_related_work.md` wird nicht trainiert, wenn mindestens eins gilt, und die Begründung wird
konkret genannt: (a) nicht in reinem PyTorch unter Windows mit ≤ 1 Tag Aufwand baubar; (b) für ein Problem gebaut, das
hier fehlt (z. B. latente Autoencoder für hochdimensionale Bilder, bei 50 Ausgabedimensionen); (c) durch einen
trainierten Kandidaten abgedeckt (Zuordnung nennen, z. B. MeanFlow/Consistency → GF2); (d) braucht Daten, die es nicht
gibt (Top-k-Lehrer, Hindernis-Trainingsbahnen); (e) ändert die Aufgabe (Riemannsches FM auf SE(3) gehört zu 3D, nicht
zu dieser 2D-Studie). Vorläufige Kandidaten für die Liste: MeanFlow, Consistency-Modelle, Rectified-Flow-Reflow,
latente Diffusion, E(2)-äquivariante Netze (das Quadrat-Gebiet hat nur D4-Symmetrie, die Augmentierung deckt sie ab),
vortrainierte Robotik-Backbones (π0, RDT-1B), Riemannsches FM, GNN-Encoder.

## 7. Rechenbedarf und Kalender

| Block | Rechnung | GPU-h |
|---|---|---|
| Backbone-Screening BB0–BB8 | Summe der Spalte in 1a | ≈ 17 |
| Achsen-Screening 1b–1d (14 Läufe) + SYS1 | ≈ 1,0–1,8 h je Lauf | ≈ 21 |
| Screening-Auswertung (≈ 24 Läufe × 6 Snapshots, reduziert + 3 voll) | ≈ 20 min je Lauf (in W8.1 messen) | ≈ 8 |
| **Screening gesamt** | | **≈ 46** (Auftrag schätzte 25–30; nach [U-1] wird verlängert, nicht gekürzt) |
| Volle Budgets: BB0 (21,5 h/Seed) + 3 Kandidaten (~12 h/Seed), 3 Seeds, abzüglich 13 320 Updates je Seed-42-Lauf | (21,5 + 3 × 12) × 3 − 4 × 1,5 | ≈ 167 |
| Auswertung volle Läufe VAL + CONF25 | | ≈ 6 |
| Downstream E1.1/E2-Zellen | | ≈ 6 |
| **W8 gesamt** | | **≈ 225** |

Das alte U-Net (BB1) braucht 43 h je Seed bei vollem Budget. Kommt es in die Auswahl, läuft es lokal. Sonst wird
sein volles Training als sbatch-Option für den Cluster vorbereitet und nicht lokal ausgeführt (Abschlussbericht,
„needs your action“). Gleiches gilt für alle vollen Läufe als Cluster-Option (Skripte lokal mit `--help` und
Trockenlauf getestet, nie abgeschickt).

**Kalender (verschränkt mit Plan §6):** 20.–21.12. W8.1 Übernahme + Harness + Review (CPU, solange E1.1/E2 laufen) ·
22.–23.12. W8.2 Kandidaten + Review · ab Ende E2.7-Bestätigung (≈ 23.12.) Backbone-Screening, abwechselnd mit E1.6/E1.4 ·
≈ 26.12. R einfrieren, Achsen-Screening · ≈ 28.12. Auswahl einfrieren · 29.12.–09.01. volle Budgets (≈ 7 Tage GPU,
abwechselnd mit RQ1-Sensitivität; zwei kleine Läufe parallel, falls gemessen schneller) · 10.–12.01. CONF25 +
Downstream · 13.–16.01. `07_architecture_study.md`, Result-Review, Synthese. Das Programmende verschiebt sich damit auf
≈ 16.01.2027 (nach [U-1] zulässig). Der Kalender in `02_research_plan.md` §6 wird entsprechend fortgeschrieben.

## 8. Risiken

- **Ein Seed im Screening:** Rangfolgen innerhalb von ~15 % sind nicht auflösbar (P2). Die Auswahlregel nimmt deshalb
  drei bis vier Kandidaten mit und wertet erst bei drei Seeds kausal.
- **Kandidaten-spezifische Hyperparameter:** Alle bekommen dasselbe Rezept (lr 1e-4). Ein Kandidat kann daran
  scheitern, ohne an sich schlecht zu sein. Abhilfe: Divergiert ein Lauf oder liegt er nach 3996 Updates um mehr als
  50 % hinter R, läuft einmalig lr 3e-5 als protokollierter Rettungsversuch. Er wird als solcher markiert.
- **VAL ist Entwicklungsmenge:** Gewählt wird auf VAL, Aussagen zählen erst auf CONF25 (P8 aus §3a.7).
