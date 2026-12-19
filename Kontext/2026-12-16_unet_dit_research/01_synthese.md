# U-Net und DiT auf dem Prüfstand — gemeinsame Forschungsanalyse (Claude Code, Antigravity, Codex)

**Stand:** 2026-12-17, Version 3 (nach Antigravity-Stellungnahme, Antigravity-Review R1 und Codex-Review R1; Stufe-A-Protokoll vorab festgelegt)
**Grundlage:**
- Track A, Literatur (Antigravity): `peer_outputs/A_antigravity_literature.md`
- Track B, Code-Audit (Codex): `peer_outputs/B_codex_code_audit.md`
- Track C, eigene Messungen und Recherche (Claude Code): `C_claude_notes.md`
- vorhandene Ergebnisse: Deep-Dive vom 15.12. (`Kontext/2026-12-15_collab_docs/analysis_2026-12-15_learning_models_deep_dive.md`), Phase 0–2 (`Kontext/2026-12-16_analyse_letzte_24h.md`)

**Kennzeichnung:**
- **[gemessen]** = von uns am Code oder an den Daten nachgerechnet.
- **[Lit.]** = in einer Primärquelle belegt.
- **[Peer, unverifiziert]** = von einem Peer berichtet, von Claude nicht gegengeprüft.
- **[These]** = unsere Extrapolation.

---

## 0. Kurzfassung

1. **Forschungsentscheidung: die Architekturfrage „U-Net oder DiT“ wird nachrangig behandelt.** Das ist eine Priorisierung, kein Befund: Welchen Anteil Backbone, Daten und Zielfunktion an der Qualität haben, bleibt bis zu kontrollierten Ablationen (B4 gegen B0) offen. Gründe für die Priorisierung:
   - Unser DiT folgt schon fast genau dem Rezept, das 2024–2026 für Robotik-DiTs üblich ist: DiT-S, adaLN-Zero für t und Start, PixArt-Cross-Attention mit Null-Initialisierung [Lit.: Peebles & Xie 2023; Chen et al. 2024; Dasari et al. 2024].
   - Das U-Net ist nicht „schlechter, weil U-Net“. Für kleine Daten gilt die U-Net-Familie als robuster [Lit.: Chi et al. 2023].
   - Unser U-Net ist aber falsch dimensioniert: 60 % der Parameter (52,5 M) arbeiten auf nur 7 Tokens, mit dem herunterrechnenden enc3 sind es 75 % (65,5 M) [gemessen]. Außerdem ist seine Zeit schwächer kodiert als beim DiT.
   - Der heutige Vergleich `unet630` gegen `dit630` vergleicht deshalb ganze Systeme, keine Backbones.
2. **Die größten Schwächen liegen in Daten, Zielfunktion und Sampler, nicht im Backbone.**
   - Die Augmentierung verzerrt 70 % der Zielbahnen durch Clamping [gemessen].
   - Der Hilfs-Loss misst Abdeckung gleichmäßig im Spline-Parameter, evaluiert wird mit Bogenlängengewicht.
   - Der Hilfs-Loss trainiert auch den CFG-Null-Zweig mit zielspezifischer Abdeckung [Codex, am Code bestätigt].
   - Die Spline-Darstellung im Loss läuft trotz anderslautendem Kommentar in bf16 [gemessen].
   - Partikel-Positionen sind sehr niederfrequent kodiert [gemessen].
   - Pro Bedingung gibt es nur eine Zielbahn, obwohl der Teacher im Mittel 32 zulässige Kandidaten hatte [gemessen].
3. **Erst ohne Nachtrainieren testen.**
   - Mehrere Verbesserungen kommen ohne Retraining aus: Caching der Konditionierung, Heun/Midpoint bei gleicher Anzahl Netzauswertungen, Interval-CFG und eine Gewichtsreihe für CFG, Hindernisführung auf x1_hat mit korrekt gesetztem Start.
   - Sie lassen sich lokal in Stunden prüfen. Sie sollten jedem neuen Training vorausgehen.
4. **Wenn ein Neutraining, dann genau eines, mit wenigen sauber getrennten Änderungen.** Kandidaten sind:
   - Augmentierung ohne Clamping,
   - Bogenlängen-Gewichte im Hilfs-Loss,
   - Hilfs-Loss nur auf nicht verworfenen Beispielen,
   - EMA, die ohnehin mitläuft.

   Für einen fairen Architekturvergleich kommt ein **schmales U-Net (`D4 = 2D`, 38,2 M)** gegen den DiT (40,0 M) dazu [Codex, Parameter nachgezählt].
5. **Überbewertet für dieses Setting:**
   - Minibatch-OT-Kopplung: Im konditionalen Fall ist die naive Variante falsch [Lit.: Cheng & Schwing 2025].
   - MeanFlow, Shortcut-Modelle und Reflow lösen das falsche Problem. Der Generator braucht schon jetzt nur einen Bruchteil der Solver-Zeit.
   - Große Punktwolken-Encoder: Kompakte Encoder gewinnen bei kleinen Daten [Lit.: Ze et al. 2024].
   - x-Prädiktion à la JiT: Der Ausgang hat nur 50 Dimensionen.
6. **Einordnung in die Forschung:**
   - Alle gefundenen Ergodik-Arbeiten mit Flow Matching rechnen pro Zieldichte (Sun et al. 2025, Aghazadeh et al. 2026) oder optimieren zur Laufzeit (SVES, TSVEC).
   - Ein über Dichten amortisierter, dichte-konditionierter Warm-Start-Generator ist, soweit wir finden konnten, eine echte Lücke.

---

## 1. Was die alte Analyse (15.12.) richtig und falsch hatte

| Behauptung im Deep-Dive | Urteil heute | Beleg |
|---|---|---|
| Inpaint-Überschreib-Bug in start.py:467 | **veraltet, behoben**; `inpaint = start_b is not None and (inpaint_start or model.start_inpaint)` | Codex, Claude |
| U-Net-Zeiteinbettung „kaputt“ | **kein Bug, schwache Bandbreite**: nur 15/192 Frequenzen drehen über t ∈ [0,1] um mehr als 0,5 rad, 64 % der Kanäle ändern sich um weniger als 0,01. Der Sinus der höchsten Frequenz ist aber injektiv, t bleibt lernbar. DiT (1000·t): 106/128 aktive Frequenzen. Antigravity nennt es weiterhin „Bug“; wir übernehmen das nicht | Claude, Codex [gemessen] |
| „~65 M Parameter im Bottleneck“ | Bottleneck im engen Sinn (bot1, bot2, self_attn, bot_cross_attn) 52,5 M = 60 %, mit enc3 (13→7) 65,5 M = 75 %; dec1 (9,4 M) läuft nach dem Upsampling schon auf 13 Tokens | Codex, Claude |
| „`D4 = 2D` → ~30 M“ | **38,2 M** (also ≈ DiT mit 40,0 M — ideal für einen fairen Vergleich) | Codex |
| UNROLL-s8 = 8 Euler-Schritte im Training, deshalb gescheitert | **falsch**: das Unroll rollt 8 Schritte des *nachgelagerten Refiners* auf x1_hat ab (`ergodic_metric.py`, `unrolled_error` → `SolverUnroll.unroll_loss`). Antigravity wiederholt die falsche Deutung. Das Scheitern ist damit offen (Metrikkonflikt, Gewicht, Solver-Mismatch), kein Argument gegen Few-Step-Verfahren | Codex, von Claude im Code bestätigt |
| Interval-CFG spart ~40 % FLOPs | **≈ 20 %** bei Intervall [0,15; 0,75] (1,6 N statt 2 N Zweigauswertungen) und nur, wenn der Null-Zweig außerhalb wirklich entfällt | Codex |
| „8 Heun-Schritte statt 16 Euler = 2× schneller“ | **falsch**: gleiche Netzauswertungen; RK2 bringt höhere Ordnung bei gleichem Budget, keinen automatischen Speedup | Codex (Antigravity weist selbst darauf hin) |
| Minibatch-OT-CFM als „15-LOC-Upgrade“ | **für konditionales Training falsch** ohne bedingungsbewahrende Kopplung (C2OT); bei uns hat jedes Batch-Element eine eigene (augmentierte) Bedingung → No-op oder schädlich | alle drei; Lit. Cheng & Schwing, arXiv 2503.10636 |
| Bogenlängen-Gewichtung „6-Zeilen-Fix“ | Grundformel trivial, aber Quadratur an den Enden, degenerierte Längen und Gradienten durch die Gewichte müssen getestet werden; ändert die physikalische Bedeutung (Verweildauer vs. konstante Geschwindigkeit) | Codex |
| KV-Caching „100 % identisch“ | identisch bis auf Gleitkomma-Reihenfolge; nur gültig, wenn alle Kandidaten dieselbe Partikelwolke haben | Codex |
| Hindernis-Abstoßung auf verrauschtem x | **bestätigt** (start.py:494) | alle |
| U-Net-Cross-Attention nicht null-initialisiert | **bestätigt** (start.py:134–155), ebenso FlowHead | alle |
| ErgLoss mit uniformen Parametergewichten | **bestätigt** (ergodic_metric.py:72 `trajectory_coeffs`, :111 `sinkhorn_error`) | alle |
| Partikel-Tokenizer punktweise, µ = 1 von 193 Kanälen | bestätigt; ob µ wirklich „untergeht“, ist **nicht** aus der Kanalzahl ableitbar → µ-Interventionstest (Abschnitt 5, A1) | Codex |

---

## 2. Stärken der aktuellen Implementierung (bewusst festhalten)

- **DiT-Rezept entspricht dem Stand 2024–2026.**
  - adaLN-Zero für globale Größen (t, Start) und Cross-Attention für die Partikelmenge, mit null-initialisierter Ausgangsprojektion. Das ist genau die Kombination aus PixArt-α und RDT-1B.
  - Nach Dasari et al. (2024) ist adaLN-Zero der Schlüssel zu stabilem Training von Transformer-Policies.
  - Kein Global Average Pooling: Die Partikel bleiben als Tokens erhalten.
- **Start-Behandlung ist doppelt abgesichert.**
  - Der Start fließt über FiLM bzw. adaLN ein, und Kontrollpunkt 0 wird in Training und Sampling hart gehalten (Inpainting).
  - Das Netz wird auf genau dieser Mannigfaltigkeit trainiert. Das ist sauberer als nachträgliches Ersetzen à la RePaint.
  - Der Loss schließt Punkt 0 aus. x1_hat setzt den Start vor dem ErgLoss korrekt zurück [Codex].
- **B-Spline-Kontrollpunkte als Ausgaberaum.**
  - Glattheit ist eingebaut. ABPolicy (Yang et al. 2026, arXiv 2602.23901) bestätigt Flow Matching direkt im Kontrollpunktraum als tragfähig.
  - Der `Conv1d(k=3)`-Eingang koppelt c0 und c1, also die Anfangstangente.
- **Bidirektionale Attention** passt zur globalen Natur von Ergodik. Kausale Masken wären falsch.
- **t²-Rampe auf dem Hilfs-Loss.**
  - Sie ist theoretisch gut begründet. Bei kleinem t ist x1_hat ≈ E[x1 | x_t] ein Mittel über Moden und selbst keine gültige Bahn.
  - Ein nichtlinearer Task-Loss dort würde den Bayes-optimalen Fluss bestrafen. Das ist der dokumentierte Fehlermodus physikinformierter Diffusionsmodelle [Antigravity; Lit. Bastek et al., arXiv 2403.14404].
- **Evaluation.** Die gepaarten Tests mit Holm-Korrektur, mehreren Solvern und gleicher Fahrstrecke sind stärker als in den meisten Warm-Start-Papern.

---

## 3. Schwächen und Befunde, nach Bereich

### 3.1 Architektur

| # | Befund | Evidenz | Wirkung (geschätzt) |
|---|---|---|---|
| A1 | U-Net-Kapazität auf 7 Tokens: bot1/bot2 je 15,4 M, bot_cross 12,4 M, self_attn 9,4 M (zusammen 60 %), dazu enc3 13,0 M beim Herunterrechnen 13→7 (zusammen 75 %) | [gemessen] | hoch für Effizienz und Fairness; Qualität offen |
| A2 | U-Net-Bottleneck projiziert alle 256 Partikel auf 1536 Kanäle: ~1,96 G MACs pro Probe und Forward allein für K/V; mehr als die K/V-Arbeit aller 12 DiT-Blöcke zusammen (0,9 G) | Codex [gerechnet] | **Hypothese:** trägt zum 2×-Laufzeitunterschied bei; der tatsächliche Zeitanteil hängt von GPU-Auslastung und Speicherzugriffen ab und wird in A3 gemessen |
| A3 | U-Net: Zeit ungeskaliert (s. o.), Cross-Attention und FlowHead nicht null-initialisiert, SiLU *nach* der Residual-Addition (kein Identitätspfad), GroupNorm(8) mischt Positionen | Codex, Claude | mittel; Konfundierung beim Vergleich |
| A4 | U-Net-Upsampling `F.interpolate(align_corners=False)` 7→13→25 ist gegen das Stride-2-Raster um bis zu 0,23 Grobpositionen verschoben; `align_corners=True` würde ungerade Raster exakt treffen | Codex [gerechnet] | niedrig–mittel, nur mit Retraining testbar |
| A5 | DiT: Cross-Attention nicht über adaLN gegatet, kein QK-Norm, feste sin-cos-Position (für feste nxi = 25 ausreichend) | Codex, Antigravity | niedrig; QK-Norm ist billige Absicherung gegen Logit-Wachstum unter dem großen Hilfs-Loss [Lit.: SD3, RDT-1B] |
| A6 | Beide Modelle sind für 2.272 Dichten groß. Antigravity vermutet, dass ein DiT mit 6–8 Blöcken gleich gut generalisiert | [These] | offen; nur mit Training testbar |

### 3.2 Konditionierung

| # | Befund | Evidenz | Wirkung |
|---|---|---|---|
| K1 | Fourier-Merkmale der Partikel mit σ = 1: im Mittel 0,8 Perioden pro Achse, < 0,3 % der Kanäle > 3 Perioden; Ähnlichkeit zweier Punkte im Abstand 0,05 noch 0,95. Der Start dagegen nutzt Frequenzen bis 64 Perioden | Codex, Claude [gemessen]; Lit. Tancik et al. 2020 | mittel–hoch für schmale Peaks (Buchstaben, entdeckte Belief-Peaks). Multi-Skalen-RFF (σ ∈ {1, 4, 16}) ist billig |
| K2 | Uniforme Partikel über dem Träger, mit Zurücklegen: ein Peak mit 0,5 % der Trägerfläche wird mit 28 % Wahrscheinlichkeit von keinem der 256 Partikel getroffen, bei 1 % mit 7,6 % | Codex [gerechnet] | hoch bei breiten Belief-Karten (Active Sensing), niedrig bei kompakten Formen |
| K3 | 50/50-Mischung aus uniform und dichteproportional (Deep-Dive, Antigravity) braucht **Importance-Gewichte p/q**; weder `weighted_target` noch der `density`-Zweig korrigieren das → sonst verzerrtes Ziel | Codex | Korrektur des alten Vorschlags |
| K4 | Ob µ wirkt, ist ungeklärt → Interventionstest (µ konstant setzen, µ permutieren) an den fertigen Checkpoints | Codex | billiger, aussagekräftiger Test |
| K5 | Dichten werden auf Maximum 1 normiert: globale Masse und Trägerfläche fehlen als globale Merkmale. Für Coverage gewollt, für Active Sensing (absolute Restunsicherheit) evtl. nicht | Codex | niedrig; nur Diskussion |
| K6 | Globales Dichte-Merkmal fehlt: niedrigfrequente Spektralkoeffizienten oder Momente zusätzlich in den adaLN-Vektor c (hybrid, ohne GAP) | Antigravity [These] | mittel; Retraining |
| K7 | Optional: additiver Bias β·log(µ + ε) in den Cross-Attention-Logits (maßgewichtete Attention) | Antigravity; Literaturbeleg schwach (zitierte Quelle unverifiziert) | als Ablation interessant, nicht priorisiert |
| K8 | CFG-Null-Zweig ersetzt nur die Partikel; der Start bleibt erhalten. Das ist richtig (Start ist hart), sollte aber in der Arbeit so benannt werden: CFG verstärkt **nur** die Dichteinformation | alle | Dokumentation |

### 3.3 Training und Daten

| # | Befund | Evidenz | Wirkung |
|---|---|---|---|
| T1 | **Clamping nach der Augmentierung:** auf der LM-DB haben **70,1 % der augmentierten Bahnen ≥ 1 geclampten Kontrollpunkt, 13,2 % aller Punkte** werden geclampt (Codex' synthetische Schätzung: 72 % / 13,2 %, unabhängig bestätigt). Die Zielbahn wird nicht-rigide verzerrt und ist kein Solver-Optimum mehr; Partikel häufen sich am Rand | Claude [gemessen], Codex | **hoch**, vermutlich der größte unbemerkte Datenfehler. Abhilfe: Transformationen verwerfen oder neu ziehen, die den Rand verletzen |
| T2 | Gaußsches Rauschen (σ = 0,015) auf **alle** Kontrollpunkte inklusive Start; erste Differenzen bekommen σ ≈ 0,021 | Codex | niedrig–mittel; Ablation `noise_std = 0` |
| T3 | **Der Hilfs-Loss trainiert den CFG-Null-Zweig:** Beispiele mit verworfener Konditionierung (p_drop = 0,1) bekommen trotzdem den ErgLoss gegen *ihre* Partikel (start.py:372–380). Der Null-Zweig lernt so einen Kompromiss, den er gar nicht kennen kann, und CFG mit w = 2 extrapoliert davon weg | Codex, von Claude im Code bestätigt | unbekannt, potenziell mittel; Fix: ErgLoss nur auf behaltenen Beispielen |
| T4 | **bf16 im Hilfs-Loss:** `render` ruft `cps.float()`, aber `einsum` läuft unter dem Autocast trotzdem in bf16 (gemessen: Ausgabe bf16, Koordinatenfehler bis 2,4·10⁻³). Sinkhorn mit bf16-Kurve gegenüber fp32: relativer Wertfehler Median 1,7 %, max. 7,7 %; Gradienten-Kosinus Median 0,98, min. 0,96 | Codex (Hinweis), Claude [gemessen] | niedrig–mittel (Rauschen im Hilfsgradienten); Fix: `torch.autocast(enabled=False)` um Render + Sinkhorn |
| T5 | Metrik-Mismatch: ErgLoss gleichmäßig im Spline-Parameter, Evaluation mit Bogenlängengewicht; die Rangkorrelation innerhalb einer Form ist nur ρ = 0,16–0,33 (Phase 1.1), bei `selfsup` 3,4× Inflation | Deep-Dive/Phase 1 [vorhandene Ergebnisse]; Code bestätigt | **hoch** für die Interpretation; Fix nur mit Retraining; Risiko: alte Metrik verschlechtert sich |
| T6 | **Eine Zielbahn pro (Dichte, Start)**; 6.816 Bahnen / 2.272 Dichten; der Teacher hatte im Mittel **32 zulässige Kandidaten (1–90)**, gespeichert wird einer | Claude [gemessen] | grundlegend: das CFM lernt eine fast deterministische Abbildung; „Diversität“ ist Nebenprodukt. Für Warm-Starts mit mehreren Kandidaten (Best-of-M) wäre eine Top-k-Speicherung die direkte Abhilfe (Neugenerierung nötig) |
| T7 | Kein EMA; t ~ U[0,1]; unabhängige Kopplung | alle | EMA kostet fast nichts und läuft im selben Training mit (Rohgewichte und EMA aus einem Lauf vergleichen). Logit-Normal-t ändert das Gewicht des t²-gerampten Hilfs-Loss → nur getrennt testen |
| T8 | λ_erg = 630: der Faktor auf den Geschwindigkeitsgradienten ist 630·t²(1−t), maximal ≈ 93 bei t = 2/3. Ob das „zu viel“ ist, lässt sich ohne Messung der Gradientennormen (CFM vs. Erg, je t-Bin, Anteil geclippter Updates) nicht sagen | Codex | Diagnose vor Urteil |
| T9 | Reproduzierbarkeit: kein Seed-Argument, keine quantitative Validierungsschleife, unvollständige Konfiguration im Checkpoint (Metrik, Blur), Resume überspringt den Rest der abgebrochenen Epoche, keine Prüfung, ob Dichten zwischen Train und Val überlappen, Dichte-Gitter pro Zeile dupliziert | Codex | für die Arbeit relevant (Methodenkapitel); niedriger Aufwand |
| T10 | `--backbone dit` mit Standard-`D = 256` und 6 Köpfen schlägt fehl (256 % 6 ≠ 0); Produktion (D = 384) nicht betroffen | Codex | trivial |

### 3.4 Sampler und Inferenz

| # | Befund | Evidenz | Wirkung |
|---|---|---|---|
| S1 | Partikel-Tokens und K/V werden bei jedem Schritt, jedem Kandidaten und für beide CFG-Zweige neu berechnet; der Null-Zweig besteht aus 256 identischen Tokens (= ein Token) | alle | **hoch** für Laufzeit, besonders beim U-Net (A2) und in 3D; ohne Retraining |
| S2 | Nur Euler, linearer t-Raster ohne Auswertung bei t = 1 | alle | Heun/Midpoint bei **gleicher** Zahl Netzauswertungen vergleichen (Budgets 4/8/16/32) |
| S3 | CFG mit w = 2 über den ganzen Pfad. Robotik-Policies nutzen oft gar kein CFG; für Warm-Starts kann w = 2 die Kandidaten-Diversität unnötig verengen | Antigravity [These]; Lit. Kynkäänniemi 2024 | Gewichtsreihe 1 / 1,5 / 2 und Interval-CFG; billig |
| S4 | Hindernis-Abstoßung auf x statt auf x1_hat; bei wenigen Schritten wird die quadratische Rampe gar nicht voll erreicht (Maximum 0,08 bei 2, 0,41 bei 4, 0,68 bei 8, 0,83 bei 16 Schritten) | Codex [gerechnet] | Hindernisleistung bei Few-Step fällt *auch* wegen schwächerer Führung, nicht nur wegen der Integration |
| S5 | Die allgemeine Führung (`guide`) setzt den Start in x1_hat nicht zurück, und die RMS-Normierung schließt den fixierten Punkt mit ein | Codex | kleiner Korrektheitsfehler, ohne Retraining |
| S6 | Polieren aus dem Hindernis läuft *vor* dem finalen harten Setzen des Starts und verschiebt auch Kontrollpunkt 0 (`obstacles.py`: `cps = cps - g` auf allen Punkten, ebenso `_break_symmetry`); start.py:529 setzt ihn danach zurück → der erste Segmentabschnitt kann wieder kollidieren | Codex, im Code bestätigt (Antigravity, Claude) | Korrektheitsfehler bei Hindernissen; Fix: Punkt 0 beim Polieren festhalten (A4) |
| S7 | Sampler-Standard `nxi = 20` (Produktion 25), keine Prüfung von Steps und Batchgrößen | Codex | trivial |
| S8 | Konkave Fallen (`u_trap`): keine lokale Führung kann die Homotopieklasse wechseln; nötig wäre Hindernis-Konditionierung (SDF-Kanal je Partikel) plus Trainingsbahnen mit Hindernissen | Antigravity [These] | Ausblick, nicht jetzt |

---

## 4. Stand der Forschung — was für uns zählt

### 4.1 Direkt verwandte Arbeiten (Abgrenzung)

| Arbeit | Was sie tut | Unterschied zur Thesis |
|---|---|---|
| Sun, Pinosky, Murphey, *Flow Matching Ergodic Coverage*, RSS 2025, arXiv 2504.17872 | Ergodik als Flow Matching; LQR-Äquivalenz; Fourier-, Stein- und Sinkhorn-Flüsse | per Instanz, nichts gelernt; Zeitmittel uniform. Ist der Kern unserer Datengenerierung |
| Sun, Kwon, Murphey, arXiv 2511.11514 (RSS-Workshop 2025) | GPU-parallele Coverage-Synthese als statistische Inferenz | per Instanz |
| Aghazadeh et al., *Ergodic Trajectory Design by Learned Pushforward Maps…*, arXiv 2605.13063 (2026) | OT-CFM lernt pro Zieldichte eine Pushforward-Abbildung (MLP); Konvergenzschranke | **nicht** über Dichten amortisiert, kein Solver-Warm-Start |
| Lee et al., *Stein Variational Ergodic Search*, RSS 2024, arXiv 2406.11767 | SVGD über Bahnverteilungen zur Laufzeit | Laufzeitoptimierung [Peer] |
| Li et al., TSVEC, arXiv 2603.09458 (2026) | SE(3)-SVGD auf Oberflächen | nachgelagerter Solver [Peer] |
| Chen et al., *3D-CovDiffusion*, arXiv 2510.03011 (IROS 2026) | Diffusion Policy erzeugt Coverage-Bahnen aus Punktwolken | nicht ergodisch, keine Dichte, kein Solver |
| Li et al., *DiffuSolve*, arXiv 2403.05571 | konditionale Diffusion als Warm-Start für nichtkonvexe TrajOpt, Constraint-Loss im Training | nächstes methodisches Vorbild, aber ohne Coverage |
| Huang et al., *DiffusionSeeder*, CoRL 2024, arXiv 2410.16727 | Diffusion-Seeds für cuRobo; Seeds müssen nur im richtigen Becken landen | Evaluationsvorbild (Zeit bis Ziel) [Peer] |
| Idoko, Jadhav, Singh, *Flow-Opt*, arXiv 2510.09204 (IEEE T-ASE 2026) | DiT-Flow-Generator mit permutationsinvarianten Encodern und gelernter Solver-Initialisierung (inkl. λ) | Vorbild für den λ0-Kopf (Ausblick); zugleich Gegenentwurf zu UNROLL: Solver-Überwachung in einem *getrennten* Initialisierungsnetz statt durch verrauschte x1_hat(x_t, t) |
| Amos, *Tutorial on Amortized Optimization*, arXiv 2202.00665; Saha et al., *EDMP*, ICRA 2024, arXiv 2309.11414 | Rahmen „regressionsbasiert vs. zielbasiert amortisieren“; Kosten-geführte Diffusion für Bewegungsplanung | Begriffsrahmen für Kapitel 2 [Peer] |

→ **These:** Ein über Dichten amortisierter, dichte-konditionierter Generator für ergodische Warm-Starts (statisch und im Active-Sensing-Kreis) ist nach unserer Suche nicht besetzt. Das ist eine saubere Positionierung für Kapitel 1/2.

### 4.2 Backbone-Literatur

- **Chi et al. 2023 (Diffusion Policy):** Das CNN-U-Net ist robuster gegenüber Hyperparametern. Der Transformer ist empfindlicher, aber besser bei schnellen Aktionswechseln. Gegenposition: Dasari et al. (2024) führen diese Empfindlichkeit großteils auf die naive Cross-Attention-Konditionierung ohne adaLN-Zero zurück, nicht auf Transformer an sich.
- **Dasari et al. 2024:** Naive Cross-Attention-Transformer sind instabil, adaLN-Zero behebt das. Die genaue Ablationszahl (~16 %) nennt Antigravity [Peer, unverifiziert].
- **ScaleDP (arXiv 2409.14411) und RDT-1B (arXiv 2410.07864):** AdaLN, bidirektionale Attention, QK-Norm und RMSNorm machen große DiTs stabil.
- **Für 25 Tokens und kleine Daten** spielen diese Skalierungsargumente kaum eine Rolle. Entscheidend sind Konditionierung und Initialisierung, die der DiT schon richtig macht.
- **Ze et al. 2024 (DP3):** Ein kompakter MLP-Encoder schlägt PointNet++, PointNeXt und Point Transformer. Folgearbeiten bestätigen das.
- → Erst die Eingangsmerkmale verbessern (K1–K3). Ein Set-Transformer oder Perceiver kommt höchstens 1–2 Schichten tief. Einschränkung (Antigravity): DP3 poolt in einen globalen Vektor; bei uns braucht jeder Partikel-Token Mengen-Kontext (relative Peak-Höhe, Normierung). Die billigste Form ist das PointNet-Segmentierungsmuster: globale Zusammenfassung an jeden Punkt-Token anhängen (O(N), Qi et al. 2017).

### 4.3 Training und Sampling

| Technik | Beleg | Für uns |
|---|---|---|
| Interval-CFG (Kynkäänniemi et al., NeurIPS 2024, arXiv 2404.07724) | stark (Bild) | billig testbar, ~20 % weniger Auswertungen; Robotik-Evidenz schwach |
| CFG-Zero* (arXiv 2503.18886) | mittel (Bild, Flow Matching) | Ablation, nachrangig [Peer] |
| Logit-Normal-t (Esser et al., ICML 2024); Robotik: π0 nutzt eine Beta-Verteilung für t | stark (Bild), mittel (Robotik) | nur getrennt vom ErgLoss-Gewicht testen; kein Shift > 1 bei 50 Dimensionen |
| EMA (Karras et al., EDM/EDM2) | stark (Bild) | Halbwertszeit ~5–10 % der Optimierer-Schritte, kein 0,9999 bei kurzen Läufen |
| Minibatch-OT (Tong; Pooladian) | stark unkonditional | **konditional falsch ohne C2OT** (arXiv 2503.10636) |
| MeanFlow / Shortcut / Reflow / Consistency-FM (FlowPolicy) | stark (Bild), mittel (Robotik) | lösen das falsche Problem: 16 Kandidaten brauchen schon jetzt ~0,3 s gegenüber Sekunden Solver-Zeit |
| x-Prädiktion (Li & He, CVPR 2026, arXiv 2511.13720) | stark nur bei hochdim. Patches | 50 Dimensionen → kein Kapazitätsargument; Nebenvorteil: Netzausgang = x1_hat, also direkt das Objekt von ErgLoss, Start- und Gebietsbedingung. Niedrige Priorität |
| Hilfs-Loss auf x1_hat (DiffuSolve+, PIDM) | mittel | Fehlermodi: Mittelwert-Bias bei kleinem t (t²-Rampe hilft), Ausnutzen von Proxy-Lücken (genau unser E_param/E_arclen-Fall), Gradientendominanz |

---

## 5. Empfohlener Arbeitsplan

### Stufe A — vorhandene Checkpoints, kein Training (lokal, RTX 2070 SUPER)

| ID | Experiment | Frage | Aufwand |
|---|---|---|---|
| A0 | Augmentierungs-Clamping je Formfamilie messen (Anteil Kontrollpunkte, Partikel, Partikelgewicht) | Wie stark trifft T1 welche Formen? | < 1 h, nur Daten |
| A1 | µ-Interventionen (µ konstant, µ permutiert) an dit630/unet630 | Nutzen die Modelle die Dichtewerte oder nur den Träger? | ~1 h |
| A2 | Integratoren bei gleichem Auswertungsbudget 4/8/16/32 (Euler, Midpoint, Heun), dazu CFG 1 / 1,5 / 2 und Interval-CFG; bewertet **roh und nach Solver-Verfeinerung als Best-of-M (M = 1/4/8/16)**, sonst kann CFG = 1 roh verlieren und als Warm-Start gewinnen | Qualität pro Netzauswertung, nutzbare Diversität | ~3–4 h inkl. Code |
| A3 | K/V-Caching (zuerst DiT, dann U-Net) mit Äquivalenztest | reale Laufzeit, ehrliche Zeitachse für Fig. 5 | ~0,5–1 Tag Code |
| A4 | Hindernisführung: Start in x1_hat korrekt setzen, Abstoßung auf x1_hat, Rampe pro Schrittzahl korrigiert, Kontrollpunkt 0 beim Polieren festhalten (S6) | Few-Step-Hindernisleistung, ehrliche Kollisionsrate | ~0,5 Tag |
| A5 | Diagnose der Gradientennormen CFM vs. Erg je t-Bin an einem fertigen Checkpoint | Ist λ = 630 dominant? | ~1 h |

Basis sind die Bausteine des Phase-0/1-Runners (Planner-Registry, Metriken, `run_unified_solver`); der Code liegt in `thesis_architecture/evaluation_full_matrix/stageA_model_probes/` und lässt den produktiven Sampler unverändert.

#### Stufe-A-Protokoll (vorab festgelegt, nach Codex-Review R1)

- **Modelle:** `dit630` und `unet630` (gleiches Trainingsrezept, nur der Backbone unterscheidet sich, inkl. der in 3.1 genannten Konfundierungen).
- **Primärmetrik:** E_arclen (K = 10, gegen das wahre Dichtegitter, Bahn auf konstante Geschwindigkeit umgerechnet; `solver_adapters.ergodic_arclen_batch`) der **tatsächlich eingesetzten** Bahn.
- **Primäres Einsatzprotokoll P1 „auswählen, dann verfeinern“:** 16 Kandidaten aus *derselben* Anfangsrauschen-Matrix je Form; Auswahl des Kandidaten mit kleinstem E_param gegen das Ziel (im statischen Fall ist das Ziel bekannt, die Regel also einsetzbar); dieser eine Kandidat wird mit Adam (β = 100, Bogenlängen-Gewichte, 200 Iterationen = Phase-1-Budget) verfeinert. Gemessen werden E_arclen danach und die Gesamtzeit (Sampling + Auswahl + Verfeinerung).
- **Sekundär P2 „Best-of-M nach Verfeinerung“:** verschachtelte Teilmengen (die ersten M ∈ {1, 4, 16} derselben 16 Kandidaten) werden *alle* verfeinert, das beste Ergebnis zählt; Solveraufwand wächst mit M und wird mit ausgewiesen.
- **Sekundär roh:** E_arclen und Hellinger des ausgewählten und im Mittel aller Kandidaten, Diversität (mittlerer paarweiser RMS-Abstand der Kurven), Startfehler, Latenz, Zahl der Netzauswertungen.
- **Basislinie:** Euler, 16 Auswertungen, CFG = 2 auf allen Schritten (= heutiger Einsatz).
- **Vier Primärkontraste** je Modell, jeweils gegen die Basislinie bei gleichem Auswertungsbudget: C1 Midpoint (8 Schritte), C2 Heun (8 Schritte), C3 Interval-CFG [0,15; 0,75], C4 CFG = 1. **Holm-Familie:** diese 4 Kontraste × 2 Modelle = 8 Tests auf P1. Test: Wilcoxon-Vorzeichen-Rang über Formen; Effekt: Median des log-Verhältnisses mit gepaartem Bootstrap-95-%-KI.
- **Statistische Einheit ist die Dichte (Form).** Kandidaten, M-Werte und Iterationen sind keine zusätzlichen unabhängigen Beobachtungen.
- **Exploratives Screening:** volles Raster (Euler/Midpoint/Heun × 4/8/16/32 Auswertungen; CFG 1 / 1,5 / 2 / Intervall) nur deskriptiv mit Bootstrap-KIs, ohne Signifikanzaussage.
- **Entwicklung vs. Bestätigung:** Entwicklung auf den 25 Holdout-Formen aus Phase 0–2 (`ergodic_dataset_775.db`, split `val`). Eine im Screening *ausgewählte* Konfiguration, die nicht schon C1–C4 ist, wird auf einem unabhängigen Satz bestätigt (LM-DB `val`, 48 Dichten, sofern dichte-disjunkt zu Training und Entwicklung; wird in A0 geprüft).
- **K/V-Cache (A3):** kein statistischer Test, sondern Äquivalenz (maximale Abweichung von Geschwindigkeit und Bahn gegenüber dem Originalpfad) plus synchronisierte Latenzmessung mit und ohne Cache.

### Stufe B — höchstens ein Retraining-Block (nur nach Stufe A und mit Freigabe)

Screening-Läufe mit kurzer, gleicher Update-Zahl je Variante sind **explorativ**. Für eine kausale Aussage werden danach B0 und der ausgewählte Kandidat mit **gleichem vollem Trainingsbudget und kontrollierten Seeds** (mindestens 2–3 je Variante) verglichen; der vorhandene Produktionscheckpoint ersetzt B0 nicht (keine Seeds, unvollständige Konfiguration). Ist nur ein voller Lauf möglich, bleiben alle Aussagen explorativ. Kurze Läufe können die Rangfolge U-Net/DiT wegen unterschiedlicher Lernkurven verändern. B1–B3 und B5–B6 ändern je genau eine Sache gegenüber B0; **B4 ist bewusst ein gebündeltes Kontrollsystem** (siehe dort). Voraussetzung für alle: eine Validierung auf dichte-disjunkten Formen mit E_param, E_arclen und Best-of-M nach Verfeinerung (T9), sonst lassen sich die Varianten nicht sauber reihen.

| ID | Änderung | erwarteter Effekt |
|---|---|---|
| B0 | DiT-Baseline lokal reproduziert (+ EMA läuft mit) | Referenz; EMA vs. roh kostenlos |
| B1 | Augmentierung ohne Clamping: Akzeptanzbedingung *nach* dem Rauschen für Kontrollpunkte und Partikel, begrenzte Zahl Neuziehungen, Fallback = Transformation zur Identität hin abschwächen; Akzeptanzrate und verbleibende Randverletzungen je Formfamilie protokollieren | sauberere Ziele (T1) |
| B2 | ErgLoss nur auf nicht verworfenen Beispielen | saubererer Null-Zweig (T3) |
| B3a | ErgLoss in echtem fp32 (`autocast(enabled=False)` um Render + Sinkhorn), sonst unverändert | sauberer Hilfsgradient (T4) |
| B3b | B3a + Bogenlängen-Gewichte im ErgLoss | Metrik-Konsistenz (T5); gegen B3a vergleichen, beide Metriken berichten |
| B4 | **gebündelt:** schmales U-Net `D4 = 2D` (38,2 M) + 1000·t + null-init Cross-Attention-Ausgang. Bewusst *nicht* enthalten: FlowHead-Null-Init, `align_corners=True`, SiLU-Position, GroupNorm | testet ein „modern konfiguriertes U-Net gleicher Größe“ gegen den DiT, nicht die Bottleneck-Breite allein |
| B6 | `--sample_mode density` (existiert bereits; ErgLoss dann ungewichtet, konsistent). **Evaluation muss denselben Modus verwenden:** `model_registry.sample_particles_from_grid` erzeugt fest `mode="uniform"` (model_registry.py:238) → Modus aus dem Checkpoint durchreichen; ein Moduswechsel zur Inferenz ist eine eigene Robustheitsablation | schmale Peaks / breite Belief-Karten (K2); nur falls A1 oder die Active-Sensing-Drift es nahelegen |
| B5 | Multi-Skalen-Partikel-RFF (σ ∈ {1, 4, 16}) | schmale Peaks (K1) |

Lokale Machbarkeit: Die Laufzeit pro Epoche muss erst gemessen werden; Codex konnte sie nicht aus den Logs ableiten. In 8 GB passen Batches von 256 wohl nur mit Gradient Accumulation; die ist in `flow_matching_runner_start.py` (Trainingsschleife ab Zeile ~436) **noch nicht implementiert** und müsste vorher ergänzt und auf Gleichheit mit einem großen Batch geprüft werden. Ein voller Lauf mit 180 Epochen ist lokal je nach Kopien pro Form eine Sache von Tagen, kein Nachmittag.

### Stufe C — Ausblick (Kapitel 5, nicht bauen)

- Top-k-Teacher-Bahnen pro Bedingung, für echte Multimodalität (T6).
- SDF-Kanal pro Partikel plus Hindernis-Trainingsbahnen, gegen konkave Fallen (S8).
- Hybride Konditionierung: Spektralkoeffizienten im adaLN-Vektor, Partikel per Cross-Attention.
- λ0-Kopf à la Flow-Opt.
- Riemannsches Flow Matching auf SO(3) oder SE(3)-Äquivarianz für 3D.
- Ein-Schritt-Verfahren (MeanFlow/Shortcut) nur, falls die Latenz später zum Engpass wird.
- `selfsup-v3` (DiT, Start-Inpainting, Bogenlänge, Latent-Code über adaLN, Diversität im Kurvenraum) als eigenständige Forschungsrichtung mit hohem Tuning-Risiko.

---

## 6. Was ein Prüfer 2026 erwarten wird (Checkliste für das Methodenkapitel)

1. **Fairer Backbone-Vergleich** oder ausdrückliche Offenlegung der Konfundierung: Größe, Zeiteinbettung, Initialisierung. → B4 oder ein Absatz „Limitations“.
2. **Trainingshygiene:** EMA (oder Begründung), Wahl der t-Verteilung, CFG-Gewicht mit Basislinie w = 1.
3. **Metrik-Konsistenz** zwischen Training, Modellauswahl und Evaluation (E_param vs. E_arclen), offen diskutiert. Das ist als Befund eine Stärke.
4. **Warm-Start-gerechte Evaluation:** Zeit bis Zielqualität (Generator + Solver), Ausfallrate (> 2× Referenz), Best-of-M über M, gepaarte Tests über Dichten. Weitgehend vorhanden.
5. **Ehrliche Grenzen:** u_trap 0 %, Startfehler von selfsup, Datensatz mit einer Bahn pro Bedingung.
6. **Positionierung** gegen Laufzeit-Ergodik (Sun 2025, SVES, TSVEC), per-Dichte-Lernen (Aghazadeh 2026) und Warm-Start-Planer (DiffuSolve, DiffusionSeeder, Flow-Opt).

---

## 7. Dissense zwischen den Agenten und ihre Auflösung

Antigravity hat in seiner Stellungnahme (`peer_outputs/D_antigravity_dissent_r1.md`) **alle sechs Auflösungen akzeptiert**. Codex' Review R1 (`peer_outputs/D_codex_review_r1.json`, revise: 4 major, 3 minor) betraf Protokoll und Formulierungen, nicht die Befunde; alle Punkte sind in v3 eingearbeitet (vorab festgelegtes Stufe-A-Protokoll, Auswahlregel, volles Budget mit Seeds in Stufe B, Sampling-Modus in der Evaluation, Akzeptanzbedingung nach dem Rauschen, Laufzeiterklärung als Hypothese, Architektur-Priorisierung als Entscheidung).

| Punkt | Antigravity | Codex | Claude (Synthese) |
|---|---|---|---|
| U-Net-Zeiteinbettung | „Bug“, muss für fairen Vergleich behoben werden | kein Bug, schwache Bandbreite, Skalen-Ablation 1/10/100 | kein Bug; als Konfundierung offenlegen oder in B4 mit 1000·t angleichen |
| EMA-Priorität | „wichtigstes fehlendes Trainingselement“ | mittel, Effekt unbelegt | kostenlos mitlaufen lassen; Wirkung in B0 messen, nicht vorab behaupten |
| Bogenlängen-Fix | stark belegt, mathematisch risikofrei | bedingt; ändert die Zielbedeutung, Robustheit testen | richtige Richtung, da evaluiert wird in E_arclen; aber beide Metriken berichten |
| UNROLL-Deutung | Euler-Unroll + CFG-Mismatch | Solver-Unroll auf x1_hat, Ursache offen | Codex hat recht (Code geprüft) |
| Interval-CFG-Ersparnis | 30–50 % | ~20 % | ~20 % (Arithmetik) |
| Datensatzgröße | „~775 Formen“ (aus unserem Prompt übernommen) | — | korrigiert: 2.272 Dichten / 6.816 Bahnen in der LM-DB |

---

## Quellen (von Claude selbst geprüft)

- Sun, Pinosky, Murphey — [arXiv 2504.17872](https://arxiv.org/abs/2504.17872)
- Sun, Kwon, Murphey — [arXiv 2511.11514](https://arxiv.org/abs/2511.11514)
- Aghazadeh et al. — [arXiv 2605.13063](https://arxiv.org/abs/2605.13063)
- Chen et al., 3D-CovDiffusion — [arXiv 2510.03011](https://arxiv.org/abs/2510.03011)
- Li et al., DiffuSolve — [arXiv 2403.05571](https://arxiv.org/abs/2403.05571)
- Idoko et al., Flow-Opt — [arXiv 2510.09204](https://arxiv.org/abs/2510.09204)
- Dasari et al. — [arXiv 2410.10088](https://arxiv.org/abs/2410.10088)
- Chi et al., Diffusion Policy — [arXiv 2303.04137](https://arxiv.org/abs/2303.04137)
- Ze et al., DP3 — [arXiv 2403.03954](https://arxiv.org/abs/2403.03954)
- Kynkäänniemi et al. — [arXiv 2404.07724](https://arxiv.org/abs/2404.07724)
- Cheng & Schwing, C2OT — [arXiv 2503.10636](https://arxiv.org/abs/2503.10636)
- Li & He, JiT — [arXiv 2511.13720](https://arxiv.org/abs/2511.13720)
- Geng et al., MeanFlow — [arXiv 2505.13447](https://arxiv.org/abs/2505.13447)
- FlowPolicy — [arXiv 2412.04987](https://arxiv.org/abs/2412.04987)
- One-Step Flow Policy — [arXiv 2603.12480](https://arxiv.org/abs/2603.12480)
- Yang et al., ABPolicy — [arXiv 2602.23901](https://arxiv.org/abs/2602.23901)
- π0 — [arXiv 2410.24164](https://arxiv.org/abs/2410.24164)

Weitere Quellen nennt Antigravity in Track A (z. B. ScaleDP, RDT-1B, SVES, DiffusionSeeder, CFG-Zero*, SafeFlowMatcher, RFMP, ReSeFlow). Sie sind dort mit arXiv-IDs angegeben, von Claude aber nicht einzeln gegengeprüft. Ausdrücklich unverifiziert: „ISLA“ (maßgewichtete Attention), DIFF-IPPO (arXiv 2606.16780) und die 16-%-Zahl aus Dasari et al.
