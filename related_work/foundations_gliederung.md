# Gliederung „Foundations" (neu: Kapitel 2, vor Related Work)

Stand 2026-12-01. Grundlage: dein Entwurf (`Master_Thesis_Philipp_Schoenfeld.pdf`, Stand 1.12.) und der Code im Repo.
Zitier-Keys beziehen sich auf [related_work.bib](related_work.bib); dein Entwurf nutzt teils andere Keys (z. B. `mathew2011spectral`), die musst du angleichen.

**Neue Kapitelreihenfolge (Vorschlag):** 1 Introduction · 2 Foundations · 3 Related Work · **4 Method (fehlt bisher!)** · 5 Experiments · 6 Results · 7 Discussion · 8 Outlook.

**Abgrenzungsregel:**
- *Foundations* = alles, was Methode und Experimente **benutzen** (Definitionen, Gleichungen, Algorithmen), jeweils mit der Originalquelle.
- *Related Work* (folgt danach) = Überblick über Alternativen und Positionierung. Es darf auf Foundations zurückverweisen („as defined in Sec. 2.1“) und muss keine Formeln mehr erklären.
- *Method* = deine eigenen Entscheidungen: Architektur, Datensatz, Verluste mit Gewichten, Inferenz-Pipeline, Missionsdesign.

Die Unterkapitel aus deinem Entwurf (TSVEC, Active Sensing, Flow Matching, Selfsupervised, U-Net, DiT, FiLM) sind alle übernommen. Neu sind die Stellen mit **[NEU]**.

---

## 2.0 Notation (kurzer Abschnitt oder Tabelle) **[NEU]**

Ist nötig, weil im Entwurf jetzt schon Symbole doppelt belegt sind.

- Physikalische Zeit `t`, Horizont `T`. **Flow-Matching-Zeit nicht ebenfalls `t` nennen** → `τ ∈ [0,1]` (oder `s`).
- SVGD: Temperatur nur als `1/β` (nicht `T`, kollidiert mit dem Horizont); Iterationsindex `ℓ`; Partikelanzahl `P` vs. Partikelmenge `𝒫` trennen.
- Domäne `𝒳 = [0,1]^n`, Zieldichte `φ`, Koeffizienten `φ_k`, `c_k`, Frequenzmenge `𝒦`.
- Wegpunkte `x_j`, `j = 1…N` (Projekt: N = 128); Kontrollpunkte `ξ ∈ ℝ^{n_ξ × d}` (n_ξ = 25, d = 2/3).
- Belief: Mittelwert `μ(x)`, Standardabweichung `σ(x)`, Messungen `𝒟 = {(x_i, y_i)}`.
- Konditionierung `c` (Partikelwolke / Spektralkoeffizienten / Wegpunkte).

---

## 2.1 Ergodic Coverage *(vorhanden, ~6 S.; überarbeiten und ergänzen)*

### 2.1.1 Definition *(vorhanden)*
- Zeitmittel = Raummittel (Gl. 3.1), Aufenthaltsverteilung `C_T`, schwache Konvergenz (vorhanden, gut).
- **[NEU] Endlicher Horizont:** In der Praxis gilt nie T → ∞. Es wird eine Trajektorie mit festem Budget (Länge/Dauer) optimiert, die das Ziel *bestmöglich* approximiert. Genau dafür gibt es die Metriken in 2.1.2. Das ist die Brücke zu deiner Längen-Konditionierung.
- Kurz: Warum nicht „gleichmäßig abdecken“? Aufenthaltszeit ∝ Dichte; Verweis auf das PV-Beispiel aus der Einleitung.
- Zitate: `mathew2011metrics`, `miller2013trajectory`, `miller2016ergodic`.

### 2.1.2 Ergodic Metrics *(vorhanden; Sinkhorn- und Kernel-Teil neu schreiben)*
**(a) Fourier-/Spektralmetrik** *(vorhanden)*
- Kosinusbasis, Normierung `h_k`, `φ_k`, `c_k`, Gewichte `Λ_k = (1+‖k‖²)^{-(n+1)/2}` (Gl. 3.3–3.7). **Passt zum Code** (`ergodic_energy_torch.py`: 2D Exponent −3/2; 3D Exponent −2).
- Ergänzen: Abschneiden bei K Moden (Projekt: K = 8 im Training/Solver, K = 10 in der Auswertung). Folge: E ≈ 0 garantiert keine sichtbare Ergodizität (feine Strukturen fehlen). Das motiviert die unabhängigen Metriken im Experiments-Kapitel (Hellinger, tv_c, low_excess) und Sinkhorn als Alternative.
- Gradient `∇_{x_j} E` gehört hierher (steht bisher erst im SVGD-Teil); im SVGD-Teil nur darauf verweisen.

**(b) Optimal Transport und Sinkhorn-Divergenz** *(neu schreiben, ist dein Trainingsverlust!)*
- Diskrete Maße wie im Entwurf (Wegpunkte mit Gewicht 1/N, Ziel als gewichtete Gitterzellen oder **Partikel**).
- Kosten `C_jm = ‖x_j − z_m‖²` (euklidisch, *nicht* geodätisch nennen).
- Unregularisiertes OT `W` (vorhanden) → **entropisch regularisiert** `OT_ε = min_π ⟨π, C⟩ + ε KL(π ‖ a⊗b)`, Gibbs-Kern `K = exp(−C/ε)`, Sinkhorn-Iterationen (Skalierungsvektoren u, v).
- **Debiased Sinkhorn-Divergenz** `S_ε(α,β) = OT_ε(α,β) − ½OT_ε(α,α) − ½OT_ε(β,β)`: S_ε ≥ 0, = 0 ⇔ α = β, interpoliert zwischen OT (ε→0) und MMD (ε→∞).
- Projektbezug: `geomloss`, `blur = ε^{1/p} = 0.05` (in Domänenbreiten), `scaling = 0.5`.
- Vorteile gegenüber Fourier: kein Abschneiden; funktioniert direkt auf Punktwolken/irregulären Trägern.
- Zitate: `cuturi2013sinkhorn`, `feydy2019interpolating`, `peyre2019computational`; als Ergodikmetrik `sun2025flow`.

**(c) Kernel-Sicht (kurz, optional)** *(den bisherigen „Kernel based Metric“-Absatz ersetzen)*
- Die Fourier-Metrik **ist** eine Kernel-Metrik (MMD²) mit `κ(x,z) = Σ_k Λ_k F_k(x) F_k(z)`. Die Gewichte Λ_k sind ein Spektralfilter.
- Wärmeleitungskern: `e^{−λ_k t}` statt Λ_k, mit λ_k = Eigenwerte des Laplace-Operators. Das erklärt den Heat-Kernel-Ausdruck aus dem Entwurf sauber.
- Weitere Kernel-/MMD-Metriken (Sun et al. 2025, Hughes et al. 2025) nur *nennen*; die Details gehören in Related Work.
- Zitate: `gretton2012kernel`, `sun2025fast`, `hughes2025ergodic`.

**(d) Spektralbasis auf Flächen (nur falls 3D-Figuren/LBO in der Arbeit vorkommen)**
- Kosinusbasis = Eigenfunktionen des Laplace-Operators auf dem Rechteck (Neumann-Rand). Auf Meshes/Punktwolken: Laplace-Beltrami-Eigenfunktionen.
- Dein 3D-Setup nutzt die 3D-Würfel-Kosinusbasis, ausgewertet auf Flächenpunkten. Das hier in einem Satz festhalten, Details in Method.
- Zitate: `levy2006laplace`, `dong2025meshable`.

### 2.1.3 Ergodic Trajectory Optimization *(vorhanden als „Ergodic solver methods“, ausbauen)*
- **Problem als Energie:** `V(ξ) = w_e·E(Bξ) + w_s·Σ‖ẍ_j‖² + w_b·V_boundary + w_o·V_obstacle (+ Start-Pin)`. Residuenform `V = ½‖r‖²` → Gradient `J^T r`, Gauss-Newton/Levenberg-Marquardt möglich.
- **Nebenbedingungen:**
  - Rand (Hinge außerhalb [0,1]^n).
  - Hindernisse: Hinge auf den Abstand `max(0, R + m − ‖x − o‖)²` (Projekt: R = 0.08, Sicherheitsabstand m = 0.01).
  - Startpunkt: bei geklemmter Basis ist ξ_0 = x_0 exakt.
  - 3D: Anbindung an Ebene/Fläche über ein Residuum.
- **Nichtkonvexität:** viele lokale Minima mit gleicher Ergodizität (Miller & Murphey). Ergebnis hängt stark von der Initialisierung ab → direkte Begründung deiner Forschungsfrage (Verweis auf die Einleitung).
- **Trade-off Ergodik ↔ Glattheit** (deine Teacher-Studie: hohe Glattheitsgewichte kollabieren die Ergodik).
- Kurzer Überblick der Löserfamilien, ohne Survey: gradientenbasiert (Adam), zweiter Ordnung (LM), partikelbasiert (SVGD/TSVEC), regelungsbasiert (Sun: Flow + LQR). Je ein Satz, Details in den nächsten Unterkapiteln.

### 2.1.4 Stein Variational Gradient Descent *(vorhanden, korrigieren/ergänzen)*
- Zielverteilung über **ganze Trajektorien** `ρ(ξ) ∝ exp(−β V(ξ))`, Partikel = Kandidaten-Trajektorien (Projekt: 8–30 Kandidaten).
- KL-Ableitung, Stein-Operator, optimales φ* im RKHS (vorhanden).
- **Kernelwahl explizit:** RBF über die ganze Trajektorie mit Median-Heuristik (`adam_svgd.py`, nach Liu & Wang / Lee et al.) vs. **RBF pro Zeitschritt mit fester Bandbreite l = 0.05**, gemittelt über t (TSVEC, `tsvec_svgd.py`).
- Attraktion/Repulsion (vorhanden). Ergänzen: Warum Partikelmethode? Multimodalität (mehrere gleich gute Abdeckungsstrategien), Diversität der Kandidaten.
- Schrittweite: Adam statt festem η (Adam-SVGD). Auswahl am Ende: Kandidat mit kleinstem E.
- Zitate: `liu2016stein`, `lee2024stein`; optional `detommaso2018stein`.

### 2.1.5 Task-Space Stein Variational Ergodic Coverage (TSVEC) *(Überschrift vorhanden, Inhalt fehlt)*
- Li et al. 2026. **Der nachgelagerte Solver, den dein Netz warm-startet.**
- Energieterme des Papers: Glattheit V_s (3-Punkt-Beschleunigung), Ergodik V_e (Fourier), Normalen-Ausrichtung V_a, SDF-Anbindung V_f. Alle in Quadratsummenform.
- Update auf SE(3): Right-Perturbation, Parallel Transport, Tangentialraum-Projektion. Präkonditionierung (Gauss-Newton-artig, `J^T J`).
- **Was in deinem Setting übrig bleibt:** In 2D bzw. auf der Ebene wird die Mannigfaltigkeit zur Identität (einfaches `P += τ·φ(P)`). V_a/V_f entfallen bzw. werden zum Ebenen-/Flächenresiduum. Dazu kommt ein Randterm (eigene Ergänzung, das Paper hat keinen).
- Zitat: `li2026stein`. Projekt: `exploration/common/tsvec_svgd.py`, `plane3d.TsvecSvgd3D`.

### 2.1.6 Flow-Matching Ergodic Coverage (Sun et al.) **[NEU, darf nicht fehlen]**
- **Grund:** Deine Ground-Truth-Trajektorien stammen aus diesem Löser (`ergodic_dataset_generator/ergodic_solver.py`, `lqrax`). Er ist außerdem Refiner-Backend `sun` und der Vergleich, den dein Betreuer will (Sun Fig. 6/11).
- Inhalt:
  - Die Verteilung der Trajektorienpunkte wird über einen Fluss (Stein-variational oder Sinkhorn) zum Ziel transportiert.
  - Unter Systemdynamik wird das zu einem LQR-Problem mit geschlossener Lösung (Punktmasse zweiter Ordnung, Zustand [p, v]).
  - Iterationen (Ground Truth: 600).
- **Ausdrücklich sagen:** Hier wird **kein Netz gelernt**, „Flow Matching“ ist das Regelgesetz. Sonst verwechseln Leser es mit deinem Beitrag.
- Zitat: `sun2025flow`.

---

## 2.2 Smooth Trajectory Representation **[NEU, ganzes Unterkapitel, ~2 S.]**

Steht im Titel („smooth trajectories“), fehlt aber im Entwurf komplett.

### 2.2.1 B-Splines
- Definition `x(u) = Σ_i N_{i,p}(u) ξ_i`, Cox-de-Boor-Rekursion, Knotenvektor.
- **Geklemmt** (clamped): Kurve startet/endet exakt im ersten/letzten Kontrollpunkt → Start-Pin trivial.
- Grad p = 5 (Projekt) → C⁴-stetig; Ableitungen sind wieder B-Splines vom Grad p−1 (Geschwindigkeit/Beschleunigung analytisch).
- Lokaler Träger (ein Kontrollpunkt wirkt nur lokal), Konvexe-Hülle-Eigenschaft (Kurve bleibt in der Hülle der Kontrollpunkte → Rand-/Hindernisnähe näherungsweise über Kontrollpunkte kontrollierbar).
- **Linearität:** `X = B ξ` mit `B ∈ ℝ^{N × n_ξ}` (N = 128 Auswertepunkte, n_ξ = 25) → Gradienten `∇_ξ = Bᵀ ∇_X`. So laufen alle Löser im Kontrollpunktraum.
- Dimensionsreduktion 128×d → 25×d. Least-Squares-Projektion von Wegpunkten auf die Basis (Lehrer-Daten).
- Zitate: `deboor1978practical`, `piegl1997nurbs`; Robotik-Bezug `usenko2017real`, `zhou2019robust`.

### 2.2.2 Smoothness Measures
- Beschleunigungsenergie `Σ‖ẍ‖²`. Projektkonvention: `W_SMOOTH · Σ accel²` nach Resampling auf gleiche Bogenlänge.
- Ruck (Jerk), Krümmung, Pfadlänge.
- Parametrisierung vs. Bogenlänge: Ergodik mittelt über die *Zeit*. Die Abtastung entlang des Parameters muss also der Zeit entsprechen. Kurz begründen, welche Konvention du nutzt.
- Warum Glattheit für Roboter zählt: Aktuatorgrenzen, Minimum-Jerk.
- Zitate: `flash1985coordination`, `mellinger2011minimum`, optional `balasubramanian2015analysis`.

---

## 2.3 Active Sensing *(vorhanden als 3.2, nur Überschriften; ~3 S.)*

### 2.3.1 Active Sensing – Basics *(vorhanden als Überschrift)*
- Unbekanntes Skalarfeld `f: 𝒳 → ℝ` (Schadenskarte im PV-Beispiel).
- Messmodell `y = f(x) + ε`, ε ~ 𝒩(0, σ_n²); Projekt: σ_n = 0.05, Sensor-Footprint = 4-Punkt-Ring, max. 64 Beobachtungen.
- Kreislauf plan → execute → measure → update → replan; Budget pro Runde (Pfadlänge).
- Begriffe Exploration (Unsicherheit reduzieren) vs. Exploitation (bekannte hohe Werte abdecken/reparieren).

### 2.3.2 Belief Models **[NEU als eigener Abschnitt]**
- **GP-Regression:** Prior, RBF-Kern, Posterior `μ(x)`, `σ²(x)` (Formeln), Hyperparameter, Kosten O(n³).
- **Attentive Kernel (AK):** nicht-stationär, gelernte Mischung von Längenskalen → schärfere Ränder. Deine Benchmarks laufen mit RBF *und* AK, also muss AK hier stehen.
- Neural Process (ANP) nur, falls er in den finalen Ergebnissen auftaucht.
- Zitate: `rasmussen2006gaussian`, `chen2022ak`, ggf. `kim2019attentive`.

### 2.3.3 From Belief to Target Distribution **[NEU]**
- **UCB:** `Φ(x) = μ(x) + κ σ(x)`, auf eine Dichte normiert (Summe = 1). Zwei Verluste (μ und σ getrennt) wären schlecht gestellt; eine einzige Zieldichte ist gut gestellt (Argument aus `acquisition.py`).
- κ als Exploration/Exploitation-Regler; linearer κ-Zeitplan von κ₀ nach κ₁ über die Mission.
- Planungsdichte in Hindernissen = 0.
- Zitate: `srinivas2010gaussian`; optional `gotovos2013active`.
- **Nicht hier:** Debt-Density/Besuchsgedächtnis (`debt_density` in `apply_cfm_belief.py`). Das ist dein eigenes Design → Method.

### 2.3.4 Ergodic Trajectories for Active Sensing *(vorhanden als Überschrift)*
- Mechanismus: Belief → Informationsdichte (EID) → ergodische Trajektorie → Messungen → neuer Belief (Miller et al. 2016).
- Receding Horizon / Replanning (Mavrommati et al. 2018).
- Warum ergodisch statt gierig auf Maxima: nicht-myopisch, mehrere Moden, robust gegen Belief-Fehler (Bezug Einleitung: Lawnmower vs. gierig).
- Nur Mechanismus erklären; welche Varianten es gibt, steht in Related Work.
- Zitate: `miller2016ergodic`, `mavrommati2018realtime`. Die Grenzen (`dressel2018optimality`) besser in Related Work/Discussion.
- Nebenbei: Diese Quellen füllen auch das „(...)“ in deinem Einleitungsabsatz *Active Sensing*.

---

## 2.4 Learning Paradigms *(vorhanden als 3.3, nur Überschriften; ~5–6 S.)*

### 2.4.1 Conditional Generative Modeling **[NEU, kurz]**
- Ziel: `p(ξ | c)` lernen statt deterministischer Regression `ξ = f(c)`.
- **Argument Multimodalität:** Pro Zieldichte gibt es viele gleich ergodische Trajektorien. MSE-Regression mittelt die Moden und kollabiert zur Mitte. Das ist dasselbe Phänomen wie beim GAP-Problem. Zitat: MPD-Argument `carvalho2025motion`.

### 2.4.2 Flow Matching *(vorhanden als Überschrift)*
- Kontinuierlicher Fluss `dx/dτ = v_θ(x, τ)`, Wahrscheinlichkeitspfad p_τ von 𝒩(0, I) nach p_data.
- **CFM mit linearem Pfad:** `x_τ = (1−τ)x_0 + τ x_1`, Ziel `u = x_1 − x_0`, `ℒ_CFM = E‖v_θ(x_τ, τ, c) − u‖²`. Warum der bedingte Verlust denselben Gradienten hat wie der marginale (Lipman).
- **Sampling:** Euler-Integration (Projekt: 100 Schritte).
- **Endpunktschätzer** `x̂_1 = x_τ + (1−τ) v_θ`. Wird für den ergodischen Zusatzverlust gebraucht, deshalb hier definieren. Gewichtung mit τ^p (p = 2), weil x̂_1 bei kleinem τ unzuverlässig ist: hier nur das Prinzip, die konkreten Werte in Method.
- **Classifier-Free Guidance:** Konditionierungs-Dropout (p = 0.1, Null-Token), `v = v_∅ + w (v_c − v_∅)` (Projekt: w = 2).
- **Guidance während der Integration** (Prinzip): additive Kosten-/Abstoßungsterme auf v, wie bei MPD. Deine Hindernisabstoßung ab τ = 0.3 gehört dann in Method.
- OT-CFM (Minibatch-OT-Kopplung), weil du `OT_CFM` als Baseline hast.
- Verhältnis zu Diffusion (DDPM/Score, ε- vs. v-Prediction) in 3–4 Sätzen, weil du eine Diffusionsvariante vergleichst (`diffusion_cond_particles_start.py`).
- Zitate: `lipman2023flow`, `liu2023flow`, `tong2024improving`, `ho2022classifier`, `ho2020denoising`, `song2021score`, `salimans2022progressive`, `lipman2024flowguide`; für Zusatzverluste auf Samples `bastek2025physics`.

### 2.4.3 Self-Supervised Learning *(vorhanden als „Selfsupervised Learning“; Begriff prüfen)*
- **Terminologie-Warnung:** In der ML-Literatur heißt „self-supervised“ meist Pretext-/Kontrastlernen. Bei dir ist gemeint: Training **direkt auf der Solver-Energie ohne Lehrer-Trajektorien**. Präziser: *objective-based amortized optimization*. Umbenennen erwägen, z. B. „Learning from the Objective“, oder den Begriff im ersten Satz definieren.
- Gegenüberstellung: regressionsbasierte Amortisierung (Lehrerdaten → CFM) vs. zielbasierte (Energie → Single-Pass-Generator).
- Verlust `ℒ = E_z[V(G_θ(z, c))] − λ_div · Diversität(K Kandidaten)`. Risiko: Modenkollaps, das Netz ignoriert z → Diversitätsterm.
- Zitate: `amos2023tutorial`; Vorbild self-supervised Init-Netz `idoko2026flowopt`.

### 2.4.4 Decision-Focused Learning / Unrolled Optimization *(nur falls λ₀-Head in der Arbeit bleibt)*
- Augmented Lagrangian (Primal/Dual, λ-Update), Verlust durch abgerollte Solver-Iterationen statt Imitation.
- Zitate: `nocedal2006numerical`, `mandi2024decision`, `amos2017optnet`, `sambharya2024learning`.
- Falls λ₀ nicht in die Arbeit kommt: weglassen. Dann auch die λ₀-Behauptung in `CLAUDE.md` bzw. der Einleitung prüfen.

### 2.4.5 Learning Architectures *(vorhanden; Reihenfolge ändern: FiLM vor DiT, Attention ergänzen)*
1. **Temporale 1D-Faltungen** auf der Kontrollpunktsequenz. Kernel 3 ≈ finite Differenzen (Geschwindigkeit/Beschleunigung), Begründung des MPD-Layers (`carvalho2023motion`, `janner2022planning`, `chi2023diffusion`).
2. **U-Net** *(vorhanden)*: Encoder/Decoder entlang der Sequenzachse, Skip-Connections, Multi-Resolution (`ronneberger2015unet`).
3. **Zeit- und Koordinaten-Embeddings:** sinusoidal für τ, Gaussian-Fourier-Features für Koordinaten (`GaussianFourierProjection2D`) (`tancik2020fourier`).
4. **FiLM** *(vorhanden)*: kanalweise `γ(c)·h + β(c)` (`perez2018film`).
5. **Attention [NEU]:** Scaled Dot-Product, Multi-Head; Self- vs. **Cross-Attention**: Queries = Trajektorien-Tokens, Keys/Values = Konditionierungs-Tokens (`vaswani2017attention`, `jaegle2021perceiver`).
6. **Mengen-Konditionierung [NEU]:** Partikel sind eine ungeordnete Menge → Permutationsinvarianz. Global Average Pooling ist invariant, verliert aber die räumliche Struktur; Attention bleibt invariant und erhält die Struktur. Das ist die theoretische Begründung für „kein GAP“ (`zaheer2017deep`, `qi2017pointnet`, `lee2019set`).
7. **DiT mit adaLN-Zero** *(vorhanden)*: Transformer-Blöcke, LayerNorm-Modulation aus (τ + c), null-initialisierte Gates → Block startet als Identität (`peebles2023scalable`; Robotik `dasari2024ingredients`).

---

## Was NICHT in Foundations gehört (→ Method / Experiments)

| Thema | Wohin |
|---|---|
| Deine Netzarchitektur im Detail (MPD-Layer + Cross-Attention-U-Net, D = 384, 256 Partikel, Start-/Längen-Konditionierung, Null-Token) | Method |
| Datensatz (Formen, GMMs, Buchstaben, Startpunkte, Lehrer-Auswahl) | Method |
| Trainingsziel CFM + ErgLoss mit Gewicht (1300), blur 0.05, τ^2-Ramp | Method |
| Inferenz-Pipeline (Euler, CFG, Hindernisabstoßung, Polish, SVGD-Nachverfeinerung, Kandidatenauswahl) | Method |
| Missionsdesign (Debt-Density, κ-Werte, Runden, Budget, Replanning-Zeitpunkt) | Method |
| Baselines (Lawnmower, Random Walk, GP-Goal, Linray, TSP mit Held-Karp/2-opt, lin+TSVEC/Adam) | Experiments |
| Auswertungsmetriken (Hellinger, tv_c, low_excess, Coverage, E_truth, Kollisionen) | Experiments |
| Hindernislayouts (dice6, fps6), 3D-Ebene/Figuren | Experiments |
| Alternativen, die du nicht nutzt (HEDAC, MMD-/Kernel-Ergodik im Detail, zeitoptimale Ergodik, gelernte IPP-Planer, andere B-Spline-Policies) | Related Work |

---

## Was auf keinen Fall fehlen darf (Checkliste)

1. **B-Splines (2.2):** Titelbegriff, alle Löser und das Netz arbeiten im Kontrollpunktraum.
2. **Flow Matching vollständig (2.4.2):** CFM-Verlust, Euler-Sampling, x̂_1, CFG.
3. **Der Datengenerator (2.1.6, Sun):** Woher kommt die Ground Truth?
4. **TSVEC (2.1.5):** Welchen Solver warm-startest du?
5. **Sinkhorn korrekt (2.1.2b):** Er ist dein Trainingsverlust.
6. **GP + AK + UCB (2.3.2–2.3.3):** Ohne sie ist der Active-Sensing-Teil nicht lesbar.
7. **Cross-Attention + Mengen-Argument (2.4.5):** Ohne sie bleibt „kein GAP“ unbegründet.
8. **Konsistente Notation (2.0):** t/τ, T/β, P.

Umfang grob: 2.1 ≈ 7–8 S. · 2.2 ≈ 2 S. · 2.3 ≈ 3 S. · 2.4 ≈ 5–6 S. → **17–19 Seiten**.

---

## Auffälligkeiten im bestehenden Text (nur gemeldet, nichts geändert)

1. **Einleitung, falsches Zitat:** „In sun2025flow a push foreward map is created … one model per target … out and back cycle from a base station“. Der Inhalt stimmt (habe ich im PDF geprüft: Basisstation, i.i.d.-Zyklen), stammt aber aus **Aghazadeh et al. 2026** (`aghazadeh2026ergodic`, arXiv 2605.13063) und nicht aus Sun et al. 2025. Sun et al. lernen kein Netz.
2. **Sinkhorn-Abschnitt:** Definiert wird das *unregularisierte* OT, nicht Sinkhorn (ε und Debiasing fehlen). Die Kosten heißen „geodesic“, sind aber quadrierte euklidische Distanzen.
3. **Kernel-Abschnitt:** `D = −ε log K` ist der Gibbs-Kern *innerhalb* von Sinkhorn, keine eigene Kernel-Ergodikmetrik. Beim Heat-Kernel fehlt die Definition von λ_k. Vorschlag siehe 2.1.2(c).
4. **SVGD-Abschnitt:**
   - `q` ist die Partikel*verteilung*, nicht „the current particle“.
   - Im KL-Satz sind ρ (Ziel) und q (aktuell) vertauscht beschrieben.
   - Notation: `T` für Temperatur kollidiert mit dem Horizont, `P` steht für Menge und Anzahl, `t` wird später für die Flow-Zeit gebraucht.
5. **„Spectral Multiscale Coverage metric“:** SMC ist der Regelalgorithmus von Mathew & Mezić; die Metrik ist die Sobolev-artige Ergodikmetrik. Kleinigkeit.
6. **Einleitung:** „Flow-Matching models are faster at inference and the main advantages of diffusion models lies in higher dimensionalities“ ist ohne Beleg angreifbar. Belegen (z. B. geradere Pfade → weniger Integrationsschritte) oder mit deinem eigenen Diffusionsvergleich begründen.
7. Gl. 3.7 (`Λ_k`, `s = (n+1)/2`) **stimmt mit dem Code überein**, passt also.
