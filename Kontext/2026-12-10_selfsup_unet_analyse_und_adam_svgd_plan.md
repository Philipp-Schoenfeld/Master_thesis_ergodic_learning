# Kontext: Analyse des selbstüberwachten U-Nets (`selfsup` / `svgditers`) und Plan zur Verknüpfung mit `Adam-SVGD` (Session 2026-12-10)

Anlass: Prüfung des selbstüberwachten U-Nets ([SelfSupervisedParticleGenerator](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/flow_matching_particles_selfsupervised.py#L29-L67)), das anschließend auf Konvergenzgeschwindigkeit des nachgeschalteten SVGD-Solvers trainiert wird ([flow_matching_runner_particles_svgditers.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/flow_matching_runner_particles_svgditers.py), [svgd_iters_reward.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/svgd_iters_reward.py)), warum es aktuell schlecht performt und wie man es – insbesondere durch Verknüpfung mit `Adam-SVGD` ([adam_svgd.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/exploration/common/adam_svgd.py)) – grundlegend verbessern kann.

---

## 1. Bestandsaufnahme (Ist-Zustand)

### 1.1 Pipeline
1. **Vortrainiertes Basis-U-Net (`selfsup`)**:
   - Architektur: [SelfSupervisedParticleGenerator](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/flow_matching_particles_selfsupervised.py#L29-L67) nutzt `MPDLayer`, `ParticleTokenizer`, `UNetBackboneParticles` (`D=384`, `nxi=25`, `n_particles=256`, `time_cond=None`) und `FlowHead` aus [flow_matching_cond_particles_crossattn.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/flow_matching_cond_particles_crossattn.py).
   - Training ([flow_matching_runner_particles_selfsupervised.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/flow_matching_runner_particles_selfsupervised.py), [run_job_selfsupervised.bash](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/run_job_selfsupervised.bash)): 500 Epochen auf `750` Grundformen direkt gegen `ErgodicEnergy` (`SOLVER_T = 100`) minus `diversity_weight * diversity_reward_batched` (`K = 8`, `diversity_weight = 10`). Checkpoint: `selfsup_selfsup_particles_date_08_12_10h13min_nxi25_D384_N256_K8_div10_final.pt`.
2. **Fine-Tuning auf Solver-Konvergenz (`svgditers`)**:
   - [flow_matching_runner_particles_svgditers.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/flow_matching_runner_particles_svgditers.py) und [svgd_iters_reward.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/svgd_iters_reward.py) behandeln `SwarmTsvec` (`TSVEC`, $\beta=1.0$, `KERNEL_LENGTH=0.05`, `N=8`, `n_iters=500`, `N_POINTS=128`) als Black-Box und minimieren die weiche Hitting-Time $\tau_\kappa$ bis zum Ziel-Level $l_c = 1.1 \cdot e^*_c$ (Plateau des initialen Modells) über einen RLOO-Score-Function-Schätzer (`G=4` Schwärme/Target, `sigma=0.02`).

### 1.2 Beobachtete Performance
- **Active-Sensing-Konvergenz des Basis-`selfsup`** ([evaluation_full_matrix/results/round_convergence/2d](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/evaluation_full_matrix/results/round_convergence/2d), je 1750 Runden):
  - `selfsup`: `E_init = 1.11` (Median; nahe `unet630` `0.96` und >14× besser als `lintsvec` `15.84`), aber **`best_it_rel10 = 247.0`** und **`sel_it_rel10 = 345.0`** (vs. `dit630`: `17.0` / `160.5`, `unet630`: `42.0` / `183.0`, `lintsvec`: `117.0` / `200.5`).
  - In `3d_flat`: `E_init = 51.43`, `sel_it_rel10 = 406.0`.
- **Drei Cluster-Läufe von `svgditers`** ([results/svgditers_diagnosis/summary.md](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/results/svgditers_diagnosis/summary.md), Jobs `262025–262027`, je 40 Epochen):
  - `base` (`kl=0`, `lr=1e-5`, `B=8`): **divergiert ab Epoche 1** (`val tau` 324 → 393/404, `censored` 0 → 0.424/0.447, `e0/level` 5.05 → ~1.3e+03, Output-Shift 2.6 RMS).
  - `kl1` (`kl=1`, `lr=1e-5`, `B=8`) und `slow` (`kl=1`, `lr=3e-6`, `B=16`): **Stillstand** (`Output-Shift` 0.0019 bzw. 0.0009 RMS, gepaarte Differenz zu `initial selfsup`: `+3.76` bzw. `-0.96` Iterationen).

---

## 2. Warum es aktuell schlecht performt (Diagnose & Code-Analyse)

### A. Diversitäts-Kollaps im Basis-U-Net → TSVEC-„Bounce“
Die Diagnose ([diagnose_svgditers.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/diagnose_svgditers.py), [summary.md](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/results/svgditers_diagnosis/summary.md)) belegt:
1. **Kollabierte Kandidaten**: Die 8 Kandidaten von `selfsup` liegen fast aufeinander (`median diversity = 0.0435` vs. `0.532` bei `rays`, `0.250` bei `random`).
   - **Code-Ursache** in [ergodic_energy_torch.py :: diversity_reward_batched](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/ergodic_energy_torch.py#L273-L294): `sq` summiert quadrierte Abstände über alle `2 * nxi = 50` Kontrollpunkt-Koordinaten, kappt `h = (med / log(K+1)).clamp(min=0.1)` und gibt `1 - off_mean ∈ [0, 1]` zurück. Schon bei einem kleinen RMS-Abstand von `~0.06–0.08` ist `sq ≈ 0.18–0.32`, sodass `1 - off_mean ≈ 0.85–0.96` fast gesättigt ist und gegen `ErgodicEnergy` kaum noch Gradient liefert.
2. **Schwarm-Entfaltung statt Konvergenz**: Im `SwarmTsvec` ($\beta=1.0$, `KERNEL_LENGTH=0.05`) ist der Kernwert bei RMS `0.043` nahe $k \approx 0.96$. In den ersten ~25 Iterationen fällt der Schwarm-Min-Fehler auf `~1.4 × level`, **danach sprengt die Kernel-Repulsion die fast identischen Partikel auseinander** (Fehler steigt bis Iteration `100–200` wieder auf `~1.9–2.0 × level`) und fällt erst bis Iteration `334–387` unter das Level.
3. **Gegenbeleg (`net_N1`)**: Nimmt man nur den besten Einzelkandidaten allein ohne Schwarm-Interaktion (`N=1`), konvergiert er in **`median tau = 17` Iterationen** (Endniveau `0.299 × level`) statt **`387`** (`N=8`).

### B. Black-Box-RLOO in `svgditers` hat nur ~5 % Gradientensignal
1. **Fluch der Dimensionalität (400D mit `G=4` Samples)**: Im Output-Raum (`8 × 25 × 2 = 400` Dim.) liegt der Kosinus zweier unabhängiger Hälften (je 64 Störungen) für `tau` (`0.0064`) und `cost` (`-0.0047`) im Zufallsrauschen (`null`). Im Parameterraum beträgt der Signalanteil des Trainingsgradienten nur **4.9 %** (vs. **95.5 %** beim pathwise `selfsup`-Energiegradienten).
2. **`sigma=0.02` + Chaos**: Unkorreliertes weißes Rauschen auf 25 Kontrollpunkten macht die B-Spline-Kurven zackig (gegen `W_SMOOTH = 15`), erhöht `tau` allein durch `sigma=0.02` von `292` auf `385` (und im `snr`-Test von `243` auf `361` mit `censored` 0 → 23.6 %; `39.6 %` der Trainingsschwärme erreichen das Referenzlevel gar nicht mehr) und regt die chaotische 90–100×-Störungsverstärkung von TSVEC an (`delta = 1e-4` → `9.1e-3` nach 500 It., `SD(tau) = 11.7`; `delta = 1e-2` → `0.208`, `SD(tau) = 79.7`).
3. **Unnötige Varianz durch unabhängiges `z` in [train_step](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/flow_matching_runner_particles_svgditers.py#L255-L258)**: Alle `G=4` Schwärme eines Targets bekommen unterschiedliche `z`-Draws. Laut `snr`-Experiment erzeugt `z` allein eine Within-Target-SD von `101` Iterationen (größer als `eps` mit `85.4`), welche die RLOO-Baseline nicht herauskürzt.
4. **Skalierungs- und Optimierer-Effekt**:
   - In `train_step` wird `score = (args.sigma * eps * mu).sum(...)` verwendet (skaliert den Gradienten mit $\sigma^2 = 4 \cdot 10^{-4}$ gegenüber dem echten Likelihood-Ratio-Faktor $1/\sigma$) und über `N=8` summiert, während `loss_kl` über `N` mittelt.
   - Ohne KL (`base`) normiert `AdamW` das zu 95 % aus Rauschen bestehende Signal auf Schrittweite `lr = 1e-5` und treibt den unbeschränkten Output (`0.5 + head(out)`) per Random Walk aus `[0, 1]^2` (`e0/level = 1230`). Mit `kl_weight = 1` dominiert der saubere KL-Term komplett und friert das Netz ein.

### C. Ungünstige Zielmetrik und Train/Eval-Mismatches
- **Schlechte Konditionierung von `tau`**: Wegen des Bounces gibt es zwischen Iteration 30 und 250 kaum Schwellendurchgänge; zudem liegt das Level im flachen Schwanz der Kurve (Neustart vom Endzustand senkt den Fehler nochmal um 24 %). Entsprechend hat `tau` nur `ICC = 0.604` (vs. `0.883` für Fehler nach 20 It., `0.881` nach 50 It., `0.815` für `log_auc`). Innerhalb eines Ziels korreliert `tau` fast nur mit dem eigenen Endplateau (`0.454`), kaum mit `e0_min` (`0.099`).
- **Fehlendes Startpunkt-Conditioning**: [SelfsupPlanner](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/evaluation_full_matrix/selfsup_planner.py#L13-L30) hat `start_cond = False`, und `svgditers` ruft `solver.run` mit `start=None` auf. Im Active-Sensing-Benchmark wird `P[:, 0, :] = start` hart gepinnt, was beim `selfsup`-Output zu einem sichtbaren `start_gap` führt (`sel_it_rel10 = 345` vs. `best_it_rel10 = 247` in 2D).
- **Pretraining-Mismatches**: `SOLVER_T = 100` im Pretraining vs. `N_POINTS = 128` in `SwarmTsvec` (bei unskalierter diskreter 2.-Differenz in `W_SMOOTH * sum(accel^2)`); Training nur auf 750 globalen Grundformen statt partiellen/multimodalen Active-Sensing-Residualdichten; ungenutzte `film_proj`-Parameter (`time_cond=None`).

---

## 3. Bewertung: Verknüpfung mit einem anderen SVGD-Solver (`Adam-SVGD` / `TSVEC β=100`)

Für genau diese Frage existiert im Repo bereits die Vergleichs-Suite [compare_svgd_variants.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/compare_svgd_variants.py) (+ [analyze_svgd_variants.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/analyze_svgd_variants.py) + [run_job_compare_svgd_variants.bash](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/run_job_compare_svgd_variants.bash)), die `tsvec`, `tsvec_b10`, `tsvec_b100`, `tsvec_med`, `gn`, `sves` (`Adam-SVGD` mit Median-Heuristik, $\beta=100$, `lr=2e-3`), `adam` und `sun` testet (bisher noch nicht im Repo ausgewertet).

Aus [solver_matrix.csv](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/evaluation_full_matrix/results/solver_variants/solver_matrix.csv), [solver_matrix_convergence.png](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/evaluation_full_matrix/results/solver_variants/solver_matrix_convergence.png) und [solver_init_study/results/main/analysis/report.md](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/solver_init_study/results/main/analysis/report.md) ergeben sich für `Adam-SVGD` ($\beta=100$) klare Vor- und Nachteile:

### Vorteile von `Adam-SVGD` ($\beta=100$) als Ziel-Solver
1. **Kein Temperatur-Rebound**: Im Stress-Test steigt der Fehler nach dem Minimum bei `TSVEC β=1` in `67.9 %` (`unet630`) bzw. `64.3 %` (`dit630`) der Pläne wieder um >20 %, bei `Adam-SVGD β=100` nur in **`0.0–0.4 %`** (monotone Konvergenz bis `planned_1000 = 0.028`).
2. **Starke Init-Abhängigkeit → Warmstart bringt echten Nutzen**: Während `TSVEC` (Gauss-Newton) im Endergebnis kaum von der Init abhängt (`fail_rate = 0 %`, `Spearman = -0.17`), bestimmt bei `Adam-SVGD` die Init sowohl Endqualität als auch Laufzeit massiv (`eta2_hel = 0.832`, `eta2_logerg = 0.858`, `Spearman = 0.676`, `fail_rate = 29.6 %` bei extremen Inits; 150 vs. 300–650 It. in W3). Im Stress-Test ist `unet + Adam` nach 25 It. **75×** (`0.226` vs. `16.85`) und nach 100 It. **59×** (`0.072` vs. `4.27`) besser als `lin + Adam` und erreicht dessen 1000-It.-Endniveau nach **109 Iterationen** ([2026-12-08_svgd_during_inference.md](file:///home/philipp/Documents/Uni/Master_thesis/Kontext/2026-12-08_svgd_during_inference.md#L72)).
3. **Adaptive Kernel-Skala**: Median-Heuristik $h = \text{med}(\|P_i - P_j\|^2)/\ln(N+1)$ statt starrem `KERNEL_LENGTH = 0.05`.
4. **Glattere 1.-Ordnungs-Dynamik ohne Matrixinversion**: Kein $50\times 50$ `linalg.solve`, Schrittweiten durch `lr = 2e-3` pro Koordinate begrenzt → **sehr gut für direktes differenzierbares Unrolling geeignet**.

### Fallstricke, wenn man nur den Solver in `svgditers` austauscht
1. **Kein Plateau innerhalb `T = 500`**: `Adam-SVGD` sinkt logarithmisch über 1000 Iterationen weiter (`median_iter_of_min = 1000.0` in `solver_matrix.csv`; `linadam` in `round_convergence/2d` hat `it_rel10 = 422` nur durch das Budgetende). Eine relative Plateau-Treffzeit `tau` ist bei `T=500` daher ein Artefakt.
2. **`sigma = 0.02` vs. `lr = 2e-3`**: Das RLOO-Rauschen ist 10× größer als Adams Schrittweite; 400D-REINFORCE bleibt auch mit `Adam-SVGD` extrem verrauscht.
3. **Budget-Regime**: Bei sehr kurzen Budgets (25 It. in aktiven Missionen) ist `Adam-SVGD` (`lr=2e-3`) langsamer als `TSVEC` (`planned_25`: `0.226` vs. `0.155`/`0.170` bei `unet630`) und überholt erst ab ca. 60–100 Iterationen.

---

## 4. Detaillierter Umsetzungsplan: Was konkret gemacht werden sollte

### Schritt 0 — Solver-Vergleichsbaseline messen (~30 min Cluster, kein neuer Code)
1. [run_job_compare_svgd_variants.bash](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/run_job_compare_svgd_variants.bash) auf dem Cluster ausführen und lokal mit [analyze_svgd_variants.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/analyze_svgd_variants.py) auswerten (`results/svgd_variants/summary.md`).
2. Prüfen, welche Variante (`sves` = `Adam-SVGD β=100`, `tsvec_b100`, `adam`, `gn`) das beste Verhältnis aus geringem `rebound`, hohem `cos(A, B)` bei `grad` (`cos_e20`, `cos_e50`, `cos_log_auc`) und starkem `headroom` liefert.

### Schritt 1 — Basis-U-Net & Pretraining reparieren (Fundament für jeden Solver)
1. **Nicht-sättigende Schwarm-Diversität auf gerenderten Kurven**:
   - `SOLVER_T` in [flow_matching_runner_particles_selfsupervised.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/flow_matching_runner_particles_selfsupervised.py#L65) von `100` auf **`128`** setzen (exakte Übereinstimmung mit `SwarmTsvec` / `N_POINTS=128` für `W_SMOOTH`).
   - [diversity_reward_batched](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/ergodic_energy_torch.py#L273-L294) ersetzen durch eine nicht-sättigende Abstoßung auf den gerenderten 128-Punkt-Kurven $X \in \mathbb{R}^{B \times K \times 128 \times 2}$:
     - z. B. Minimierung der mittleren paarweisen Kernel-Ähnlichkeit $\frac{1}{K(K-1)}\sum_{i\neq j} \bar{k}(X_i, X_j)$ mit TSVECs Zeit-gemitteltem RBF-Kernel ($h = 0.05$) **und/oder** einer Logarithmischen/RBF-Abstoßung ohne `min=0.1`-Floor auf 50D, sodass die `K=8` Kurven sich real über Moden/Phasen verteilen (`diversity ~ 0.3–0.5` statt `0.04`).
2. **Startpunkt-Conditioning + Hard-Pinning**:
   - Einen zufälligen Startpunkt `start ~ U(0.05, 0.95)^2` (bzw. gemischt aus Arbeitsraum und Dichte-Nähe) ins Netz geben (z. B. als zusätzliches Token für die Cross-Attention oder über die bisher ungenutzten `film_proj`-Pfade in `UNetBackboneParticles`, indem man ein `StartPointEmbedding(2 -> D)` als `cond` einspeist) **und** den ersten Kontrollpunkt hart verankern (`xi[:, 0, :] = start` via `xi = torch.cat([start.unsqueeze(1), raw[:, 1:, :]], dim=1)` oder Offset ab `start`).
   - `SelfsupPlanner` (`start_cond = True`) im Benchmark entsprechend verdrahten.
3. **Optional (hoher Hebel für multimodale Ziele unter `Adam-SVGD`): Schwarm-koordinierte Generierung**:
   - Aktuell erzeugt das U-Net jeden Kandidaten $i \in \{1,\dots,K\}$ isoliert aus $z_i$. Ein leichter `SelfAttention`-Block über die Schwarm-Achse $K$ (z. B. im Bottleneck oder vor `FlowHead`, sodass die `K` Tokens für ein Ziel sich gegenseitig sehen) erlaubt koordinierte Schwärme, bei denen jeder Partikel gezielt andere Moden/Startwinkel übernimmt.
4. **Trainingsdaten um Active-Sensing-Restdichten erweitern**:
   - Zusätzlich zu den 750 Vollformen im Loader synthetische Residual-/Belief-Dichten erzeugen (z. B. Dichte abzüglich zufälliger bereits „abgefahrener“ Gauß-Schläuche entlang einer Teilbahn), damit das Netz Runde $\ge 1$ im Benchmark kennt.

### Schritt 2 — Hauptansatz: Differenzierbares (Pathwise) Unrolling durch `Adam-SVGD`
Statt 500 Black-Box-Schritte mit RLOO (4.9 % Signal) zu schätzen, wird `Adam-SVGD` direkt in den differenzierbaren PyTorch-Rechenweg integriert:

1. **Warum `Adam-SVGD` ideal für Unrolling ist**:
   - Im Gegensatz zu `SwarmTsvec` enthält `adam_step` ([compare_svgd_variants.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/compare_svgd_variants.py#L171-L193)) kein $50\times 50$ Gauss-Newton-System und kein `torch.linalg.solve` pro Partikel und Iteration — nur differenzierbare `cos`/`sin`-Projektionen, `einsum`, `cdist` und Elementwise-Adam-Updates.
   - Da `Adam-SVGD` ($\beta=100$) glatt und monoton konvergiert (0 % Rebound), bleiben Gradienten über $K_{\text{unroll}} = 15\dots 40$ Schritte stabil.
2. **Aufbau eines differenzierbaren Trainingsschritts (`DiffAdamSvgdUnroll`)**:
   - Netz generiert Schwarm $P_0 \in \mathbb{R}^{B \times N \times n_\xi \times 2}$ mit hart gepinntem Startpunkt $P_0[:, :, 0] = \text{start}$.
   - Danach laufen $K_{\text{unroll}}$ Schritte `adam_step` ($\beta=100.0$, optional etwas höhere Solver-`lr` wie `5e-3 .. 8e-3` für stärkeren Fortschritt im Kurzhorizont, vgl. W6 in `solver_init_study`), gekapselt mit `torch.utils.checkpoint.checkpoint` pro Schritt (hält den GPU-Speicher klein).
   - **Vier notwendige Autograd-Fixes im differenzierbaren `adam_step`**:
     1. **Bandbreite $h$ detachen**: `h = (med / math.log(N + 1.0)).clamp(min=1e-8).detach()` — verhindert singuläre Subgradienten über das eine Median-Paar.
     2. **Sichere Adam-Wurzel**: `torch.sqrt(v_hat + 1e-16)` statt `torch.sqrt(v_hat) + 1e-8` (vermeidet $\nabla \sqrt{v} \to \infty$ bei $v=0$ im ersten Schritt).
     3. **Glattes Clipping am Rand**: `PARAM_CLIP = (0.02, 0.98)` im Backward-Pass via Straight-Through-Estimator (`p_clip = p + (p.clamp(*PARAM_CLIP) - p).detach()`) + bestehende quadratische Boundary-Strafe in `energy_terms`, damit Randgradienten nicht abgeschnitten werden.
     4. **`float32` erzwingen**: Wie in `compute_selfsupervised_loss` ohne `bfloat16`-Autocast rechnen, damit kleine Fourier-Differenzen $c_k - \phi_k$ erhalten bleiben.
3. **Verlustfunktion über den Konvergenz-Trace $(e_0, \dots, e_K)$**:
   - Statt einer nicht-differenzierbaren Hitting-Time $\tau$ direkt eine glatte, skalenrobuste Surrogat-Metrik auf Basis der echten Benchmark-Metrik `e_t = error_from_coeffs(c_t, phi)` (Shape `(B, N)`) optimieren:
     - Schwarm-Minimum weich annähern über LogSumExp: $\tilde{e}_t = -\tau_{\text{sm}} \log \sum_{i=1}^N \exp(-e_t^i / \tau_{\text{sm}})$ (oder direkt $\min_i$ für Evaluation + Mittelwert über die Top-Partikel).
     - **Kombinierter Unroll-Loss**:
       $$\mathcal{L} = w_0 \overline{\log(e_0 + \epsilon)} + w_{\text{auc}} \frac{1}{K}\sum_{t=1}^K \overline{\log(\tilde{e}_t + \epsilon)} + w_{\text{end}} \overline{\log(\tilde{e}_K + \epsilon)} + w_{\text{mean}} \overline{\log(\bar{e}_K + \epsilon)}$$
       - $\overline{\log(\tilde{e}_t + \epsilon)}$ entspricht direkt `log_auc` (höchste Stabilität / ICC in der Diagnose).
       - Der zusätzliche Mittelwert-Term $\bar{e}_K$ über alle $N$ Partikel verhindert, dass nur 1 Partikel gut wird und die übrigen 7 degenerieren.
       - Optional einen kurzen Smoothness-Regularisierer auf $P_0$ behalten, damit `P_0` direkt fahrbare Kurven liefert.
4. **Optional: Hybrid-Ziel für `TSVEC` ($\beta=100$) und `Adam-SVGD`**:
   - Falls das Endmodell im Benchmark auch mit **wenigen TSVEC-Iterationen (25 It.)** stark sein muss: In Schritt 2 abwechselnd (oder gemischt im Batch) durch $K=25$ `Adam-SVGD`-Schritte **und** $K=5\dots 10$ `TSVEC (beta=100)`-Schritte unrollen (beides auf derselben Energie $V$, `TSVEC` über kurzes Unroll von `tsvec_step(..., kernel='fixed', beta=100)` mit `checkpoint`), oder das `Adam-SVGD`-vortrainierte Modell kurz gegen `TSVEC (beta=100)` nachfeinen.

### Schritt 3 — Falls zusätzlich ein Black-Box-Fine-Tuning (`svgditers`-Typ) gewünscht ist
Falls man dennoch für große Budgets ($T=500$) oder nicht-differenzierbare Solver-Teile (z. B. harte Hindernis-Fallbacks) Black-Box-ES/RLOO einsetzen möchte, müssen im Vergleich zu [flow_matching_runner_particles_svgditers.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/flow_matching_runner_particles_svgditers.py) folgende Punkte zwingend geändert werden:
1. **Solver & Zielmetrik**: Auf `sves` (`Adam-SVGD β=100`) oder `tsvec_b100` umstellen und statt `tau` gegen das 500-It.-Plateau **`log_auc`** bzw. `log(e_50) + log(e_100)` (oder Treffzeit gegen ein *festes absolutes* Fehlerziel) optimieren.
2. **RLOO-Varianzreduktion**:
   - Gleiches `z` über alle `G` Schwärme eines Targets teilen (`z` nur `Bt * N` mal ziehen und `repeat_interleave` über `G`).
   - **Antithetische Paare** (`+eps` und `-eps` zum selben `z`) nutzen.
   - Glattes Explorationsrauschen (z. B. weißes Rauschen mit glattem B-Spline-Tiefpass oder Perturbation auf `z` statt i.i.d. Kontrollpunkt-Rauschen) mit kleinem `sigma` (`0.002–0.005`).
3. **Drift-Kontrolle**: `loss_pg` nicht mit $\sigma^2$ gegenüber `loss_kl` herunterskalieren, kleineres `kl_weight` (`~0.01–0.1`) + `energy_weight > 0` als physikalischen Anker beibehalten und `AdamW` mit konservativer Lernrate oder Momentum-SGD nutzen.

### Schritt 4 — Verifikation & Evaluation
1. **Unit-Tests** (analog zu [test_svgd_iters_reward.py](file:///home/philipp/Documents/Uni/Master_thesis/thesis_architecture/test_svgd_iters_reward.py)):
   - Autograd-Gradientenprüfung (Endliche Differenzen vs. Backprop durch `DiffAdamSvgdUnroll`, inkl. `h.detach()` und `v_hat + 1e-16`),
   - Toy-Konvergenztest: Senkt das Unrolling auf 10–20 Zielen tatsächlich `e@25`, `e@100` und `log_auc` deutlich gegenüber dem `selfsup`-Startpunkt?
2. **Vergleich im Benchmark**:
   - `replay_round_convergence.py` und `run_stress_test.py` (`planned` und `executed`) mit dem neuen `--selfsup_ckpt` gegen:
     - `initial selfsup`, `unet630`, `dit630`, `lintsvec`, `linadam`,
     - unter **allen drei Refinern** (`tsvec β=1`, `tsvec β=100`, `adam β=100`) und getrennt nach den Zielgruppen `G1–G4` ([2026-12-07_target_groups_learned_init.md](file:///home/philipp/Documents/Uni/Master_thesis/Kontext/2026-12-07_target_groups_learned_init.md)).
   - Erfolgskriterien: Kein Fehler-Bounce bei `N=8`, höhere Ausgangs-Diversität (`> 0.25`), kleinerer Start-Gap, deutlich niedrigere `e@25`/`e@100` sowohl unter `Adam-SVGD` als auch unter `TSVEC`.

---

## 5. Feedback und Bewertung (Claude-Session, 2026-12-10)

Grundlage: Prüfung der zitierten Code-Stellen, Nachrechnen der Benchmark-Zahlen aus `evaluation_full_matrix/results/round_convergence/2d/*.db` und der inzwischen gelaufene Solver-Vergleich (= Schritt 0, Jobs `268728`/`268729`).

### 5.1 Kurzfazit
- **Die Diagnose in Abschnitt 2 stimmt im Kern.** Die Iterationszahl von `selfsup` unter TSVEC β=1 entsteht durch die Kernel-Kopplung eines kollabierten Schwarms. Der Black-Box-Gradient ist praktisch Rauschen, und τ ist als Reward ungeeignet.
- **Drei Detailbehauptungen sind falsch oder unbelegt:** der Mechanismus der Diversitäts-Sättigung (A.1), die σ²-Skalierung (B.4) und der Start-Gap als Erklärung (C). Details stehen in 5.3.
- **Schritt 0 ist erledigt, und er verschiebt die Prioritäten.** Aus *derselben* `selfsup`-Init erreicht der gedämpfte Gauss-Newton-Schritt *ohne* Schwarm-Kopplung das Qualitätsniveau des TSVEC-β1-Benchmarks im Median nach **14** Iterationen, Adam-SVGD nach **33**, TSVEC β1 erst nach **335**. Bei Iteration 500 ist der Schwarm-Min-Fehler ohne Kopplung etwa **3× kleiner** (0.030 gegen 0.097). Der größte Hebel ist also kein Training, sondern das Zusammenspiel von Init-Diversität und Solver-Kopplung.
- **„Adam-SVGD β=100“ ist kein besseres SVGD, sondern praktisch Adam ohne Schwarm.** Die beiden Varianten sind in jeder Messgröße nahezu gleich: Bei β=100 ist die Abstoßung gegen den 100-fach skalierten Score vernachlässigbar.
- **Differenzierbares Unrolling (Schritt 2) ist die richtige Richtung, braucht aber nicht Adam.** GN und TSVEC β≥10 sind mindestens so gut unrollbar (Störungsverstärkung 0.9–2.0) und bleiben beim Thesis-Solver.
- **Schritt 3 (Black-Box) würde ich streichen.** Mit 64 Störungen in 400 D erreicht selbst die deterministische Init-Energie nur eine Gradienten-Übereinstimmung von cos 0.055 (siehe 5.2, Punkt 4).

### 5.2 Ergebnis von Schritt 0
Setup: 64 Ziele aus den 750 Grundformen, `selfsup`-Init (festes z), N=8, Budget 500 (Referenzlauf 1000), σ=0.02; alle Varianten mit identischen Inits. Nur 2D, ohne Start-Pin, ohne Hindernisse, gemessen am Schwarm-Minimum (nicht am gefahrenen Kandidaten). Dateien: `thesis_architecture/results/svgd_variants/` (`summary.md`, `figures/v1_traces.png`, `v2_scorecard.png`, `v3_gradient_agreement.png`). Code: `compare_svgd_variants.py`, `analyze_svgd_variants.py`, Tests `test_compare_svgd_variants.py` (Äquivalenz zu `SwarmTsvec.step` und `AdamSvgd.svgd_direction`, grün). Der **Sun-Job läuft noch** (nur CPU, 3.9 ms pro Schwarm-Iteration, ~80× langsamer als GPU-Torch). Sein Referenzplateau liegt bei 0.242, also 2–8× über den Torch-Varianten.

| Variante | Fehler @25 | @100 | @500 | It. bis Benchmark-Niveau (Median) | Anteil ≤ 50 It. | Anteil ≤ 500 It. | Rebound | Störungsverstärkung | cos e@50 | cos log-AUC | ICC τ | ICC e@50 | τ-Verschiebung durch σ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TSVEC β1 (Benchmark) | 0.145 | 0.203 | 0.097 | 335 | 0.36 | 1.00 | 1.82 | 87 | 0.036 | 0.022 | 0.58 | 0.88 | 113 |
| TSVEC β10 | 0.130 | 0.099 | 0.098 | 41 | 0.53 | 0.77 | 1.06 | 2.9 | 0.020 | 0.060 | 0.33 | 0.88 | 260 |
| TSVEC β100 | 0.129 | 0.094 | 0.080 | 39 | 0.53 | 0.78 | 1.01 | 2.0 | 0.025 | 0.055 | 0.29 | 0.91 | 213 |
| TSVEC Median-Bandbreite | 0.198 | 0.144 | 0.088 | 192 | 0.27 | 0.86 | 1.35 | 224 | 0.017 | 0.014 | 0.56 | 0.71 | 72 |
| GN ohne Schwarm | **0.076** | **0.045** | **0.030** | **14** | **0.92** | 1.00 | 1.00 | **0.94** | 0.084 | 0.093 | 0.69 | 0.86 | **7.6** |
| Adam-SVGD (SVES) β100 | 0.135 | 0.073 | 0.036 | 33 | 0.64 | 1.00 | 1.00 | 3.2 | **0.104** | **0.096** | 0.48 | **0.94** | 42 |
| Adam ohne Schwarm | 0.129 | 0.070 | 0.037 | 30 | 0.62 | 1.00 | 1.00 | 2.8 | 0.076 | 0.073 | 0.62 | 0.91 | 41 |

Legende:
- *Fehler*: Median des Schwarm-Minimums in der Benchmark-Metrik, absolut.
- *Benchmark-Niveau*: 1.1 × Plateau von TSVEC β1 je Ziel, als gemeinsame Schwelle für alle Varianten.
- *Rebound*: Median von max(e_t / best_t).
- *Störungsverstärkung*: Abstand nach 500 It. / Startstörung δ=1e-4.
- *cos*: Median-Kosinus zweier unabhängiger Glättungsgradienten (je 64 Störungen); 90-%-Null-Band [-0.09, 0.065].
- *ICC* und *τ-Verschiebung*: jeweils gegen das eigene Level der Variante.

Lesart:
1. **Rebound und Chaos sind ein Effekt der Kernel-Kopplung bei β=1.** Ab β=10 ist der Buckel weg (1.06), und die Störungsverstärkung sinkt von 87 auf 2–3. Die Median-Bandbreite allein macht es schlimmer (224). Vorteil 3 in Abschnitt 3 („adaptive Kernel-Skala“) trägt daher nicht.
2. **Kopplung kostet Endqualität.** Alle Varianten mit aktivem TSVEC-Kernel bleiben bei 0.08–0.10 stehen, die ungekoppelten (GN, Adam, faktisch auch SVES) bei 0.03–0.04. Das deckt sich mit `net_N1` aus der Diagnose (Einzelkandidat bei 0.3 × Level).
3. **SVES ≈ Adam.** Das Plateau liegt bei 0.036 gegen 0.038, die Kurven in v1 sind praktisch deckungsgleich, die Familienwerte ebenso. Der Solver erhält damit keine Diversität: Sie muss vollständig aus der Init kommen.
4. **Ein Solverwechsel hebt das Gradientensignal bis an die Grenze des Schätzers, nicht darüber.**
   - Den Maßstab liefert `cos e0`. Der Anfangsfehler ist eine deterministische, glatte Funktion der Init und erreicht trotzdem nur 0.055. Mehr gibt ein Schätzer mit 64 Störungen in 400 D nicht her; für eine lineare Funktion gilt grob cos ≈ 1/(1 + d/n) ≈ 0.14.
   - GN und SVES liegen für e@20, e@50 und log-AUC mit 0.08–0.10 auf diesem Niveau, TSVEC β1 mit 0.02–0.04 deutlich darunter.
   - Unter GN/SVES ist der Reward also so gut lernbar wie die Init-Energie selbst. An dieses Signal kommt aber nur der pathwise Weg heran, nicht Black-Box mit G=4.
5. **τ bleibt auch nach dem Wechsel unbrauchbar.**
   - Bei β10 und β100 fällt die ICC von τ auf 0.29–0.33. Unter Trainingsrauschen erreichen 52 % bzw. 72 % der Schwärme ihr Level nie, weil es im flachen Schwanz der Kurve liegt.
   - e@50 ist bei allen Varianten stabil (ICC 0.71–0.94). Der Vorschlag aus 3.1 (log-AUC bzw. frühe Fehler statt τ) ist damit bestätigt.
6. **Headroom gibt es bei jedem Solver.**
   - Startet man auf halbem Weg zum eigenen Endzustand (α=0.5), braucht es nur noch 13–54 % der Iterationen; bei α=0.9 sind es 0–15 Iterationen.
   - Init-Familien unter Adam/SVES: Strahlen und Zufall erreichen das Level nie (Endfehler 0.07–0.14 gegen 0.03 beim Netz). Die starke Init-Abhängigkeit aus Vorteil 2 ist damit bestätigt.
   - Unter GN hängt der Endfehler nicht von der Init ab (0.022–0.028); nur die Zeit hängt an ihr (Netz 232, Strahlen 380, Zufall 436 It.).
   - Unter TSVEC β1 ist das Netz *schlechter* als einfache Strahlen (τ 384 gegen 110, Endfehler 0.100 gegen 0.067), weil die Strahlen divers sind.

### 5.3 Prüfung der einzelnen Befunde
Legende: ✓ bestätigt · ◐ Zahl stimmt, Mechanismus anders · ✗ falsch bzw. unbelegt

- **1.2 Benchmark-Zahlen ✓** (aus den DBs nachgerechnet: `selfsup` 247/345, `dit630` 17/160.5, `unet630` 42/183, `lintsvec` 117/200.5). Ergänzung: `selfsup` hat den **besten** Endfehler aller Methoden (`best_E_end` 0.259 gegen `dit630` 0.271, `unet630` 0.291, `linadam` 0.364). Sein Problem ist die Geschwindigkeit, nicht die Qualität.
- **1.2 `svgditers`-Läufe ✓.**
- **A.1 Kollaps ✓, Code-Ursache ◐.** Nachgerechnet auf den echten Netz-Schwärmen der 64 Ziele:
  - Die mittlere quadrierte CP-Distanz (50 Koordinaten) liegt bei 0.26, der Reward bei 0.885. Die Vorhersage im Dokument (0.85–0.96) passt.
  - Der `min=0.1`-Floor greift aber nur bei 1.6 % der Ziele, er ist also nicht die Ursache. Ursache ist die **Skaleninvarianz der Median-Bandbreite**: `h` wird mit Gradient berechnet (nicht detached). Streckt man den Schwarm um ×2, ×4 oder ×8, bleibt der Reward exakt bei 0.886. Er belohnt gleichmäßige Abstände, aber keine größere Streuung.
  - Zweiter Befund: In den Kontrollpunkten unterscheiden sich die Kandidaten um RMS 0.104, auf den gerenderten Kurven nur um 0.042 (Faktor 0.41). Die „Diversität“ steckt in hochfrequenten CP-Anteilen, die der B-Spline vom Grad 5 wegglättet.
  - Im TSVEC-Kernel (h=0.05, Zeitmittel) sind sich die Kandidaten deshalb fast gleich: mittlerer Kernelwert k̄ = 0.96 (p10–p90: 0.89–0.98).
- **A.2 Bounce ✓.** In v1 liegt das Minimum bei etwa 1.45 × Level um It. 25, die Spitze bei etwa 2.0 × Level um It. 100–200, unter das Level geht es erst um It. 370.
- **A.3 `net_N1` ✓**, durch GN (14 It.) unabhängig bestätigt.
- **B.1 ✓**, durch 5.2 Punkt 4 präzisiert: Die Grenze liegt beim Schätzer, nicht nur beim Solver.
- **B.2 Zahlen ✓, Mechanismus ◐.** Dass „zackige Kurven gegen W_SMOOTH“ arbeiten, ist nicht der Hauptgrund. Die τ-Verschiebung durch σ=0.02 hängt stark vom Solver ab: GN 7.6 It., Adam/SVES 41–42, TSVEC β1 113, β10 260, β100 213. GN löst die Glättung im selben Schritt mit, ihn kostet das Rauschen fast nichts. Teuer wird es durch die Kopplung und durch ein Level im flachen Schwanz.
- **B.3 ✓** (`z = torch.randn(Bt * G * N, …)`, `flow_matching_runner_particles_svgditers.py` Z. 255).
- **B.4 ✗.**
  - Die σ²-Skalierung betrifft *beide* Terme (Docstring `svgd_iters_reward.py` Z. 120–128: L_PG = σ² · Schätzer, L_KL = ½‖G_θ − G_ref‖² = σ² · KL(π_θ‖π_ref)). Das Verhältnis ist exakt das KL-regularisierte Ziel mit Gewicht `kl_weight`.
  - Summe über N (PG) gegen Mittel über N (KL) macht den KL-Term 8× *schwächer* als die gemeinsame Schwarm-KL, nicht stärker.
  - Der Stillstand erklärt sich anders: `kl_weight=1` in nats gegen Kosten in Iterationen begrenzt die Verschiebung auf etwa σ² · g / w ≈ 1e-3 (beobachtet: 0.0019 RMS), und das bei nur 5 % Signal. Ein kleineres `kl_weight` verschiebt nur den Punkt zwischen Einfrieren und Random Walk.
- **C τ-Konditionierung ✓.**
- **C Start-Gap ✗ als Erklärung.**
  - Die Lücke `sel` − `best` gibt es bei allen Methoden, und bei `selfsup` ist sie unter den Netzen sogar am kleinsten: 98 gegen 143.5 (`dit630`) und 141 (`unet630`); `lintsvec` 83.5.
  - `sel` ist der gefahrene Kandidat, `best` das Schwarm-Minimum (`replay_round_convergence.py` Z. 33). Die Lücke entsteht also durch die Auswahl, nicht durch das fehlende Start-Conditioning.
  - Was `selfsup` zurückwirft, ist `best_it_rel10` (247 gegen 17/42), also der Kollaps.
- **C Pretraining-Mismatch ✓, aber klein.** Die unskalierte 2. Differenz skaliert mit T⁻³. Die Glättung wirkt im Pretraining daher (128/100)³ ≈ 2.1× stärker als in `SwarmTsvec`.
- **3, Vorteile 1 und 2 ✓** (siehe 5.2, Punkte 1 und 6). **Vorteil 3 ✗** (Median-Bandbreite in TSVEC: Verstärkung 224). **Vorteil 4 ✗:**
  - `torch.linalg.solve` ist differenzierbar und bei 50×50 billig.
  - Das Hindernis bei TSVEC ist das Chaos bei β=1 (Verstärkung 87), nicht die Matrixinversion.
  - GN (0.94, kontrahierend) und TSVEC β100 (2.0) sind mindestens so gut unrollbar wie SVES (3.2).
- **3, Fallstrick 1 ✓** für alle Varianten außer GN. Abfall von T auf 2T: GN 7 %, SVES 17 %, TSVEC β1 21 %.
- **3, Fallstrick 2 ✗ als Argument.** Adam bewegt sich über 500 Schritte um bis zu 1.0 pro Koordinate. Rauschamplitude mit Einzelschritt zu vergleichen, sagt nichts aus. Gemessen kostet das σ-Rauschen SVES 42 It., TSVEC β1 aber 113.
- **3, Fallstrick 3 ◐.** Im Stresstest (geplant, mit Start-Pin) stimmt die Aussage laut `2026-12-08_svgd_during_inference.md`. Hier, ohne Pin, liegt SVES bei It. 25 gleichauf mit TSVEC β1 (0.135 gegen 0.145), GN klar vorn (0.076). Wichtiger aus derselben Notiz: **Gefahren** ist TSVEC β1 bei 25 It. am besten (U-Net 2.39 gegen 2.56/2.73), weil eine kältere Optimierung die geplante Zielfunktion stärker ausnutzt. Jede Solver-Aussage muss daher auch gefahren geprüft werden.

### 5.4 Bewertung des Plans und vorgeschlagene Reihenfolge
Zur Einordnung: Der selbstüberwachte Zweig ist Vergleichspunkt; die Thesis-Architektur ist CFM+ErgLoss als Warmstart für TSVEC. Was aus diesem Plan trägt, sollte daher so gebaut werden, dass es auch dort greift. Den nachgelagerten Solver gegen Adam zu tauschen würde die Thesis-Aussage ändern.

1. **Neu, vor allem anderen und ohne Training: im Benchmark klären, wie viel an der Kopplung und wie viel an der Init liegt.**
   - `selfsup` mit `replay_round_convergence.py` und `run_stress_test.py` unter TSVEC β1, TSVEC β10 und TSVEC ohne Kernel (GN) laufen lassen, jeweils geplant **und** gefahren.
   - Diese Studie sagt 10–25× schnelleres Erreichen des Niveaus voraus, allerdings ohne Start-Pin, Hindernisse und Restdichten.
   - Bestätigt sich das, ist die Iterationszahl von `selfsup` im Wesentlichen erklärt. Jedes trainierte Modell muss dann gegen diese Baseline ohne Training antreten.
   - Dabei k̄ (Kandidatenähnlichkeit im TSVEC-Kernel) für `unet630`/`dit630` mitprotokollieren: Sie haben das Problem offenbar nicht (`best_it_rel10` 42/17).
   - Für GN braucht `svgd_batched.py` ein Opt-in (z. B. `kernel='none'`). Die Datei hat gerade uncommittete Änderungen aus einer anderen Session (`beta`-Opt-in), das also abstimmen.
2. **Schritt 1.1 (Diversität): ja, aber präzisiert.**
   - Den Term auf gerenderten Kurven rechnen, mit TSVECs fester Bandbreite (h=0.05, Zeitmittel) oder mit detachtem `h`, damit er nicht skaleninvariant ist.
   - Das Ziel im Kernel-Maß formulieren: z. B. k̄ ≤ 0.5 statt heute 0.96, grob ein RMS-Kurvenabstand ≳ 0.19.
   - Nötig ist das nur, wenn TSVEC mit aktiver Kopplung der nachgelagerte Solver bleibt. Unter GN oder Adam bringt Streuung nichts; die Strahlen schneiden dort schlechter ab als das Netz. Deshalb erst nach Punkt 1 entscheiden.
   - `SOLVER_T=128`: ja, kostet nichts.
3. **Schritt 1.2 (Start-Conditioning): ja, für den Benchmark.** Die Begründung ist aber „der Benchmark pinnt den Start“, nicht „das erklärt die Iterationen“.
4. **Schritt 1.3 (Schwarm-Attention): zurückstellen.** Der Aufwand ist hoch, der Nutzen hängt an der offenen Solver-Frage, und die CFM-Modelle kommen ohne sie aus.
5. **Schritt 1.4 (Restdichten): ja.** Das ist eine Frage der Trainingsverteilung und betrifft CFM+ErgLoss genauso.
6. **Schritt 2 (Unrolling): Richtung ja, mit drei Änderungen.**
   - *Solver:* GN-Schritt bzw. TSVEC β≥10 statt Adam. Das bleibt beim Thesis-Solver, ist kontrahierend bzw. kaum verstärkend und liefert das höchste Signal (5.2). GN erreicht das Benchmark-Niveau nach 14 It.; ein Unroll von 15–40 Schritten deckt damit den relevanten Bereich ab, bei Adam nur den Anfang.
   - *Eigenheit des Adam-Unrollings:* Die ersten Updates sind vorzeichenartig (m̂/√v̂ ≈ sign(g)) und damit lokal fast konstant. Der Rückwärtsgradient läuft dann fast nur über den Identitätspfad, die Solver-Dynamik geht weitgehend verloren.
   - *Ort:* als „solver-bewusster ErgLoss“ im CFM+ErgLoss-Training, also die Energie nach k Solver-Schritten auf der x̂₁-Schätzung, statt im selbstüberwachten Zweig.
   - Die vier Autograd-Fixes (`h` detachen, sichere Wurzel, STE-Clip, float32) sind sinnvoll. Die Solver-lr nur dann erhöhen, wenn der Benchmark dieselbe lr nutzt.
   - Verlust mit log-AUC und e0-Anker passt zu 5.2. Der Mittelwert-Term ist unter GN überflüssig (alle Partikel konvergieren ohnehin), unter TSVEC sinnvoll.
7. **Schritt 3 (Black-Box): streichen.**
   - Die vorgeschlagenen Varianzreduktionen sind richtig (gemeinsames z, antithetische Paare, kleineres σ).
   - Die Grenze liegt aber beim Schätzer: Für cos ≈ 0.5 bräuchte man grob so viele Störungen wie Dimensionen, also etwa 400 je Ziel.
8. **Schritt 4: ergänzen.**
   - Das Kriterium „Diversität > 0.25“ im Kernel-Maß (k̄) ausdrücken.
   - „initial `selfsup` + Solver ohne Kopplung bzw. β10“ als Pflicht-Baseline aufnehmen (Punkt 1).
   - Immer geplant und gefahren auswerten.

Eine Idee, die zum Grundprinzip passt: Der Headroom (α=0.5 → etwa ⅓ der Iterationen, bei jedem Solver) zeigt, dass eine Init am meisten spart, wenn sie nahe am Endpunkt *des nachgelagerten Solvers* liegt. Überwacht heißt das: CFM auf Bahnen trainieren, die TSVEC selbst konvergiert hat. Das ist der direkteste Weg, die Iterationsersparnis für TSVEC einzulösen, und kommt ohne Black-Box-Reward aus.

### 5.5 Einschränkungen und Offenes
- Ziele aus der Trainingsverteilung (750 Grundformen), nur 2D, ohne Start-Pin und Hindernisse; gemessen am Schwarm-Minimum in der geplanten Metrik. Erst Punkt 1 aus 5.4 zeigt, was davon im Benchmark ankommt.
- Sun FM-Stein (`268729`) läuft noch und wird nachgetragen.
- Die Stresstest-Zahlen in Abschnitt 3 (67.9 %/64.3 %, 0.0–0.4 %, 75×/59×) habe ich nicht einzeln nachgerechnet. Sie passen aber zur Notiz vom 2026-12-08 (Wiederanstieg U-Net 68 %, U-Net+Adam nach 109 It.).

## 6. Umsetzung (Claude-Session, 2026-12-10)

Umgesetzt ist alles aus 5.4 außer Schwarm-Attention (1.3, zurückgestellt) und Black-Box (Schritt 3, gestrichen). **Jede Änderung ist ein Opt-in:** Ohne die neuen Flags sind Ergebnisse, Laufnamen und Checkpoints bitgleich zum Stand `HEAD` (per Test gegen `git show HEAD:` geprüft). Noch ist nichts davon auf dem Cluster gelaufen.

### 6.1 Was neu ist
| Punkt aus 5.4 | Umsetzung | Flag / Aufruf |
|---|---|---|
| 1. Kopplung gegen Init im Benchmark trennen | `TsvecSvgd(kernel='none')` = TSVEC-Schritt ohne Kernel (exakt N Ein-Partikel-Schwärme), `BatchedTsvecSvgdTorch(kernel=…)`; neue Methoden im Stresstest `<init>_gn`, `<init>_b10`, `selfsup*`; Replay derselben Runden mit anderem Refiner | `run_stress_test.py --methods selfsup_gn,…`; `replay_round_convergence.py --refiner tsvec_gn\|tsvec_b10\|tsvec_b100` (nur 2D-Pipelines, Ausgabe `<method>__<refiner>.db`) |
| 2. Diversität im Kernel-Maß | `curve_kernel_diversity()` in `ergodic_energy_torch.py`: TSVECs fester Kernel exp(−d²/0.05) im Zeitmittel auf den **gerenderten** Kurven, Hinge-Strafe oberhalb k_max. Nicht skaleninvariant (Test). | selfsup: `--diversity_mode curve_kernel --kernel_k_max 0.5` |
| 2. `SOLVER_T=128` | war schon als `--solver_T` vorhanden, Default bleibt 100 | `--solver_T 128` |
| 3. Start-Conditioning | `SelfSupervisedParticleGenerator(start_cond=True)`: Start über `StartEmbedding` in die FiLM-Zeitkonditionierung, CP0 hart auf den Start gesetzt; `SelfsupPlanner` liest `start_cond` aus dem Checkpoint | `--start_cond` |
| 5. Restdichten | `residual_targets.py`: zufälliger Teilpfad, Abdeckungskarte (Sensorradius 0.06), Ziel × (1 − 0.9·Abdeckung), Start am Pfadende | `--residual_frac 0.5 --residual_strength 0.9` |
| 6. Unrolling (pathwise, GN) | `solver_unroll.py` (`SolverUnroll`): N differenzierbare TSVEC-Schritte ohne Kernel (Gauss-Newton mit TSVEC-Präkonditionierer und relativer Dämpfung), float32 auch unter bf16-Autocast, STE-Clip, Gradient-Checkpointing; Verlust = mittlerer Spektralfehler über die Schritte 1…N. Eingebaut in **CFM+ErgLoss** (auf x̂₁, mit derselben tᵖ-Rampe wie ErgLoss) und in selfsup. | CFM: `--erg_unroll_steps 8 --erg_unroll_weight 630`; selfsup: `--unroll_steps 8 --unroll_weight 300` |
| 8. Auswertung | `analyze_refiner_variants.py`: Stresstest (geplant + gefahren, It. bis 1.1 × β1-Endniveau, Endverhältnis) und Replay (best/sel, err25/err100-Verhältnis), Abbildungen `stress_anytime.png`, `replay_traces.png` | `python analyze_refiner_variants.py` → `results/refiner_variants/` |

Laufnamen-Marker: selfsup `_T128`, `_DIVKER-k0.5`, `_STARTC`, `_RESID0.5-s0.9`, `_UNROLL-s8-w300`; CFM `_UNROLL-s8-w630` (+`-K…`, falls K≠10). Die Checkpoints tragen die Opt-in-Einstellungen als Schlüssel.

Nebenbei behoben (beides Lücken der Checkpoint-Rotation im selfsup-Runner): Nach dem `_final.pt` blieb der letzte `_ep####.pt` liegen (`nach_endstand` fehlte), und ein fortgesetzter Lauf bekam einen neuen Zeitstempel und damit einen neuen Laufnamen. Jetzt übernimmt er den Zeitstempel des Checkpoints, wie `flow_matching_runner_start.py`.

### 6.2 Gewichte (kalibriert am vorhandenen selfsup-Checkpoint, 8 Trainingsformen, K=8, T=128)
- Energie je Kandidat 0.34 (ergodisch 0.31, Glättung 0.04). Kandidatenähnlichkeit k̄ je Ziel 0.86–0.98, Hinge-Strafe bei k_max 0.5 im Mittel 0.44.
- Diversität: |∇E| / |∇Strafe| = 7.5 → Gewicht 2 gibt der Abstoßung etwa ein Viertel des Energie-Zugs (das alte Gewicht 10 bezog sich auf den skaleninvarianten Reward und ist nicht übertragbar).
- Unroll selfsup: Fehler nach 8 Schritten 7.1e-4, |∇E| / |∇Unroll| = 626 → Gewicht 300 (= ergodisches Gewicht in der Energie, ½·600) gibt etwa das 0.48-Fache des Energie-Gradienten.
- Unroll CFM: Gewicht 630 = `lambda_erg`, der Unroll-Term geht also mit demselben Faktor ein wie ErgLoss. Im CPU-Smoke (D64, 1 Epoche) lag er bei 1.2e-2 gegen 1.8e-2 ErgLoss.

### 6.3 Tests
- Neu `test_solver_unroll.py`, **12/12 grün**: Unroll-Schritt = `TsvecSvgd(kernel='none')`; `kernel='none'` = Ein-Partikel-Schwärme; Default-Kernel = committeter Solver (β 1 und 100, `torch.equal`); Gradient gegen finite Differenzen; Pin + Checkpointing ändern die Gradienten nicht; float32 unter bf16-Autocast; ErgLoss-Default bitgleich zu `HEAD`; Kurvenkernel = TSVEC-Kernel; selfsup-Generator/-Verlust-Defaults bitgleich; `start_cond` + neue Terme; `residual_batch`; `SelfsupPlanner` lädt den alten Checkpoint.
- Bestehende Tests weiter grün (`test_ergodic_energy_port`, `test_sinkhorn_metric`, `test_svgd_iters_reward`, `test_compare_svgd_variants`, `exploration/common/test_tsvec_svgd`, `test_svgd_inference`, `test_workspace_obstacles`).
- Smokes (CPU): Stresstest mit `selfsup,selfsup_gn,selfsup_b10,lintsvec_gn`; Replay `2d/selfsup --refiner tsvec_gn` (1 Mission: GN erreicht das β1-Endniveau nach 24–54 statt 71–406 It., Endfehler 0.11–0.31 statt 0.19–0.40); selfsup-Runner mit allen neuen Flags (Kurven starten am Start); CFM-Runner mit Unroll (1 Epoche, Checkpoint mit `erg_unroll_*`-Schlüsseln, Rotation korrekt).

### 6.4 Bereitliegende Jobs (synchronisiert, **nicht** abgeschickt)
| Skript | Inhalt | Dauer |
|---|---|---|
| `evaluation_full_matrix/run_job_solver_gn.bash` | Stresstest-Pläne, 11 Methoden (selfsup unter β1/β10/β100/Adam/GN; unet630, dit630, lintsvec unter β10/GN), gepaart zu `L40`/`L40_solver` → `results/stress_test_L40_solver_gn/` | ~3–4 h, rtx3090 |
| `evaluation_full_matrix/run_job_round_convergence_refiner.bash` | Array 0–8: Replay der gespeicherten Runden mit `tsvec_gn` (selfsup 2d/2d_obst/stress_active, unet630 2d_obst/stress_active, lintsvec 2d_obst/stress_active) und `tsvec_b10` (selfsup 2d/2d_obst) | je ≤ 8 h, Scavenger möglich |
| `run_job_selfsup_v2.bash fix` | selfsup neu: T128 + Kurvenkernel-Diversität (w2, k_max 0.5) + Start-Conditioning + 50 % Restdichten | ≤ 2 Tage |
| `run_job_selfsup_v2.bash unroll` | wie `fix` + Unroll (8 Schritte, w300) | ≤ 2 Tage |
| `run_job_start_unroll.bash` | unet630-Konfiguration (λ630, 180 Epochen, 25 Kopien) + Unroll (8 Schritte, w630) | ≤ 2 Tage |

Reihenfolge-Empfehlung: zuerst die beiden Auswertungs-Jobs (Punkt 1, ohne Training). Fällt GN im Benchmark geplant **und** gefahren so deutlich aus wie in 5.2, ist die Iterationszahl von `selfsup` erklärt, und die Trainingsläufe müssen gegen `selfsup_gn` antreten, nicht gegen `selfsup` unter β1.

### 6.5 Offen
- ~~Sun FM-Stein~~ erledigt, siehe 6.6.
- k̄ der Init-Schwärme von `unet630`/`dit630` ist noch nicht gemessen (die Stresstest-DBs speichern keine Init-Kandidaten). Das entscheidet, ob die Kurvenkernel-Diversität auch für CFM+ErgLoss relevant ist.
- Unroll-Laufzeit auf der GPU ist geschätzt (+20–40 %), nicht gemessen.
- Ob der Unroll-Term unter dem Start-Pin (CP0 fest) und mit Hindernissen dasselbe bringt, zeigt erst der Benchmark; `SolverUnroll` kennt keine Hindernisse.

### 6.6 Erste Ergebnisse (Stand 2026-12-10, 16:15)
Jobs: `268778` Stresstest (fertig, 11 × 252 Pläne), `268779_[0-8]` Replays (1 und 2 fertig, 0 und 3 von Scavenger unterbrochen und sauber neu eingereiht, 4–8 wartend), `268780`/`268781` selfsup v2 (nach ~2.3 h bei Epoche 480 bzw. 443 von 500), `268782` CFM+Unroll (395 s/Epoche, also ~20 h; unet630 brauchte 340–440 s/Epoche, der Unroll-Term kostet damit kaum Zeit). Auswertung: `evaluation_full_matrix/results/refiner_variants/summary.md`.

**Sun FM-Stein (`268729`):** Plateau 0.242 gegen 0.102 bei TSVEC β1, erreicht das Benchmark-Niveau also nie. Rebound 1.79 und Störungsverstärkung 81 wie TSVEC β1, Gradienten-Übereinstimmung für τ bei null (cos 0.004), 3.9 ms pro Schwarm-Iteration auf der CPU. Als Refiner bzw. Unroll-Solver keine Option.

**Stresstest, geplant gegen gefahren (Median, 1000 It.):**

| Init | Refiner | geplant @1000 | gefahren @1000 | E_truth |
|---|---|---|---|---|
| selfsup | β1 / β10 / β100 / Adam / GN | 0.362 / 0.082 / 0.062 / 0.048 / **0.036** | 4.22 / **2.74** / 3.47 / 3.53 / 3.72 | 4.11 / **2.67** / 3.40 / 3.41 / 3.66 |
| unet630 | β1 / β10 / β100 / Adam / GN | 0.266 / 0.054 / 0.048 / 0.028 / **0.021** | 3.02 / 2.39 / 2.40 / **2.33** / 2.65 | 3.01 / 2.37 / 2.34 / **2.28** / 2.56 |
| dit630 | β1 / β10 / β100 / Adam / GN | 0.313 / 0.071 / 0.057 / 0.031 / **0.025** | 3.28 / **2.45** / 2.64 / 2.48 / 3.02 | 3.21 / **2.38** / 2.58 / 2.40 / 2.97 |
| lintsvec | β1 / β10 / β100 / GN | 0.535 / 0.140 / 0.137 / **0.025** | 4.82 / 3.40 / 3.62 / **2.72** | 4.78 / 3.29 / 3.55 / **2.69** |

Lesart:
1. **Geplant gewinnt GN überall deutlich** (5.2 bestätigt sich mit Start-Pin): Fehler 10–21× unter β1.
2. **Gefahren gewinnt GN nur bei der linearen Init.** Bei den Netzen ist er zwar besser als β1, aber schlechter als β10, β100 und Adam (unet630 2.65 gegen 2.33–2.40). GN treibt den geplanten Spektralfehler (K=10) am weitesten herunter, das übersetzt sich aber nicht in den gefahrenen Pfad. Das ist dieselbe Warnung wie in 5.3 (Fallstrick 3), nur in die andere Richtung: Die geplante Metrik allein reicht nicht.
3. **Jeder Refiner ohne volle Kopplung schlägt β1 gefahren**, bei allen vier Inits. Der beste gefahrene Wert hängt von der Init ab: β10 für selfsup und dit630, Adam für unet630, GN für lintsvec.
4. **selfsup bleibt gefahren das schwächste Netz**, auch mit dem besten Refiner (2.74 gegen 2.33 bei unet630).
5. Messgröße: `its_to_benchmark_end` ist im Stresstest wenig aussagekräftig, weil β1 hier zurückprallt (geplant 0.20 bei It. 109, 0.36 bei It. 1000). Die Schwelle 1.1 × β1-Endwert ist dadurch locker, und alle Varianten erreichen sie früh.

**Replays (bisher 2 von 9):** 2D selfsup mit β10: bestes Kandidat-Niveau nach 61 statt 249 It., aber nur 75 % der Runden erreichen es, Endfehler gleich (Verhältnis 0.96). 2D mit Hindernissen, selfsup mit GN: 15 statt 24 It., Endfehler 0.37 × β1, in 100 % der Runden besser. Gefahrene Größen fehlen im Replay (es spielt nur die Planung nach).

Folge für die Trainingsläufe: Der Unroll-Term optimiert die geplante Spektral-Metrik unter GN-Dynamik. Nach Punkt 2 ist offen, ob das gefahren hilft; die Bewertung der neuen Checkpoints muss gefahren erfolgen und gegen `<init>_b10` bzw. `<init>_adam` antreten, nicht nur gegen β1.

### 6.7 Alle Läufe fertig (Stand 2026-12-12)
Alle Jobs sind ohne Fehler beendet. Replay-Tasks 0, 3, 4 und 5 wurden mehrfach von Scavenger unterbrochen und haben jeweils an der richtigen Mission weitergemacht. Ihr letzter Start dauerte nur ~27 s („350 missions already …, 0 to do“), danach war alles gespeichert.

**Replays, alle 9 (nur geplante Größen):**

| Pipeline | Init | Refiner | It. bis Niveau (gewählt), β1 → neu | Endfehler / β1 | besser in % der Runden |
|---|---|---|---|---|---|
| 2d | selfsup | β10 | 356 → 120 (nur 74 % erreichen) | 0.96 | 57 |
| 2d | selfsup | GN | 356 → 43 | 0.60 | 98 |
| 2d_obst | selfsup | β10 | 31 → 43 | 0.66 | 96 |
| 2d_obst | selfsup | GN | 31 → 22 | 0.37 | 100 |
| 2d_obst | unet630 | GN | 14 → 11 | 0.31 | 100 |
| 2d_obst | lintsvec | GN | 250 → 70 (73 % erreichen) | 0.40 | 99 |
| stress_active | selfsup | GN | 243 → 32 | 0.52 | 99 |
| stress_active | unet630 | GN | 54 → 16 | 0.47 | 99 |
| stress_active | lintsvec | GN | 150 → 35 | 0.20 | 98 |

GN ist in jeder Pipeline geplant schneller und landet tiefer. β10 bringt geplant wenig. Die Replays messen aber nur die geplante Größe, und der Stresstest (6.6) zeigt, dass dieser Vorsprung bei den Netzen gefahren nicht ankommt.

**Trainingsläufe (nur Trainingsmetriken, noch keine Bewertung):**

| Lauf | Ende | Bemerkung |
|---|---|---|
| selfsup v2 `fix` (`268780`) | E 400 → 0.54, ksim 0.51 → 0.41 | Kandidaten bleiben verschieden (alter Lauf: ksim 0.96) |
| selfsup v2 `unroll` (`268781`) | E 0.60, ksim 0.43, unroll 0.154 → 1.2e-3 | Unroll kostet etwas E und Vielfalt |
| CFM + Unroll (`268782`, 180 Ep., 19 h 46 min) | cfm 0.387, Sinkhorn-erg 1.29e-3, unroll 3.4e-3 → 7.2e-4 | unet630-Referenz bei Ep. 40: cfm 0.376, erg 7.65e-4; Unroll-Lauf bei Ep. 40: 0.428 / 1.44e-3 |

Beim CFM-Lauf konkurriert der Unroll-Term mit dem Sinkhorn-Term: bei gleicher Epoche ~1.9× höherer Sinkhorn-Fehler und ~14 % höhere CFM-Loss. Das Referenzlog (`lam630-183458`) reicht nur bis Epoche 45, ein Endwert-Vergleich fehlt. Ob der Unroll-Term TSVEC tatsächlich schneller konvergieren lässt, ist aus dem Training nicht ablesbar, weil der Unroll-Wert der Referenz nie gemessen wurde.

Kleinigkeit: Die Holdout-Plots der start-konditionierten selfsup-Modelle planen vom Zentrum (0.5, 0.5) aus, weil `visualise_set` keinen Start übergibt. Das ist rein kosmetisch, der Planer im Stresstest liest `start_cond` aus dem Checkpoint.

**Noch offen, entscheidend:** gefahrener Stresstest mit den drei neuen Checkpoints, jeweils mit β1, β10, Adam und GN, gegen die Zeilen aus 6.6.
- selfsup: geht direkt über `--selfsup_ckpt` mit eigenem `--tag`.
- CFM + Unroll braucht einen eigenen Methodenschlüssel. Fallstrick: Das unet630-Muster `^(?!.*DIT)(?!.*DIFF).*LAMERG50` (`sample_annealed_mission_overview.NETS`, ebenso `net_zoo` lam630) passt auch auf den Unroll-Checkpoint, und `find_checkpoint` nimmt den neuesten Treffer in `transfer/`. Kopiert man ihn dorthin, ohne das Muster um `(?!.*UNROLL)` zu ergänzen, wird die unet630-Baseline stillschweigend ausgetauscht. Derzeit liegt er nur in `checkpoints/`, also ist nichts vertauscht.

**Vorbereitet (2026-12-12, noch nicht abgeschickt):** `evaluation_full_matrix/run_job_stress_new_ckpts.bash`, Array 0–2, `-C rtx3090`, je ~1–1.5 h:

| Task | Tag | Checkpoint | Methoden | Vergleich mit |
|---|---|---|---|---|
| 0 | `L40_selfsup_v2_fix` | selfsup v2 | selfsup, `_b10`, `_b100`, `_adam`, `_gn` | selfsup |
| 1 | `L40_selfsup_v2_unroll` | selfsup v2 + Unroll | dieselben fünf | selfsup |
| 2 | `L40_unroll630` | `unroll630` | `unroll630`, `_b10`, `_b100`, `_adam`, `_gn` | unet630 |

- Neuer Netz-Schlüssel `unroll630`, opt-in und nicht in den Default-Methoden. Er ist eingetragen in `sample_annealed_mission_overview.NETS`/`SETUPS`/`COMPARISON_ONLY`, in `run_exploration_comparison.METHODS`/`NETWORK_METHODS` und in `run_stress_test.PLAN_SOLVER_VARIANTS`.
- Die Muster für unet630, unet630_isvgd und lam630 schließen jetzt `UNROLL` aus. Geprüft: Mit der Unroll-Datei in `transfer/` löst unet630 weiter auf den Checkpoint vom 27.10. auf.
- Der Checkpoint liegt lokal und auf dem Cluster unter `transfer/2026-12-12_unroll/`. `plans.db` speichert den aufgelösten Dateinamen als `unroll630_ckpt`.
- `analyze_refiner_variants.py` benennt die selfsup-DBs per `PATH::selfsup=selfsup_v2` um. Neu ist die gepaarte Tabelle „neu gegen Vorgänger“ beim selben Refiner (Iteration 0 = rohe Init und Iteration 1000, geplant, gefahren, E_truth), Datei `stress_new_vs_old.csv`.
- Lokaler Smoke (2 Formen, 20 It., CPU) lief für alle zehn Methoden durch.

Nebenbefund, nicht behoben: Im Viewer (`exploration/common/net_zoo.py`) passt das lam630-Muster `^(?!.*DIT).*LAMERG50` auch auf den Diffusions-U-Net (`DIFF-v_LAMERG50`). `resolve()` nimmt den neuesten Treffer, deshalb lädt „U-Net, λ=630“ im Viewer derzeit den Diffusions-Checkpoint vom 28.10. Die Auswertung ist nicht betroffen, sie nutzt `NETS` mit `(?!.*DIFF)`.

### 6.8 Ergebnis Stresstest der neuen Checkpoints (Job `270805`, 2026-12-12)
Alle drei Tasks liefen ohne Fehler durch (39, 40 und 68 min), je 5 Methoden × 252 Pläne. Die geladenen Checkpoints stehen in der meta-Tabelle der jeweiligen `plans.db`. Auswertung: `results/refiner_variants/summary.md` und `stress_new_vs_old.csv`.

Gepaarter Vergleich neu gegen Vorgänger beim selben Refiner: pro Form der Mittelwert des log-Verhältnisses über die 2 Varianten, davon der Median, Wilcoxon über 126 Formen.

**unroll630 gegen unet630**
- *Geplant* besser am Anfang: rohe Init ×0.77 (76 % der Formen besser, p<0.001). Der Vorsprung hält bis etwa 25 Iterationen (GN, ×0.80 bei It. 1–7) bzw. 50–100 (β10, Adam). Nach 1000 Iterationen gleich, bei β10 sogar ×1.08 schlechter (p=0.03). Der Unroll-Term tut also genau, wofür er trainiert wurde.
- *Gefahren* kein Gewinn: rohe Init ×0.95 (n.s.). Bei β1 und Adam zwischen 15 und 50 Iterationen sogar schlechter (×1.09–1.18, p≤0.025). Nach 1000 Iterationen mit β10 und Adam ×1.08 schlechter (p=0.02), mit β1 und GN n.s.
- Die gefahrene Pfadlänge ist gleich (Median 3.52 gegen 3.62 bei β1, 2.67 gegen 2.66 bei GN), daran liegt es nicht.

**selfsup v2 gegen selfsup**
- Rohe Init besser: geplant ×0.87, gefahren ×0.88 (63 % der Formen, p<0.001). Gefahren bleibt v2 in den ersten ~25 Iterationen bei allen Refinern besser (×0.75–0.89).
- Mit Kernel-Kopplung (β1, β10) konvergiert v2 *geplant* ab ~15 Iterationen deutlich langsamer: ×1.35–1.97, nur 7–20 % der Formen besser. Ohne Kopplung (GN) ist es gleich. Lesart: Verschiedene Kandidaten bremsen sich im TSVEC-Kernel gegenseitig. Der alte Generator lieferte fast identische Kandidaten (ksim 0.96), bei ihm wirkte die Kopplung kaum.
- Endstand nicht besser. β10 gefahren 2.74 → 3.10 (×1.08, p=0.025), die übrigen Refiner n.s.

**selfsup v2 + Unroll gegen selfsup:** rohe Init geplant ×0.85, aber gefahren nicht besser (Median 10.6 gegen 8.7). Unter GN, also der Dynamik, auf die der Term trainiert wurde, kaum Vorsprung vor v2 `fix` (It. 4: 1.90 gegen 1.98). Endstand mit GN gefahren ×1.14 schlechter (p=0.007).

**Bester gefahrener Endstand je Init (Median, 1000 It.):** unet630 2.33 (Adam) ≈ unroll630 2.34 (Adam) < dit630 2.45 (β10) < lintsvec 2.72 (GN) < selfsup 2.74 (β10) < selfsup v2 + Unroll 2.88 (β10) < selfsup v2 3.10 (β10/β100/Adam).

**Fazit:** Beide Ansätze verbessern das, worauf sie optimiert wurden: die geplante Spektral-Metrik am Anfang bzw. die rohe Init. Keiner verbessert den gefahrenen Endstand. Das bestätigt 6.6: Die geplante Metrik (K=10) ist als Trainingsziel für schnellere Konvergenz ungeeignet, solange sie nicht mit dem gefahrenen Ergebnis zusammenhängt. Geplant und gefahren nutzen dieselbe Metrik (K=10, dasselbe Ziel `phi_k10`, `sample_annealed_mission.py` Z. 320–336). Der einzige Unterschied ist die Zeitparametrisierung: Geplant zählt der B-Spline mit seiner eigenen, variablen Geschwindigkeit, also mit Verweilzeit in dichten Regionen. Gefahren wird die Kurve aufs Budget gestutzt und mit konstanter Geschwindigkeit neu abgetastet. Die Stutzung spielt kaum eine Rolle: Nur 1–4 % der Endpläne sind länger als das Budget 4 (unet630 2 %, unroll630 1 %, `_gn` 1 % / 4 %, `_adam` 2 % / 3 %). Die Lücke zwischen geplant und gefahren ist damit praktisch die Geschwindigkeits-Parametrisierung. Was GN bzw. der Unroll-Term geplant gewinnen, ist zum großen Teil Verweilzeit (langsam in dichten Regionen), die bei konstanter Fahrgeschwindigkeit verloren geht. Die naheliegende Konsequenz wäre, im Unroll- bzw. Refiner-Ziel mit der Bogenlängen-Abtastung zu rechnen (oder die Geschwindigkeit zu regularisieren). Das ist aber eine Änderung am Solver-Ziel und braucht vorher eine Entscheidung.
