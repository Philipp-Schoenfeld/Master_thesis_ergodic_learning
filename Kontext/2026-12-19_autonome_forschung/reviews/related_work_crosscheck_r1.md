# W1d · Unabhängiger Literatur-Gegencheck (`03_related_work.md`)

- **Prüfer:** Antigravity (Nichtautor von W1a/W1b [Claude Code] und W1c [Codex])
- **Datum:** 2026-12-24
- **Prüfgegenstand:** `Kontext/2026-12-19_autonome_forschung/03_related_work.md`, `related_work_check/W1c_verification.md`, Abgleich gegen `99_abschlussbericht.md` §7 sowie unabhängige Websuche zu 2025/2026-Literatur (ICLR, ICML, NeurIPS, RSS, ICRA, IROS, T-RO, T-ASE, arXiv)
- **Urteil:** **`approve` (mit eingepflegten Ergänzungen: 5 neue verifizierte 2025/2026-Quellen, 10/11 `?`-Zellen in §6.4 geklärt, Stand-Abgleich 24.12.2026)**

---

## 1. Gesamturteil und Neuheitsprüfung

1. **Quellenintegrität:** Keine erfundenen Literaturangaben gefunden. Die Struktur der Trennung zwischen Arbeitsbericht (`03_related_work.md`) und Prüfregister (`W1c_verification.md`, 82 `[W]`-Einträge plus 23 ergänzende Proceedings-/Buch-Links) ist nachvollziehbar, und der explizite Verzicht auf einen „erstmals“-Anspruch (§2.3, §6.4) ist methodisch korrekt.
2. **Neuheitslücke unabhängig bestätigt:** Eine unabhängige Webrecherche am 24.12.2026 über die Abfragen
   - `("ergodic coverage" OR "ergodic search" OR "ergodic exploration") ("flow matching" OR "diffusion" OR "amortized" OR "neural policy") 2025 OR 2026`,
   - `("informative path planning" OR "active sensing") ("flow matching" OR "diffusion model" OR "generative") robotics 2025 OR 2026`,
   - `("warm start" OR "warm-start" OR "seeding") "trajectory optimization" ("flow matching" OR "diffusion") robotics 2025 OR 2026`
   fand weiterhin **keine** Arbeit, die gleichzeitig (i) ein ergodisches Ziel, (ii) einen über wechselnde Zielverteilungen amortisierten generativen B-Spline-Prior, (iii) nachgelagerte Stein-Verfeinerung und (iv) belief-getriebene Neuplanung im Active Sensing verbindet.
3. **Grenzen:** Auch diese Gegenprüfung ist keine vollständige systematische Literaturrecherche über alle geschlossenen Verlagsdatenbanken; sie deckt jedoch fünf relevante 2025/2026-Arbeiten auf, die in W1a–W1c fehlten, und klärt fast alle offenen `?`-Zellen der Positionierungstabelle (§6.4).

---

## 2. Befunde nach Schweregrad

### Major / wesentliche inhaltliche Ergänzungen

- **M1 · Fehlender nächster Nachbar für Belief-/Informations-Guidance im Active Search (§3.6, §6.3):**
  - **Sausar Karaf, Dmitrii Plotnikov, Alexey Kotcov & Dzmitry Tsetserukou**, *„SearchDiffusion: Information-Guided Diffusion Planning for Object Search“*, arXiv:2611.24375 (Nov. 2026) [W] https://arxiv.org/abs/2611.24375.
  - **Einordnung:** Stammt aus derselben Gruppe wie DIFF-IPPO (§3.6) und liegt methodisch noch näher an unserer V3-Belief-Guidance (§6.3): Ein Diffusionsplaner wird auf eine gelernte räumliche Utility-Karte konditioniert und während des Samplings informations- und geometriegeführt gesteuert (inkl. Quadruped-Realversuchen). Unterschied bleibt klar: Objektsuche/Detektion unter Sichtbarkeits-Utility statt ergodischer Verteilungsabdeckung, kein B-Spline-Prior, kein Stein-Warm-Start.
  - **Behandlung:** In `03_related_work.md` (§6.7 Nachtrag) aufgenommen.

- **M2 · Fehlende SOTA-Referenzen für Hindernis-/Sicherheits-Guidance bei Flow Matching (§6.1):**
  - **Jeongyong Yang, Seunghwan Jang & SooJean Han**, *„SafeFlowMatcher: Safe and Fast Planning using Flow Matching with Control Barrier Functions“*, ICLR 2026 (arXiv:2509.24243) [W] https://arxiv.org/abs/2509.24243.
  - **Kunpeng Liu, Boshi Zhang & Keyou You**, *„AegisFlow: Training-Free Non-Myopic Path-Safe Guided Flow Matching“*, arXiv:2610.39825 (Okt. 2026) [W] https://arxiv.org/abs/2610.39825.
  - **Einordnung:** Beide Arbeiten adressieren genau die Schwäche der in diesem Projekt verwendeten naiven Hindernis-Guidance auf verrauschtem `x_t` (C27 / `u_trap`-Fehlschlag in §6.1), indem sie CBFs bzw. nicht-kurzsichtige HJB-Barriere-Guidance entlang des gesamten generativen Flusses ohne Neutraining einsetzen. Sehr relevant für Diskussion und Ausblick zu E1.5/E2.3.
  - **Behandlung:** In `03_related_work.md` (§6.7 Nachtrag) aufgenommen.

- **M3 · Fehlender Nachbar für zeitliches Warm-Starting von Flow-Matching-Policies über Planungsrunden (§4.5, §5.2):**
  - **Sinjae Kang, Chanyoung Kim, Kaixin Wang, Li Zhao & Kimin Lee**, *„WarmPrior: Straightening Flow-Matching Policies with Temporal Priors“*, arXiv:2605.13959 (Mai 2026) [W] https://arxiv.org/abs/2605.13959.
  - **Einordnung:** Ersetzt den Standard-Gauß-Prior $\mathcal{N}(0, I)$ im Flow Matching durch einen zeitlich verankerten Prior aus vorherigen Aktionssequenzen, um Flusspfade zu begradigen. Komplementär zu unserem Ansatz (wir warm-starten den nachgelagerten Stein-Solver aus dem FM-Modell; WarmPrior warm-startet den FM-Quellprior über Runden) und unmittelbar anschlussfähig für mehrstufiges Active Sensing.
  - **Behandlung:** In `03_related_work.md` (§6.7 Nachtrag) aufgenommen.

- **M4 · Elf offene `?`-Zellen in der Positionierungstabelle (§6.4) ungeklärt:**
  - W1b ließ 11 Zellen in §6.4 mit `?` offen und markierte sie ausdrücklich als vor Übernahme zu prüfen.
  - Durch gezielte Quellenprüfung am 24.12.2026 wurden **10 von 11 Zellen** belastbar geklärt:
    - `Lee et al. 2024 (SVES)` / `Sirigiri et al. 2025`: **AS** `? → ●` (receding-horizon MPC mit GP-/Entropie-Belief-Updates bzw. aktiver Wahrnehmung in beiden Arbeiten demonstriert).
    - `Sun, Pinosky & Murphey 2025 (FM-Ergodik)`: **AS** `? → ◐` (Hauptbenchmarks auf statischen/Batch-Dichten; schneller geschlossener LQR-Kern erlaubt online Zielupdates, aber aktives Belief-Replanning ist nicht Hauptgegenstand).
    - `Li et al. 2026 (TSVEC)`: **Glatt** `? → ◐` (expliziter Glättungs-/Regularisierungsterm in der SE(3)-Zielfunktion, keine strukturelle B-Spline-Garantie).
    - `Aghazadeh et al. 2026 (Pushforward-CFM)`: **NB** `? → ◐` (No-Fly-Zones/Hindernisse als additive weiche Strafterme im Offline-Training), **Glatt** `? → ◐` (weiche Beschleunigungsgrenzen im Offline-Training, keine strukturelle Spline-Garantie).
    - `Idoko et al. 2026 (Flow-Opt)`: **Glatt** `? → ◐` (zentralisierte gemeinsame Optimierung + differenzierbarer Safety-Filter erzeugen glatte Bahnen, keine B-Spline-Ausgabe).
    - `DIFF-IPPO / AID / CDAS (2025/26)` (+ `SearchDiffusion 2026`): **NB** `? → ◐` (Budget-/Kostenbeschränkungen sowie Hindernis-/Kollisionsvermeidung über Masken, Guidance oder Strafterme), **Glatt** `? → ○` (diskrete Wegpunkt-/Aktionssequenzen ohne strukturelle Spline-Glattheit), **Schnell** `? → ◐` (iteratives Denoising, z. B. AID mit 20 Schritten und 4× Beschleunigung gegenüber autoregressiven Planern, kein Few-Step-Flow-Matching).
  - **Behandlung:** Positionierungstabelle §6.4 in `03_related_work.md` direkt aktualisiert (mit Hinweis, dass exakte Detailformeln für DIFF-IPPO vor Abgabe am PDF gegenzuprüfen bleiben).

### Minor / Klärungen und Aktualisierungen

- **m1 · Begriffliche Abgrenzung (wie „VITA“ in §4.4):**
  - **Leo Maxime Brunswic, Mateo Clemente, Rui Heng Yang, Adam Sigal, Amir Rasouli & Yinchuan Li**, *„Ergodic Generative Flows“*, ICML 2025, PMLR 267, S. 5649–5668 (arXiv:2505.03561) [W] https://arxiv.org/abs/2505.03561.
  - Verwendet „ergodisch“ im Sinne dynamischer Systeme für universelle generative Diffeomorphismen und belohnungsfreies Imitationslernen — **nicht** für räumliche ergodische Roboterabdeckung. In der Thesis kurz abgrenzen, damit keine Verwechslung mit „Ergodic Flow Matching“ entsteht.
- **m2 · Zeitstand der Empfehlungen in §3.8 und §6.6:**
  - §3.8 und §6.6 formulieren Empfehlungen im Futur („vor E1.1“, „W6 führt V1–V3 aus“). Inzwischen sind E1.4 (TSVEC/Sun im Active Sensing) und E1.8 (`gpmi1`/`gpmi4`) implementiert, unabhängig geprüft und in `gpu_sequence.ps1` eingereiht; W6 V1 ist geprüft verworfen (#77), V2 ausgewertet und vorläufig angenommen (ungeprüft), V3 eingereiht. Der historische Planstand bleibt unverändert erhalten; der neue Abschnitt §6.7 dokumentiert den Abgleich per 24.12.2026.
- **m3 · ML-Gutachter-Checkliste (§6.5) vs. W8-Architekturstudie:**
  - §6.5 merkt an, dass EMA fehlt und U-Net vs. DiT nicht neu trainiert wurden. Das gilt für die Bestandscheckpoints (`old500`, `dit630`, `unet630`), während der neue W8-Harness EMA und einheitliche Trainingsbedingungen über 9 Backbones und 14 Variantenachsen explizit umsetzt. Im Nachtrag §6.7 klar getrennt.
- **m4 · Sample-basierte Nicht-Fourier-Metrik (§1.2) weiterhin als wertvoller Robustheitscheck offen:**
  - §1.2 schlägt vor, die RQ2-Rangfolge zusätzlich mit einer sample-basierten Metrik (Sinkhorn/MMD via bestehendem `geomloss`/`ErgLoss`) gegenzuprüfen, um Fourier-Metrikartefakte auszuschließen. Das ist auf den gespeicherten RQ2-Trajektorien (VAL + CONF25) rein CPU-seitig nachholbar und wird als konkrete Robustheits-Folgeaufgabe vorgeschlagen.

---

## 3. Verifizierte Zusatzquellen (Web-Prüfung 24.12.2026)

| Status | Titel und Link | Autoren | Publikation / arXiv | Jahr |
|---|---|---|---|---|
| [W] | [SearchDiffusion: Information-Guided Diffusion Planning for Object Search](https://arxiv.org/abs/2611.24375) | Sausar Karaf, Dmitrii Plotnikov, Alexey Kotcov, Dzmitry Tsetserukou | arXiv:2611.24375 (cs.RO) | 2026 |
| [W] | [SafeFlowMatcher: Safe and Fast Planning using Flow Matching with Control Barrier Functions](https://arxiv.org/abs/2509.24243) | Jeongyong Yang, Seunghwan Jang, SooJean Han | ICLR 2026 / arXiv:2509.24243 | 2026 |
| [W] | [AegisFlow: Training-Free Non-Myopic Path-Safe Guided Flow Matching](https://arxiv.org/abs/2610.39825) | Kunpeng Liu, Boshi Zhang, Keyou You | arXiv:2610.39825 | 2026 |
| [W] | [WarmPrior: Straightening Flow-Matching Policies with Temporal Priors](https://arxiv.org/abs/2605.13959) | Sinjae Kang, Chanyoung Kim, Kaixin Wang, Li Zhao, Kimin Lee | arXiv:2605.13959 | 2026 |
| [W] | [Ergodic Generative Flows](https://arxiv.org/abs/2505.03561) | Leo Maxime Brunswic, Mateo Clemente, Rui Heng Yang, Adam Sigal, Amir Rasouli, Yinchuan Li | ICML 2025, PMLR 267, S. 5649–5668 | 2025 |
