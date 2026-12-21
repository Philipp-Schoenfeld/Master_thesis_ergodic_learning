# Review W8.3c (#50): w8_confirm.py und eingefrorene Vergleichspanels

Prüfer: Claude Code (Nichtautor von `w8_confirm.py`/`test_w8_confirm.py`, die Codex geschrieben hat), 21.12.2026.
Autor des neuen Erzeugungspfads `w8_frozen_panel.py`: Claude Code (dieser Teil braucht später ein Nichtautor-Review,
siehe unten).

**Urteil: freigegeben mit Korrekturen.** Die Bestätigungslogik entspricht 06_w8_plan.md §4.6–4.7. Der fehlende
Erzeugungspfad für die 75 externen Zeilen ist jetzt gebaut und auf der CPU geprüft.

## Geprüft gegen den Plan

| Punkt | Plan | Code | Ergebnis |
|---|---|---|---|
| Primärfamilie F8 | k ≤ 4 Kandidaten gegen BB0, je Form Seedmittel, Wilcoxon über 25 Formen, Cluster-Bootstrap-KI, Holm über k | `unit_means` (Mittel über Seeds 42/43/44), `comparisons` (Wilcoxon nur für Basis BB0 und Q, Holm über diese Zeilen) | korrekt |
| Externe Vergleiche | dit630, old500, selfsup nur deskriptiv, außerhalb Holm | p bleibt leer für eingefrorene Basen | korrekt |
| Downstream-Regel §4.7 | KI < 1 gegen dit630 auf Q_conf | `downstream = ci['hi'] < 1` nur für Basis dit630 und Metrik Q | korrekt |
| Panelidentität | gleiche Paarung, Snapshot u119880, Gewichte ema0.9999, volle Budgets 25/200 | `read_panel` prüft Trainingsfingerprint, Paarungstext, Gitter-Hashes, Schritte/CFG, Snapshot-SHA, `validate_panel` | korrekt |
| Vollständigkeit | alle Kandidaten × Seeds × 25 Formen | `unit_means` lehnt fehlende/doppelte Formen und Läufe ab | korrekt, getestet |

## Befunde

- **C1 (major, behoben): Erzeugungspfad fehlte.** `--frozen` erwartete eine Datei, die niemand erzeugen konnte.
  Neu: `research_2026_12/w8_frozen_panel.py`. Er ruft `eval_w8.prepare_targets` und `eval_w8.evaluate_shape`
  unverändert auf (keine Kopie), damit Starts (Seed 42), Teilchen (Seed 100+i), Rauschen (1000+i), Auswahl nach
  E_arclen/E_param, Adam 25/200, Best-of-M und alle Spalten exakt der Harness-Definition entsprechen. Nur der Sampler
  ist modellspezifisch (über einen zur Laufzeit registrierten Formulierungsnamen `frozen_stageA`, ohne Änderung an
  `w8/*.py`):
  - dit630: Stage-A-Sampler `sampler_variants.sample` (Euler 16, CFG 2,0), Startpunkt in jedem Schritt eingesetzt
    (`start_inpaint`).
  - old500: derselbe Sampler. Der Start wirkt nur über die FiLM-Starteinbettung, Kontrollpunkt 0 wird nach der
    Integration auf den Start gesetzt.
  - selfsup: ein Vorwärtsschritt `model(z = x0, Teilchen)` mit denselben 16 Rauschtensoren. Der registrierte
    Checkpoint hat keine Startkonditionierung und ignoriert den Start. Kontrollpunkt 0 wird auf den Start projiziert
    (Stufe S1 aus P10). Das gilt genauso für jeden Harness-Kandidaten, dessen Kontrollpunkt 0 gleich dem Start ist.
    Der Startfehler vor der Projektion steht in `start_err_untouched`.
  - Zusätzlich je Form ungetimt: Vergleich mit dem Harness-Sampler `formulations.cfm_sample` auf denselben Eingaben
    (`sampler_max_diff`, Kontrollpunkte 1–24).
- **C2 (minor, behoben):** `--frozen` akzeptierte jede CSV mit passenden Spalten. Neu prüft `load_frozen` das
  Manifest des Panels: Art `w8_frozen_panel`, kein Smoke, CONF25, Paarungstext, Gitter-Hashes, 16 Kandidaten,
  16 Schritte, CFG 2,0. Dazu 75 Zeilen und Budgets 25/200.
- **C3 (minor, behoben):** Die F8-Ausgabe hatte keine Herkunftsangabe. Neu ist `inputs.json` mit den SHA-256 der Auswahl,
  der Vergleichsdatei und des Codes, den Laufordnern und dem Git-Stand.
- **C4 (minor, offen, nur Hinweis):** Der Wilcoxon-Test nutzt absolute Differenzen x − y, das KI aber Verhältnisse x/y.
  Formen mit großem E_arclen dominieren damit den Test. Die Präregistrierung (§4.6) legt die Skala nicht fest. Die
  primäre Analyse bleibt unverändert. Im Bericht #36 soll zusätzlich der Wilcoxon-Test auf log(x/y) als
  Sensitivitätsanalyse stehen. Weichen die Ergebnisse ab, wird das berichtet.
- **C5 (Hinweis):** Arithmetisches Seedmittel. Das entspricht „Mittel über die Seeds“ in §4.6. Kein Handlungsbedarf.

## Messungen (CPU, Smoke mit Budget 5/10, CONF25)

| Modell | Form | start_mode | Startfehler unberührt | sampler_max_diff | E_arclen roh (ausgewählt) |
|---|---|---|---|---|---|
| dit630 | conf_U0411 | inpaint_all_steps | 0 | 1,1e-5 | 0,355 |
| dit630 | conf_U0414 | inpaint_all_steps | 0 | 1,4e-5 | 0,379 |
| old500 | conf_U0411 | film_start_then_projected_cp0 | 0,056 | 5,2e-6 | 1,706 |
| selfsup | conf_U0411 | projected_cp0_start_ignored | 0,345 | 0 | 0,688 |

Die old500-Zeile ist in zwei getrennten Prozessen bitgleich (außer der Zeitmessung). Gecachter Stage-A-Sampler und
Harness-Sampler stimmen auf 6e-5 überein (Float-Rundung, gecachte gegen ungecachte Konditionierung).

**Umgebungsbefund:** Auf der CPU bricht der Lauf unregelmäßig mit einer nativen Windows-Zugriffsverletzung in
`nn.Linear` (MKL-GEMM) ab, meist im ungecachten old500-Vorwärtsschritt. Gleicher Code und gleiche Eingaben laufen
isoliert durch. Das ist derselbe bekannte, nicht deterministische Fehler wie beim BB8-Backward auf der CPU. Der
eigentliche Lauf ist für die GPU vorgesehen. Er ist fortsetzbar, weil fertige Zeilen übersprungen werden.

## Tests

Aus `thesis_architecture` mit `CUDA_VISIBLE_DEVICES=-1`, `OMP/MKL_NUM_THREADS=1`:
`../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider research_2026_12/tests/test_w8_frozen_panel.py research_2026_12/tests/test_w8_confirm.py`
→ 6 bestanden (31 s). Abgedeckt sind die selfsup-Projektion und die Rauschpaarung, die Harness-Metriken über
`evaluate_shape`, die Sampler-Gleichheit dit630 gegen Harness (echter Checkpoint, atol 1e-4) und die Schutzprüfungen
in `load_frozen` (Smoke, falsches Gitter, fehlende Zeile).

## Offen

- Der GPU-Lauf für die 75 Zeilen gehört zu #35 (eine GPU-Aufgabe zur Zeit, geschätzt 30–60 min):
  `../.venv/Scripts/python.exe -m research_2026_12.w8_frozen_panel --out ../Kontext/2026-12-19_autonome_forschung/w8/frozen_conf25`
  Danach `w8_confirm --frozen ../Kontext/2026-12-19_autonome_forschung/w8/frozen_conf25/rows.csv`. Die
  Vergleichszeilen hängen nicht vom Volltraining ab und können laufen, sobald die GPU frei ist.
- Zu `w8_frozen_panel.py` steht noch ein Nichtautor-Review aus (Codex oder Antigravity). Bis dahin gelten die externen
  Vergleiche als „Review ausstehend“. Sie sind ohnehin nur deskriptiv.
