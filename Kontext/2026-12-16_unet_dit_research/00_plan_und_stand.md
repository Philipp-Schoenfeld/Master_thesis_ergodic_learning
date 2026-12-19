# U-Net/DiT-Forschungsanalyse (3 Agenten) — Plan und Stand

Auftrag (2026-12-16, Philipp): U-Net- und DiT-Modelle hinterfragen (Architektur, Conditioning, Training),
umfangreiche SOTA-Recherche, Stärken/Schwächen, gemeinsames Ergebnis von Claude Code, Antigravity und
Codex. Darf mehrere Sessions dauern. Basis: vorhandene Analyse
`Kontext/2026-12-15_collab_docs/analysis_2026-12-15_learning_models_deep_dive.md` (wird überprüft,
nicht übernommen) und die Ergebnisse von Phase 0–2 (`Kontext/2026-12-16_analyse_letzte_24h.md`).

## Arbeitsteilung

| Track | Agent | Inhalt | Ausgabe |
|---|---|---|---|
| A | Antigravity (research) | Literatur-/SOTA-Recherche, 8 Themenblöcke | `peer_outputs/A_antigravity_literature.md` |
| B | Codex (coding) | Code-Audit, Prüfung der alten Behauptungen, Experimentplan | `peer_outputs/B_codex_code_audit.md` |
| C | Claude Code | eigene Recherche (Web), Code-/Daten-Messungen, Synthese | `C_claude_notes.md`, `01_synthese.md` |
| D | alle | Kreuz-Review der Synthese (max. 2 Runden) | `peer_outputs/D_*` |

Prompts liegen in `prompts/`. Projektweite Peer-Timeouts wurden über `.peer.json` im Repo-Wurzelverzeichnis
angehoben (`ask_s` 3000 s, `review_s` 1500 s), weil Recherche-Antworten länger als 10 Minuten brauchen.

## Stand (2026-12-17, ~10:45)

- [x] Track A, B, C fertig
- [x] Synthese v2 → v3 (`01_synthese.md`)
- [x] Antigravity-Stellungnahme zu den Dissensen: alle 6 Auflösungen akzeptiert, Ergänzungen eingearbeitet
- [x] Antigravity-Review der Synthese, Runde 1 (Stop-Hook): 3 major, 2 minor, 1 nit — alle eingearbeitet
- [x] Codex-Review der Synthese, Runde 1 (2026-12-17, `peer_outputs/D_codex_review_r1.json`): revise,
      4 major + 3 minor — alle in v3 eingearbeitet (vorab festgelegtes Stufe-A-Protokoll, Auswahlregel,
      volles Budget mit Seeds in Stufe B, B6-Eval-Sampling, B1-Akzeptanz nach Rauschen, MAC-Erklärung als
      Hypothese, Architektur-Priorität als Entscheidung). Runde 2 (Verifikation) steht noch aus.
- [x] Stufe-A-Code in `thesis_architecture/evaluation_full_matrix/stageA_model_probes/`:
      `sampler_variants.py` (gecachter Sampler, Äquivalenz zum Produktionssampler geprüft: Geschwindigkeit
      ~1e-6 relativ, Bahn <= 2e-5), `run_stageA_probes.py` (A1/A2 + P1/P2), `a0_augmentation_clipping.py`,
      `a3_latency.py`, `a5_grad_norms.py`, `analyze_stageA.py` (vorab festgelegte Statistik + Abbildungen)
- [x] A0 (Clamping je Formfamilie): `results/a0_clipping.json`
- [ ] A1/A2 Entwicklungslauf (25 Formen x 2 Modelle x (48 Screening-Konfigurationen + 3 µ-Eingriffe)): läuft
      (Neustart 2026-12-17 nach Codex-Diff-Review R1; Teilstand des ersten Laufs archiviert als
      `results/stageA_dev_v1_partial.csv`)
- [ ] A3 Latenz, A5 Gradientennormen: Skripte getestet, laufen nach dem Hauptlauf (GPU-Konkurrenz vermeiden)
- [ ] Bestätigungslauf auf `val_flat` (24 Dichten), Ergebnisdokument `02_stufeA_ergebnisse.md`, Result-Review
- [ ] A4 (Hindernisführung) noch nicht begonnen

Codex-Diff-Review R1 des Stufe-A-Codes (2026-12-17): 4 major + 3 minor, alle gültig und behoben —
P1/P2-Gesamtzeit enthält jetzt Rendern und Auswahl; feste CSV-Spalten mit Prüfung beim Fortsetzen,
Rohläufe (`--no_refine`) in eigener Datei; ODE-Referenz-Cache über stabilen Eingriffsnamen statt
Objekt-ID (der alte Schlüssel konnte bei µ-Eingriffen Referenzen vertauschen); Screening jetzt volles
Raster 3 Integratoren x 4 Budgets x 4 CFG-Einstellungen = 48 je Modell; P2 auch mit M = 1;
Auswertung trennt Datensätze; Sampler lehnt verschiedene Partikelwolken ab. Regressionstests:
`test_stageA_probes.py`.

Protokollabweichung (im Ergebnisdokument offenlegen): Bestätigungssatz `val_flat` statt LM-`val`, weil
LM-`val` dieselben Basisformen wie der Entwicklungssatz hat (in A0 geprüft). P2 wählt das beste der M
verfeinerten Kandidaten nach E_arclen gegen das bekannte Ziel, P1 den Rohkandidaten nach E_param.

## Wiederaufnahme in neuer Session

1. Diese Datei lesen, dann `01_synthese.md`.
2. Stufe-A-Ergebnisse: `thesis_architecture/evaluation_full_matrix/stageA_model_probes/results/`; Auswertung mit
   `python analyze_stageA.py --csv results/stageA_dev.csv --tag dev` (venv im Repo). Der Lauf setzt bei
   Abbruch fort (vorhandene Zeilen werden übersprungen).
3. Codex-Review Runde 2 der Synthese:
   `peer_cli.py review-plan --to codex --from claude --file 01_synthese.md --round 2
   --previous peer_outputs/D_codex_review_r1.json --response "<was geändert wurde>"`.
