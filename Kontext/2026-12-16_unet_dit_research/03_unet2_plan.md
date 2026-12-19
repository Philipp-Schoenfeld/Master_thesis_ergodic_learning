# U-Net v2 („unet2“) — Ablauf und Arbeitsteilung

Auftrag (Philipp, 2026-12-17): Das U-Net mit allen Erkenntnissen der Analyse überarbeiten. Es ist heute
~1,6–1,7× langsamer als der DiT (16 Kandidaten × 16 Schritte, CFG 2: ~450–500 ms gegenüber ~290 ms) und hat
mehr als doppelt so viele Parameter (87,5 M gegenüber 40,0 M), ohne klar besser zu sein. Codex übernimmt Design
und Umsetzung (Reasoning „high“), Antigravity und Claude Code prüfen in Feedbackschleifen.

## Ziel und Abnahmekriterien

- Latenz beim Sampling unter `dit630`, Parameter ≲ 40 M, Qualität (E_arclen roh und nach P1-Verfeinerung) mindestens
  gleich `dit630` beim gleichen Trainingsrezept.
- Konditionierungs-Cache als Teil der Architektur (Partikel-Kodierung und K/V einmal pro Plan); der
  Produktionssampler nutzt ihn, alte Checkpoints bleiben bitgleich (bis auf Gleitkomma-Reihenfolge).
- Hauptvariante ändert nur die Architektur (Rezept, Daten, Loss, Sampler gleich) → saubere Zuordnung für die
  Arbeit; Extras (Multi-Skalen-RFF, globales Dichte-Merkmal …) hinter Flags, standardmäßig aus.
- Alte Checkpoints laden unverändert; `--backbone unet2` wird in Runner, Checkpoint-Metadaten und allen Ladern
  erkannt.

## Phasen

| Phase | Wer | Inhalt | Ausgabe |
|---|---|---|---|
| E1 Design | Codex (high, nur lesend) | Kritik, 2–3 Entwürfe mit Parametern/MACs/Latenz, Empfehlung, Datei-Plan, Testplan, Trainingsprotokoll | `peer_outputs/E_codex_unet2_design.md` |
| E2 Design-Review | Antigravity (Literatur/SOTA), Claude Code (Architektur, Messdaten aus Stufe A/A3) | max. 2 Runden, Dissense offen ausweisen | `peer_outputs/E_*_review_*.md` |
| E3 Umsetzung | Codex (high, Schreibrecht nur in eigenem Git-Worktree) | Modul, Runner-Flag, Lader, Cache-API im Sampler, Tests | Branch `unet2` |
| E4 Code-Review | Antigravity + Claude Code | Diff-Review, Tests lokal ausführen, Äquivalenz alter Checkpoints | max. 2 Runden |
| E5 Pilot lokal | Claude Code (RTX 2070 SUPER) | gleiche Update-Zahl für unet2, dit, altes unet; Latenz + Stage-A-Harness | explorativ |
| E6 Volles Training | Cluster, **nur auf Philipps ausdrückliche Anweisung** | 180 Epochen, 2–3 Seeds je Variante | kausale Aussage |

Grundlage für Codex: `01_synthese.md` (A1–A5, K1–K3, S1), Stufe-A-Zwischenstand, eigenes Audit
`peer_outputs/B_codex_code_audit.md`, Literatur `peer_outputs/A_antigravity_literature.md`.
Auftrag: `prompts/E_codex_unet2_design.md`.

## Stand

- 2026-12-17: E1 gestartet (Codex, `codex exec -c model_reasoning_effort="high" -s read-only`).
- Codex-Review des Auftrags (Stop-Hook R1): zwei gültige Befunde, Auftrag korrigiert, nachdem E1 schon lief →
  in E2 als verbindliche Korrektur an Codex zurückgeben: (1) **kein GAP der Partikel, auch nicht in
  Nebenpfaden**; globale Zusammenfassung nur über gelernte Attention-Aggregation; (2) `sampler_variants.py`
  muss vor der Legacy-Erkennung über die neue Cache-API dispatchen, plus Stage-A-Smoke-Test gegen den
  Produktionssampler (gleiches Rauschen, gleiche CFG).
- 2026-12-17 ~11:20: E1 fertig (`peer_outputs/E_codex_unet2_design.md`, 2146 Zeilen). Empfehlung Kandidat B:
  25→13→25, Breite 384/512, 3 Transformer-Blöcke im Bottleneck, 5 Partikel-Cross-Attentions, 20,1 M Parameter,
  8,0 G MACs pro gecachter CFG-Auswertung (DiT 21,3 G); Latenzprognose 170–230 ms (ungeprüft).
- E2 Runde 1 läuft: Claude-Review `peer_outputs/E_claude_review_r1.md` (revise: B1 GAP-Momente raus, B2
  Harness-Dispatch + Smoke-Test, M1 Latenz-Gate mit untrainierten Modellen inkl. DiT-6 vor jedem Training,
  M2 Kernel-Zahl/Layout + fusionierte CFG über konstanten Null-Cross-Attention-Ausgang, M3 adaLN-Zero wie DiT,
  M4 wenige Flags); Antigravity-Review (SOTA) → `peer_outputs/E_antigravity_review_r1.md`.
- E2 Runde 1 fertig: Antigravity BLOCK (`peer_outputs/E_antigravity_review_r1.md`): Momente = GAP; Latenz
  launch-gebunden → gebündelte CFG (B = 32) schon in v1, weniger Layout-Wechsel; DiT-6 in P0/P1; vier
  Repo-Lücken (dynamische Position, weights_only, run_str/Rotation, `--precision` für Turing). Stop-Hook-Codex
  prüfte mein Review: 11 Befunde, alle gültig, eingearbeitet (u. a. Null-Init-Regel → Gate `1 + g(c)`;
  LM-`val` überlappt Dev komplett (24/24 Grundformen) → Bestätigung bleibt `val_flat` (0/12); DiT-6 nur
  Kontrolle, kein Veto; altes U-Net bleibt im Pilot; Snapshots außerhalb der Rotation; vierter Lader
  `test_ias_logo_pipeline.py`).
- E2 Runde 2 läuft: Codex (high, nur lesend) überarbeitet mit verbindlichen Entscheidungen
  (`prompts/E2_codex_unet2_revision.md`) → `peer_outputs/E2_codex_unet2_design_v2.md`.
- E2 abgeschlossen (~11:45): Codex-Entwurf v2 (`peer_outputs/E2_codex_unet2_design_v2.md`, 19,8 M Parameter,
  7,3 G MACs pro gecachter CFG-Auswertung, drei CFG-Modi, sequenzmajores Layout). Antigravity Runde 2: APPROVE.
  Claude Runde 2: approve unter Bedingung „zwei Inkremente“ (`peer_outputs/E_claude_review_r2.md`, inkl. Nachtrag
  nach Stop-Hook-Prüfung: expliziter P0-Preset, Cache-Owner-Token, FP16-Replay mit Obergrenze, konsistente
  Notfall-Sicherung, old500 = startkonditioniert ohne Inpainting).
- E3a läuft (~11:50): Codex (high, workspace-write) im Worktree `../unet2-worktree`, Branch `unet2`
  (Junctions `transfer/` und `thesis_architecture/checkpoints/` → Haupt-Checkout, nur lesen; Stufe-A-Ordner
  und Recherche-Ordner hineinkopiert). Auftrag `prompts/E3a_codex_unet2_impl.md`, Bericht →
  `peer_outputs/E3a_codex_impl_report.md`, Log `.collab/codex_unet2_e3a.log`. Danach: Diff-Review, Tests,
  P0a-Latenz-Gate auf der GPU (nach Ende von Stufe A).
- ~11:55 Codex-Limit erreicht (Reset 15:05) nach dem Modell-Modul `flow_matching_cond_particles_unet2.py`.
  Rückfall laut Rollenmatrix: Claude Code hat E3a fertiggestellt (Sampler-Zweig, Stufe-A-Harness `cfg_mode`/
  `kv_storage`, `a3_latency.py --untrained`, Tests). CPU-Tests: test_unet2 11/11, test_unet2_cache 7/7,
  test_unet2_integration 3/3, bitgleiche Legacy-Regression 3/3, test_stageA_probes 6/6. Parameter und MACs
  exakt wie Spezifikation. Diff-Review E4 Runde 1: Antigravity (läuft); Codex-Review nach 15:05.
- ~12:45 E4 (Antigravity) abgeschlossen: Teil 1 (Modell, Sampler, Stufe-A-Harness) APPROVE mit 3 kleinen
  Befunden (behoben); Testdateien REVISE mit 12 Befunden (u. a. Regression an Pre-Change-Commit 38fa187a
  gepinnt, Heun-Pinning-Spion, constant- vs. split-Aufrufzählung, TF32 im GPU-Test) → alle behoben,
  Runde 2 APPROVE ohne Befunde. CPU-Tests: 11/11, 8/8, 3/3, Legacy 3/3. Offen: Codex-Review nach 15:05.
- ~13:00 Stufe A Dev-Screen fertig (2550 Zeilen, `results/stageA_dev_summary.md`): kein Sampler-Kontrast nach Holm
  signifikant; unet630 1,7× langsamer als dit630 (511 vs. 296 ms) ohne Qualitätsgewinn (P1-Median 0,127 vs. 0,105);
  beide Modelle nutzen µ (konstante / permutierte / Einheitsgewichte: Medianverhältnis 1,7–3,5× schlechter
  roh, 1,23–1,63× nach 200 P1-Iterationen).
- ~14:30 **P0a bestanden** (RTX 2070 SUPER, untrainiert, 16 Samples, Euler NFE 16, CFG 2, 10 Formen):
  unet2 144,9 ms, Kandidat A 140,8, DiT-6 163,2, DiT-12 301,7 → Verhältnis 0,48. P0b: fusionierte CFG
  (split/constant) unet2 ≈ 84–87 ms, DiT-12 185–206 ms. C09 auf der GPU bestanden (FP16 max abs 1,7e-3).
  Kernel-Profil unter Windows nicht verfügbar (kein CUPTI) → Skript meldet jetzt „n/a“ statt 0.
  Ergebnisse im Worktree: `stageA_model_probes/results/e2_p0_primary.json`, `e2_p0_systems.json`, `e2_c09_gpu.log`.
- ~15:25 E3b läuft: Codex (high, workspace-write, `approval_policy=never`) — Teil 1 Review des E3a-Diffs
  (→ `peer_outputs/E3b_codex_e3a_review.md`), Teil 2 Trainingsinkrement (Auftrag `prompts/E3b_codex_unet2_training.md`,
  Log `.collab/codex_unet2_e3b.log`).
- ~16:30 E3b fertig (Codex): E3a-Review mit 5 Befunden (alle behoben), Trainingsinkrement (Runner `--backbone unet2`,
  MatchedTrainer mit Mikrobatches/FP16-Replay/EMA/Snapshots, `particle_model_factory.py`, vier Ladestellen,
  Manifest, `p0_train_throughput.py`, Tests T01–T07, I03–I12). Eigene Prüfung: CPU-Tests grün, GPU T06/T07 + C09 grün
  (unet2-Trainingsschritt ~1,2 GB), Legacy-Loss unverändert (Generatoren default None, fp32_aux default aus).
  Befund: `test_unet2_integration.py` stürzt sporadisch nativ ab (3 von 9 Läufen, Access Violation an wechselnden
  Stellen: torch-MHA, JAX, nach Checkpoint-Speichern).
- Antigravity-Review E3b (Produktionscode) Runde 1: REVISE — 3 major (GPU-Deepcopy pro Schritt als Rollback ~1,4 GB
  beim alten U-Net; Resume nach Mitte-Epoche überspringt Rest/Scheduler versetzt; Manifest-Race), 2 minor, 1 nit;
  alle gegen den Code geprüft und gültig. Teil 1 (Factory, Lader, Registry, Loss) ohne wesentliche Befunde.
- ~16:45 E3c läuft: Codex behebt die Befunde (Deferred-Interrupt statt Deepcopy u. a.) und untersucht den Absturz
  (Auftrag `prompts/E3c_codex_fix_round.md`, Log `.collab/codex_unet2_e3c.log`). Danach: Antigravity Runde 2, P0c, P1.
- Stop-Hook-Prüfung des E3c-Auftrags: 2 gültige Lücken (Meilenstein-Snapshot bei verzögertem Abbruch; Manifest-Veröffentlichung
  nicht idempotent / verwaiste Sperrdatei) → als verbindlicher Nachtrag A/B in `prompts/E3c_codex_fix_round.md`, geht als
  Folgerunde an Codex, sobald E3c fertig ist.
- ~17:10 E3c: Codex hat Befunde 1–6 behoben und den sporadischen Absturz aufgeklärt (NVIDIA-Hilfs-DLL
  `nvdxgdmal64.dll` wird bei `CUDA_VISIBLE_DEVICES=-1` von torch geladen und wieder entladen, während ein Treiber-Thread
  noch läuft → Access Violation; nur CPU-Testprozesse betroffen, nicht echtes GPU-Training; Test-Abhilfe: DLL im
  Testprozess geladen halten), dann Limit (Reset 20:21, kein Bericht). Die Absturzsuche erzeugte die Windows-Fehlerdialoge,
  die Philipp gesehen hat → Tests unterdrücken Fehlerdialoge jetzt per SetErrorMode.
  Claude Code: Nachtrag A/B umgesetzt (verzögertes Signal erst nach Meilenstein-Snapshot/Checkpoint, OS-gebundene
  Manifest-Sperre, idempotente Veröffentlichung + Manifest-Reparatur, Abgleich beim Resume; Tests I10/I05/I14 angepasst,
  I15 neu). Ergebnis: CPU 11/11, 8/8, 3/3, 5/5, Stage-A ok, Integration 14/14 in 10 Läufen in Folge; GPU T06/T07 2/2.
  Antigravity Runde 2 läuft; P0c (Trainingsdurchsatz, 4 Modelle × fp32/fp16 × Mikrobatch 8–64) läuft auf der GPU.
- ~17:40 Antigravity-Quote erschöpft (Reset in 117 h) nach 1/3 Teilen von Runde 2 (Factory, Lader, Registry,
  test_unet2: approve). Runner + Integrationstests in Runde 2 von unabhängiger Claude-Reviewer-Sitzung geprüft:
  APPROVE, alle 6 Befunde behoben, keine neuen. Offen: Codex-Prüfung des Nachtrags A/B (von Claude Code geschrieben)
  nach 20:21 (`.collab/unet2_e3b_r2_review_goal.md`). P0c läuft.
- ~17:15 **P0c** (RTX 2070 SUPER, Mini-Batch 256, LM630, Sekunden pro Update FP32/Mikro 64): unet2 0,315,
  DiT-6 0,370, DiT-12 0,647, altes U-Net 1,298 (Spitzenspeicher 1,7 / 1,9 / 3,1 / 3,9 GB). FP16 bringt bei Mikro 64
  ~35 % (unet2 0,200), braucht aber anfangs mehrere Replays (Skalenkalibrierung). `results/e3b_p0_training.json`.
  Budget nach §6.5: U_max = ⌊9000 / 2,63⌋ = 3422 → 1998 Updates je Modell, FP32, Mikro 64, Snapshots 333/666/1332/1998.
- ~17:30 Kurztest des P1-Skripts (2 Updates je Modell) für alle vier Modelle grün; Vorbereitung ~6,5 min je Lauf
  (Dichtegitter). **P1 gestartet** (`stageA_model_probes/run_p1_pilot.sh`, Ausgaben `pilot_checkpoints/e3b/`,
  `evaluation_snapshots/e3b/manifest.json`), erwartete Dauer gut 2 h.
- ~19:05 **P1 fertig** (alle 4 Modelle 1998 Updates; unet2 9,6 min, DiT-6 11,5, DiT-12 20,4, altes U-Net 41,8 min).
  Dev-Auswertung (raw an 4 Meilensteinen + EMA bei 1998): `results/e3b_p1_dev.csv`, `e3b_p1_dev_ema.csv`, Abbildung
  `results/e3b_p1_learning.png`, Ergebnisdokument `04_unet2_pilot_ergebnisse.md`. Kurz: unet2 lernt früh am schnellsten
  (bei 666 Updates signifikant besser als beide DiTs), bei 1998 kein auflösbarer P1-200-Unterschied; bei gleicher
  Trainingszeit klar vor DiT-12 und altem U-Net, aber **nicht vor DiT-6** (1332 Updates in 7,7 min → 0,151; 1998 in 11,5 min → 0,156
  vs. unet2 0,159) → ~~nach §6.7 ist DiT-6 ernsthafte Alternative~~ (korrigiert 12-18, siehe unten). Ergebnis-Review: Antigravity-Quote erschöpft, Codex ab 20:21 → review-result dann.
- 2026-12-18 10:36 **P2 gestartet** (`stageA_model_probes/run_p2_extend.sh`): alle vier P1-Läufe ab 1998 bis 13 320
  Updates (20 Epochen) fortgesetzt, Snapshots 3996/6660/9990/13 320; P1-Endstände gesichert in
  `pilot_checkpoints/e3b_p1_final_backup/`. Erwartet ~8 h (unet2 ~1 h, DiT-6 ~1,2 h, DiT-12 ~2 h, altes U-Net ~4 h).
- 2026-12-18 **Codex-Ergebnis-Review P1 (Runde 1, REVISE, alle Punkte geprüft und gültig)** → `04` korrigiert:
  kein Vergleich „bei gleicher Trainingszeit“, sondern Checkpoint-Budget (jeweils letzter Snapshot innerhalb 578 s:
  unet2 0,159, DiT-6 0,151, DiT-12 0,218, altes U-Net 0,296); **DiT-6 = vielversprechender Kandidat, Äquivalenz
  ungeklärt**, die §6.7-Bedingung ist formal nicht erfüllt (DiT-6 ist auf allen Geschwindigkeitsmaßen langsamer);
  Fragmentierungs-Erklärung für den Speicher des alten U-Nets gestrichen (Spitze schon bei Update 1: 7,12 GB);
  EMA-Nachteil beim alten U-Net unsicher (1,12 [0,96, 1,64]); Inferenz-Verhältnisse als reine Sampling-Zeit
  gekennzeichnet, P1-gesamt 0,78× DiT-12 / 0,66× altes U-Net / 0,97× DiT-6; Rundungen; Wilcoxon auf Log-Verhältnissen.
- 2026-12-18 **Runner-Nachtrag A/B nach Codex-Review** (Runde 1 BLOCK, 11 Punkte; Runde 2: 9 erledigt, 2 neue
  blockierende Punkte, beide gültig und danach behoben): Meilenstein-Checkpoint vor Snapshot-Veröffentlichung,
  Init-Prüfsumme in der Lauf-ID (bei Resume aus dem Checkpoint übernommen), Gewichtsprüfung bei idempotenter
  Veröffentlichung und beim Resume auf gleichem Update, frischer Neustart eines Laufs mit Snapshots wird abgelehnt,
  Epochen-Meilensteine gemeldet, Manifest-Reparatur je Variante, Abbruchsignal vor Visualisierung, Namen > 6 Ziffern,
  MAC-Zähler mit Fourier-Projektion. Entwickelt in `unet2-dev` (Kopie nur mit .py-Dateien, temporäres git), weil P2 den
  Worktree-Runner importiert; **Übernahme in den Worktree nach P2**. Tests CPU: Integration 15/15, unet2 11/11,
  Cache 8/8, Training 5/5; Mutationsprüfung: alle 10 Sicherungen werden von Tests erkannt. Die zwei Korrekturen nach
  Runde 2 hat kein Peer mehr gesehen (Zwei-Runden-Grenze). Ergebnis-Review P1: Codex Runde 2 APPROVE.
