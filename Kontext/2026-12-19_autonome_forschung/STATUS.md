# Status: autonome Forschung (3 Agenten)

Branch: `research/autonomous-2026-12` · Auftrag: `00_auftrag_spec.md` · Entscheidungen: `decisions.md`

## Stand 2026-12-19, 11:12 MEZ (Codex, W0b)

- W0a und W0b fertig. Als Nächstes W0c mit Forschungsplan und unabhängiger Prüfung in W0d.
- W1–W2 und W3–W7 offen. Keine laufenden Rechnungen. 52,7 GiB frei auf C: bei Messbeginn.
- 42 Messzeilen in 166 s, vier lokale Tests bestanden. Einzelmessungen zur Planung, Review offen.
- 900 Vier-Runden-Missionen mit sechs Methoden und beiden Kerneln kosten geschätzt 73,5 Minuten.
  Längere Missionen separat kalibrieren. Details und TSVEC-Warnung in `bench/README.md`.

## Stand 2026-12-19, nachmittags (Claude Code, Session W0a)

| Arbeitspaket | Stand |
|---|---|
| W0a Evidenzkarte, RQ3-Liste, Daten- und Checkpoint-Inventar | **fertig** (`01_evidence_map.md`) |
| W0b Rechenzeit-Benchmark (Codex) | als Nächstes |
| W0c Forschungs- und Rechenplan | danach |
| W1 Related Work, W2 Aufräumen | offen |
| Laufende Rechnungen | keine |

Neueste Befunde aus der Evidenzkarte (Schreibtisch-Prüfung, noch ohne neue Läufe):
- **Fast alle Headline-Zahlen der Roadmap stammen aus dem Setting mit bekanntem Ziel.**
  - Das gilt für „25 It. schlagen lintsvec@500 auf 30 % kürzeren Bahnen“ und für „0 It. 15× besser“.
  - Die „15×“ vergleichen mit der *unoptimierten* Geraden. Gegen eine informierte Init (`tsp_fill`) sind es nur ~2×.
  - Für Active Sensing (blind) gibt es noch keinen sauber gepaarten Vergleich bei gleicher Strecke mit beiden Kerneln.
- **Das Ergebnis „lintsvec-Vorsprung = Budget-Artefakt“ ist nur teilweise haltbar.**
  - Bei Strecke 4,0 pro Runde: Gleichstand.
  - Bei 5,0 pro Runde: Die Netze sind auf dem Cluster 9 % schlechter (signifikant). Lokal war der Unterschied nicht
    signifikant.
  - `tsp_fill` schlägt die Netze bei 4,0.
- **unet2 erreicht dit630 nach 20 Epochen nur nach 200 Adam-Iterationen** (Median E_arclen 0,104 vs 0,105).
  - Roh ist unet2 1,8× schlechter, nach 20 Iterationen 1,6× schlechter.
  - Grundlage: 1 Seed, Dev-Formen.
- **Die Metrik bestimmt das Ranking.** gpgoal gewinnt E_truth und verliert die Belief-Rekonstruktion. Der primäre
  Endpunkt für RQ1 muss deshalb die Belief-Rekonstruktion sein.
- **Daten:** 80 Archiv-DBs speichern pro Runde Belief-Gitter (μ, σ als 64×64) und die gefahrene Bahn, zusammen
  ~120 000 Runden. Damit lassen sich die Belief-Änderung (KL) und der Fehler zur Wahrheit ohne GPU nachrechnen. Nicht
  gespeichert sind Messwerte und GP-Hyperparameter.

Probleme:
- **Im Repo-venv fehlt `pytest`.** Neue Tests sind deshalb mit `unittest` geschrieben. Ob `pytest` nachinstalliert
  wird, entscheidet W2a (siehe `decisions.md`).
- `selfsup_3d` und `selfsup_v2_fix` liegen nicht lokal.

## Stand 2026-12-19 (Claude Code, Start)

- Relay-Autonomie-Modus gebaut: Auto-Fortsetzen statt Blockieren, Warten auf lange Läufe ohne Tokens, automatischer
  Push dieses Branchs. Die Regeln für alle drei Agenten sind installiert.
- Auftrag geschrieben; Agenten starten mit W0 (Evidenzkarte, Forschungsplan), W1 (Related Work) und W2 (Aufräumen).
- Antigravity hat bis ca. 2026-12-22 kein Wochenkontingent. Bis dahin arbeiten Claude Code und Codex.
