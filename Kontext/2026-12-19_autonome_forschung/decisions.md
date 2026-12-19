# Entscheidungsprotokoll (autonomer Modus)

Format: Datum · Agent · Entscheidung · Begründung · Alternativen

- 2026-12-19 · Claude Code · Arbeit in-place im Haupt-Checkout auf Branch `research/autonomous-2026-12`
  statt in einem Relay-Worktree · Daten, Checkpoints und `.venv` liegen git-ignoriert nur im Haupt-Checkout;
  `main` bleibt unberührt · Worktree mit Verknüpfungen (Risiko beim Aufräumen des Worktrees), absolute Pfade.
- 2026-12-19 · Claude Code · Nur lokale Rechnungen, kein Cluster · Nutzeranweisung „nur lokal an diesem System“;
  Push des Branchs auf GitHub auf ausdrücklichen Wunsch („regelmäßig auf git hochladen“) · –
- 2026-12-19 · Claude Code · Plan-Review durch Codex (2 Runden): 13 Befunde aus Runde 1 alle angenommen und als
  verbindlicher Abschnitt 3a in den Auftrag geschrieben; der letzte Befund aus Runde 2 (Abschnitt 6 nannte die
  Implementierungs-Reviews nicht) wörtlich nach Vorschlag behoben, ohne dritte Runde (Anti-Schleifen-Regel) ·
  Belege: `.collab/log/20261219-020614-248_plan_codex.json`, `.collab/log/20261219-020718-208_plan_codex.json`
