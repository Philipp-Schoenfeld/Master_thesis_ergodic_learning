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
- 2026-12-19 · Claude Code · Evidenzkarte nur als Schreibtisch-Prüfung; Status „bestätigt“ heißt „in der Quelle so belegt und nicht widersprochen“, nicht unabhängig repliziert · W0a soll billig sein, Prüfungen sind in der RQ3-Liste geplant · sofortige Re-Analysen (verschoben auf W3/W5 nach der Bibliothek mit Read-only-Zugriff und Statistik)
- 2026-12-19 · Claude Code · Primärer RQ1-Endpunkt soll eine Belief-Rekonstruktionsgröße sein, E_truth nur sekundär (Vorschlag für W0c) · gpgoal gewinnt E_truth bei klar schlechtestem belief_rmse (C29), E_truth belohnt also Ausbeutung · E_truth primär (Kontinuität mit alten Berichten)
- 2026-12-19 · Claude Code · `pytest` fehlt im Repo-venv; neue Tests mit `unittest` (laufen unter beiden). Empfehlung an W2a: `pip install pytest` ins venv als einzige Paketinstallation zulassen (reine Testabhängigkeit, ändert keine Numerik; Auftrag §7.4 verlangt `python -m pytest`) — Entscheidung trifft W2a und protokolliert sie · alle Tests als unittest schreiben (geht immer) · andere Interpreter (haben ebenfalls kein pytest)
- 2026-12-19 · Claude Code · Archiv-DB-Inventar über `research_2026_12/inventory_archive_dbs.py` mit `file:...?mode=ro`; `shards/` übersprungen (244 Teil-DBs, deren Inhalt in den zusammengeführten DBs steckt) · Auftrag §3a.12 · Kopie auf Platte (unnötig, ro-URI reicht, Test belegt keinen Schreibzugriff)
- 2026-12-19 · Codex · W0b trennt 16 Strahlen für reine Solverzeiten von einem dit630-Vorschlag samt Verfeinerung, da sich Kandidatenzahl und Vorverarbeitung auf die Kosten auswirken. Pilotmissionen nur zur Kapazitätsplanung. Wegen Einzelmessungen und wachsendem GP zunächst 50 % Reserve und Neukalibrierung bei voller Rundenzahl. Frühere Messverzeichnisse und veröffentlichte CSV bleiben bei weiteren Läufen erhalten.
