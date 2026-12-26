# Adaptive Abbruchregeln (W6-Reserve #4) · Nichtautorprüfung #136

**Nach Korrekturen explorativ freigegeben.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- Keine der 14 Zellen je Budget und keine der 140 Zeilen des Schwellen-Sweeps erfüllt das Kriterium. Die Tabellenwerte für CONF25 stimmen.
- Bei K = 100 laufen die Netze im Mittel 76–92 % der Schritte. Die frühere Angabe 76–87 % galt nur für CONF25.
- Die 5-Schritt-Kontrolle umfasst fünf Formen mit `dit630` und `ray`. Beide starken Fehlabbrüche betreffen `ray`. `tsp_fill` war nicht dabei.
- Die Monotonie-Wache für TSVEC mit β = 1 senkt den Fehler gegenüber dem Endstand bei 1.000 Schritten deutlich. „Kostenlos“ und „zwingend“ sind gestrichen: Die Zusatzbewertung ist nicht gemessen, und ein kurzes festes Budget fehlt als Vergleich.
