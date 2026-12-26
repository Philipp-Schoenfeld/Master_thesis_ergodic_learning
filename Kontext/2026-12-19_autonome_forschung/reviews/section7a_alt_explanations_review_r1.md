# Alternative Erklärungen (#126) · Nichtautorprüfung #136

**Nach einer Textkorrektur explorativ freigegeben.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Codex hat vorher Texte und Code korrigiert und diese Prüfung vorbereitet. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- 24 Startvergleiche: kleinstes p = 0,089, größtes |ρ| = 0,245. Längenverhältnisse und Werte bei ähnlicher Rundenlänge stimmen.
- Codex hatte RMDT90 für vorzeitig beendete Missionen auf den gemeinsamen Horizont 60 korrigiert. Betroffen sind nur Zeilen mit `ak old500@0`. Die Abweichungen zur früheren Reproduktion passen dazu.
- Korrigiert in 08 §13.4: Der Rundenlängenunterschied der angeglichenen Hälfte beträgt für `old500` auf CONF25 0,165 und liegt damit nicht im genannten Bereich 0,04–0,08.
- Die Auswertung beschreibt Zusammenhänge. Eine kausale Vermittlung ist nicht belegt.
