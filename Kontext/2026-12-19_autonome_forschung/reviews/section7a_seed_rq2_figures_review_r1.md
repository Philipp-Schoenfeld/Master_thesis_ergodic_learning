# Seed-Stabilität und Abbildungen (#128) · Nichtautorprüfung #136

**Explorativ freigegeben.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Codex hat vorher Texte und Code korrigiert und diese Prüfung vorbereitet. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- Mediane ICC: H(60) 0,921 und 0,900, RMDT90 0,480 und 0,437, RQ2 0,511 und 0,571 (jeweils VAL und CONF25). Bei RMDT90 auf VAL fehlt eine Zelle, der Median läuft über die übrigen.
- Zehn Dreiergruppen aus S5: −3,33 bis +0,33, eine davon unbereinigt unter 0,05 (0,0407). Die Gruppen überlappen.
- Rangkorrelationen stimmen. Codex' Korrektur für vorzeitige Enden ist enthalten.
- Untersucht sind Starts und Missionsrauschen, keine Streuung über Trainingsläufe.
