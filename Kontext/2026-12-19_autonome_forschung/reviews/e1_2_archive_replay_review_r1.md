# Archiv-Replay E1.2 (#127) · Nichtautorprüfung #136

**Nach einer Ergänzung deskriptiv freigegeben.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Codex hat vorher Texte und Code korrigiert und diese Prüfung vorbereitet. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- 25.510 Läufe, 127.550 Runden, keine fehlenden Blobs, größte RMSE-Abweichung 1,91·10⁻⁵. Die Reproduktion weicht nur in der Laufzeitspalte ab.
- Alle Rangkorrelationen am Laufende (elf Datensätze) und die geprüften H-Werte bei D = 20 stimmen.
- Ergänzt in 08 §14.2: Auf dem Stress-Set liegen `tsp` und `tsp_fill` bei AK mit 0,391 vorn. Der Text nannte nur das dichte Feld dahinter. Bei `tsp_fill` liegt die Messdichte mit 12,9 je Einheit nahe am blinden Protokoll, bei `tsp` bei 30,5.
- Archiv und blindes E1.1 unterscheiden sich in mehreren Punkten zugleich. Die Abweichungen lassen sich keinem einzelnen zuordnen.
