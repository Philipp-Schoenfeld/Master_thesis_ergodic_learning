# Formfamilien und Fehlerfälle (#122) · Nichtautorprüfung #136

**Explorativ freigegeben.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Codex hat vorher Texte und Code korrigiert und diese Prüfung vorbereitet. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- 160 RMDT90-Familienkontraste direkt aus `missions.csv` nachgerechnet, größte Abweichung 8,9·10⁻¹⁶.
- Häufigkeiten stimmen: VAL 2 vorzeitige Enden und 45 Rückfälle, CONF25 3 und 31.
- `organic` hat je Panel nur vier Dichten. Alle p-Werte `dit630` gegen `tsp_fill` liegen bei mindestens 0,25, die Intervalle sind breit (Adam 100, CONF25: 3,07 [0,75; 9,80]). Die Schwäche ist ein Muster, kein gesicherter Effekt.
- Die vier Fehlerklassen hängen von ihrer Reihenfolge und den gewählten Schwellen ab. Sie sind keine nachgewiesenen Ursachen.
