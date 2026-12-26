# W8-Diagnose des Backbone-Screenings · Nichtautorprüfung #136

**Nach Korrekturen explorativ freigegeben.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- Trainingstabelle, Verlustkorrelationen, Rangkonkordanz und geprüfte Verhältnisse zu BB0 stimmen mit den CSVs überein. Pareto-Front und Metrik-Konflikt habe ich nur gelesen. Nachgeholt mit Korrekturen in [#141](leftovers_141_r1.md).
- Jedes Backbone hat einen Trainingslauf. Aussagen über Ursachen sind zu Hinweisen abgeschwächt.
- Den höchsten späten `erg`-Verlust hat BB7, nicht die U-Nets. Diese liegen über allen Aufmerksamkeits- und SSM-Netzen.
- Falsch war, dass ständiges Clipping die Schrittweite auf die Richtung normiert. Der Trainer nutzt AdamW, das den Gradienten je Parameter skaliert.
- Die Dämpfung 1 − 1/√3 setzt unabhängige Abweichungen der drei Stände voraus. Das ist nicht geprüft.
