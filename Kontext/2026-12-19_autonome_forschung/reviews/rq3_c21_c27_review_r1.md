# C21 bis C24 und C27 · Nichtautorprüfung #136

**Nach Korrekturen explorativ freigegeben.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- C21, C22 und C27: Die geprüften η²-Werte, Zeiten bis zur Schwelle, Zulässigkeiten und Hellinger-Kontraste stimmen mit den CSVs überein.
- C22 beruht auf acht Zielen. Nach Holm ist kein Vergleich signifikant (Minimum 0,0703). Bei TSVEC gegen `literature` ist auch p unbereinigt 0,148. „Beschleunigt alle 9 Löser“ ist abgeschwächt.
- C23: Mit `L⁴` ist kein Glattheitsverlust erkennbar, mit `L³` bleibt 1,13× (p_Holm 0,021). Der Faktor 1.150 gehört zu `linear_adam_bspline`, nicht zum gelernten Start.
- C24 beruht auf drei Zielen. Ich habe nur Text und Reproduktion geprüft, nicht die Einzelwerte. Nachgeholt in [#141](leftovers_141_r1.md): Die Aussage „monoton für alle vier Löser“ war beim Hellinger-Abstand falsch.
- C27: Auf `obstacles_dice6` schlägt kein Netz `lintsvec` oder `linadam` nach Holm beim Hellinger. Das gilt für dieses 2D-Archiv, nicht für das 3D-Archiv mit Hindernissen (siehe C30).
