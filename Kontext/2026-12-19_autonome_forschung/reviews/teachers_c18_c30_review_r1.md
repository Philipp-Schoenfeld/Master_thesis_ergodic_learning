# Lehrerdaten, `organic`, C18 und C30 · Nichtautorprüfung #136

**Nach Korrekturen explorativ freigegeben. Die frühere Aussage zu C30 war in einem Teil falsch.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- **C30.** Der Bericht schrieb, in keiner der vier Zellen schlage ein Netz `lintsvec` oder `tsp_fill`. Das gilt für `flat3d`. Auf `flat3d_dice6` mit RBF liegen `dit630` (p_Holm 0,021), `unet630` (0,031) und `dits_old` (0,0091) beim Hellinger vor `lintsvec`, und `dits_old` liegt bei E_truth vor `tsp_fill` (0,043). Umgekehrt schlägt `lintsvec` dort alle Netze bei E_truth. 05 und 99 sind korrigiert.
- **C18.** Ohne Kürzung bleibt `lintsvec` bei E_truth vor `unet630@25` und `dit630@25`, bei `belief_rmse` vor `old500@0`. Das fehlte. `selfsup@0` liegt nach Holm in zwei von drei Maßen vorn. Die Kürzung auf gleiche Länge benachteiligt Pfade, die für eine größere Länge geplant wurden.
- **`organic`.** Das Trainingsungleichgewicht passt zum Muster, ist aber nicht als Ursache belegt (n = 4, p ≥ 0,25, `gmm` roh bei N = 1 ebenfalls schwächer).
- **Lehrer.** Der beste von 16 Rohpfaden wurde mit einzelnen, nicht gepaarten Lehrerbahnen verglichen. Ein einzelner Rohpfad liegt mit 1,144 klar über dem Lehrer (0,723).
