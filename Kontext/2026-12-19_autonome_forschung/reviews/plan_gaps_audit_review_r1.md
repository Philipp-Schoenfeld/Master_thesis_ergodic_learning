# Plan-Nachprüfungen P7, P10, P12, RQ2.3 und E3.11 · Nichtautorprüfung #136

**Nach Korrekturen explorativ freigegeben.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- Es stimmen: 30/144 und 89/96 bestandene Interpolationszellen, die Sun-Zeitvergleiche, Äquivalenzanteile, Ruckverhältnisse, negative GP-Masse und die geprüften Regimekontraste.
- C19 galt als „widerlegt“. Die p-Werte sind unbereinigt (140 Kontraste je Maß), RBF zeigt spät keinen Unterschied, und `dit630+A25` lag in den mittleren CONF25-AK-Runden hinter `lin+A100`. Der Text sagt jetzt „nicht gestützt“.
- Der Abstand zu `igreedy` auf diffusen Runden reicht bis −4,24, nicht nur bis −2,90. Auf nicht-diffusen AK-Runden liegt `dit630@0` hinter `igreedy`. Der Anteil diffuser Runden reicht bis 80 %.
- Die Pfadverlängerung entspricht nur bei Adam und TSVEC mehr als der Hälfte des Ruckanstiegs, bei Sun 42–50 %. Bei Adam 25 ist keine Änderung erkennbar, Gleichwertigkeit wurde nicht getestet.
- Ergänzt: Unter ungekoppeltem TSVEC hat `dit630` gegen `ray` ab 100 Schritten keinen klaren Vorteil.
- Offen: Die Medianfehler der Interpolation ergeben bei meiner Aggregation 6,4 / 4,1 / 38,3 % statt 6,6 / 4,2 / 39,0 %. Die Schlussfolgerung ändert sich nicht. **Geklärt in [#141](leftovers_141_r1.md):** Bei 48 Zellen stand der obere der beiden mittleren Werte im Text, nicht der Median. Der Bericht nennt jetzt 6,4 / 4,1 / 38,3 %.
