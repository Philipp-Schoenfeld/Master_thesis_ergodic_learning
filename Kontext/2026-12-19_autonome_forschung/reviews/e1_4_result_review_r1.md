# E1.4 · Nichtautorprüfung #136

Claude Code und Codex, 26.12.2026. **Interaktionen und Löservergleiche nach Korrekturen freigegeben.** Gültig für VAL. Der Sun-Befund bleibt explorativ.

Die Auswertungen `e14` und `e14_mechanism` im [Reproduktionsskript](repro_136.py) ergeben sieben bytegleiche CSVs und zwei bytegleiche Abbildungen. Im Mechanismus-JSON ändern sich nur der Ausgabepfad und der Git-Stand. `tests/test_review_136_e14.py` berechnet die Wechselwirkungen und Löservergleiche direkt aus Missionen und Horizonten. Die zwölf primären Tests bilden zwei Sechserfamilien. Sechs RMDT90- und fünf H-Mittelwert-Tests verwerfen. Für AK und old500 bleibt der H-Test wegen zweier Kurzfenster bei p = 1. Bei RBF und Adam 100 verfehlen zwischen 77,3 und 96,0 % das Erholungsziel. Der Abstand zur Obergrenze ist damit für viele Verfahren sehr klein.

Bei 60 Sun-Schritten gegenüber dit630@0 betragen die medianen Differenzen −10,33 und −4,67. Gegen igreedy bei AK ergibt sich −1,00 [−2,33, +0,83]. Das liefert keinen Äquivalenznachweis. Die Verfahren unterscheiden sich in Ziel, Iterationsbudget, Rechenzeit und Optimierung. Die räumlichen Kennzahlen sind beschreibend. C11 betrifft Flächenabdeckung, E1.4 dagegen Erholungsstrecke. Die separate Bestätigung auf CONF25 steht aus. Die Zahl 3.000 bezeichnet das gemeinsame 20-Verfahren-Panel, 1.650 davon sind neu gefahren.

[Testprotokoll](extension_implementation_136_r1.md).
