# Phase 2 · Codex · 02.01.2027

Abstimmung über Relay 20261219-0108-31a9. Explorativ, bekannte Daten, kein unabhängiger Bestätigungstest. Fremdprüfung ausstehend.
Vor Berechnung festgelegt: E2.5 CONF25, N=1, Adam 25 und 1000, alle vier Netze gegen ray und tsp_fill.
Pro Form und Start zählen strikte gemeinsame Verbesserungen von E_arclen und jerk_constant sowie das Gegenteil.
Zusätzlich jeweils mit kürzerer Strecke. Gemischte Fälle bleiben im Nenner. Bei Ausfällen gesondert berichten.
Gleiche Iterationen, keine Aussage über gleiche Rechenzeit oder Active Sensing. Keine Auswahl nach Signifikanz.

## Erste Auswertung
Aus diesem Ordner mit python joint.py reproduzierbar. joint.csv enthält sämtliche 16 Vergleiche. 25 Formen mit je drei Starts, keine 75 unabhängigen Formen. Alle verwendeten Zeilen feasible. Ruck bei konstanter Geschwindigkeit. mixed umfasst auch Gleichstände.
Nach 25 Adam-Schritten gewinnt dit630 gleichzeitig bei Fehler und Ruck gegen ray in 69/75 Paaren (0 umgekehrt), gegen tsp_fill in 27/75 (10 umgekehrt, 38 gemischt). Bei zusätzlicher Forderung nach kürzerem Weg gegen tsp_fill nur 4 zu 7. Nach 1000 Schritten 22 zu 23 bei zwei und 6 zu 19 bei drei Kriterien. Der frühe Vorteil kann also Weg kosten. Für die Folie alle drei Kategorien zeigen. Nächster Test auf unbenutzten Formen mit gleichem Zeit- und Wegbudget, vorab festgelegtem Rucklimit, Erfolgsanteil pro Form und gepaartem Bootstrap über Formen. Alle Kosten der Kandidatenauswahl einrechnen.

## Ergänzende Suche am 02.01.2027
Websuche nach learned warm starts trajectory optimization multimodal multiple initial guesses MISO transformer robotics und ergodic trajectory planning learned warm start diffusion ergodic control 2026 amortized. ArXiv-Abstracts geprüft, Volltexte offen. Schnittmenge mit 03 enthält 2605.13063. Keine Sättigung behauptet.

- [Sharony et al., Learning Multiple Initial Solutions to Optimization Problems](https://arxiv.org/abs/2411.02158), [Autorenrepo, ICRA 2026](https://github.com/EladSharony/miso). Vergleicht Auswahl vor Optimierung und parallele Optimierung mehrerer Starts. Für uns bei identischem Budget zusätzlich tsp_fill als festen Kandidaten einbeziehen, gegen reine Mehrfachstarts und reines tsp_fill vergleichen. Der hybride Pool kostet einen Netzplatz. Auswahl nur anhand verfügbarer Zielinformation.
- [Zheng et al., arXiv 2608.02304](https://arxiv.org/abs/2608.02304). Titel der geöffneten Fassung Ergodic Trajectory Optimization for Active Scene Reconstruction, im Suchindex auch TRACE, im Abstract PULSE. Kernel-Ergodizität auf Kameraposen, sechs Baselines und Rekonstruktionsqualität über Missionszeit. Einmal über ID zählen. Für RQ1 Güte des rekonstruierten Feldes entlang der gesamten Fahrt auswerten, zusätzlich zum Planungsziel. PSNR nicht direkt übertragen.
- [Celestini et al., Generalizable Spacecraft Trajectory Generation via Multimodal Learning with Transformers](https://arxiv.org/abs/2410.11723), Preprint 2024. Szenen und Randbedingungen variieren. Übertragbarer Test mit getrennt zurückgehaltenen Formfamilien und Startlagen. Kein direkter Ergodikvergleich.
- [Aghazadeh et al.](https://arxiv.org/abs/2605.13063), 2026. Abgrenzung in 03 beibehalten. Bei wechselnden Zieldichten die Kosten je neuer Dichte von einmaligem Training trennen.
