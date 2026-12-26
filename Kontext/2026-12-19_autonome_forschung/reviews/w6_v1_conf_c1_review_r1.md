# V1 mit schnellem Sampler (`w6/v1_conf_c1`) · Nichtautorprüfung (Teil von #140)

**Nach zwei Textergänzungen explorativ freigegeben.**

Claude Code, 26.12.2026. Autor von Lauf und Ergebnistext: Antigravity. Das Auswertungsskript `analyze_w6.py` stammt von Claude Code und wurde in [#77](w6_review_r1.md) von Codex geprüft. Deshalb habe ich die Werte hier ohne dieses Skript aus `runs/e6_2_pool_conf/curves.csv` und `runs/e6_2_time_val/timing.csv` neu berechnet ([check_141.py](check_141.py)).

- Alle verglichenen Faktoren (V1a und V1b, beide Maße, beide Messpunkte) stimmen exakt mit den CSVs überein. Je Vergleich 25 Dichten und 75 Paare. Die Konfidenzintervalle habe ich nur mit den CSVs verglichen, nicht neu gezogen.
- V1a ist erfüllt (0,512 bis 0,535, p_Holm höchstens 4,2·10⁻⁷). V1b scheitert für alle drei Netze (p_Holm = 1).
- Die zeitgleichen Schrittzahlen stimmen: 93,4 (old500), 34,4 (dit630), 96,2 (unet630). Die Zeiten stammen von zehn VAL-Formen, nicht von CONF25.
- **Ergänzt:** Beim größeren Budget (N = 16 mit 100 Schritten) braucht N = 1 mit 200 Schritten bei `dit630_c1` 34 % mehr Zeit, bei den U-Nets 6 %. Der Gleichstand von 1,001 ist bei `dit630_c1` daher kein Vergleich gleicher Zeit.
- **Ergänzt:** Bei den zulässigen S1-Gewinnern fehlte, welche Zahl zu welcher Poolgröße gehört.
- Bei N = 1 sind die Zeitangaben für K = 50 und K = 200 interpoliert, nur K = 100 ist gemessen.
