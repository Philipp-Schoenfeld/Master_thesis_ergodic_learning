# Nichtautor-Review der Evidenzkarte 14a

- **Geprüft:** [14a_prior_evidence_map.md](../14a_prior_evidence_map.md) und `analyze_prior_evidence_map.py` (Autor: Antigravity)
- **Prüfer:** Claude Code, 02.01.2027
- **Urteil: überarbeiten.** Die nachgerechneten Zahlen stimmen. Die Deutung von V-2 ist nicht haltbar, und V-3 bis V-7 brauchen einen stärkeren Gegner, bevor sie Hauptaussagen werden.

## Was ich nachgerechnet habe

Mit eigenem Code aus den gespeicherten Kurven, ohne `analyze_prior_evidence_map.py`:

| Aussage in 14a | 14a | Nachrechnung |
|---|---|---|
| CONF25 `dit630_c1@25` gegen `tsp_fill@0` | 0,285, 22/25 | 0,2848, 22/25 |
| CONF25 `dit630_c1@25` gegen `tsp_fill@25` | 0,798, p = 0,30 | 0,7979, p = 0,300 |
| CONF25 `dit630_c1@150` gegen `tsp_fill@100` | 0,715, 21/25, p = 0,0096 | 0,7151, 21/25, p = 0,0096 |
| MISO-SBO, CONF25, Adam 100: p50 / p90 / p95 | 3,92 / 6,72 / 9,23 | gleich |
| Anteil `dit630` bei dieser Auswahl | 58,7 % | 58,7 % |

Nicht einzeln nachgerechnet: V-8, V-9, die Familientabellen und die Ruck-Dominanz.

## Befunde

### B1 (blockierend): Der Zeitvergleich V-2 misst vor allem langsamen Python-Code

- `tsp_fill` braucht laut Messung 0,27 s. Davon entfallen rund 0,24 s auf die exakte Lösung für 12 Punkte, geschrieben in reinem Python.
- Mit 2-opt dauert dieselbe Tour 0,012 s (`prior_advantages/tour_pool/clock.csv`, Median, 25 VAL-Formen). Der Start kostet dann geschätzt 0,04 s statt 0,27 s.
- Bei gleicher geschätzter Zeit dreht sich das Ergebnis auf CONF25:

| Zeit | Vergleich | `E_arclen` | `E_param` |
|---:|---|---|---|
| 0,32 s | Netz@50 gegen Tour@100 | **1,26** (8/25 besser, p = 0,02) | **0,63** (17/25, p = 0,003) |
| 0,58 s | Netz@150 gegen Tour@200 | 1,02 (11/25, p = 0,38) | **0,78** (20/25, p = 0,001) |

- Werte unter 1 sprechen für das Netz, p-Werte sind unkorrigiert. Die Energien der Tour stammen aus dem bisherigen Code. Ich nehme an, dass 2-opt-Touren ähnlich gut sind. Das muss der neue Lauf direkt messen.
- **Folge:** „V2 dreht den Wanduhrvergleich“ darf nicht in Bericht oder Präsentation. Auch die Zeile „je 100 Adam-Schritte, 0,69 gegen 0,68 s“ in `99` (Abschnitt 4) und `10` braucht diesen Hinweis.

### B2 (schwer): Der Pool aus 16 Touren ist praktisch eine einzige Tour

- `run_prior_quality.generate` wiederholt eine Tour 16-mal und addiert 0,01 Rauschen. `10` nennt die 15-mal größere Vielfalt des Netzes schon als mögliche Erklärung. 14a übernimmt die N = 16-Vergleiche in V-3 bis V-7 ohne diesen Vorbehalt.
- Betroffen sind auch geprüfte Aussagen: F-OOD und F-OBS. Ihre Zahlen bleiben richtig. Offen ist, ob sie den gelernten Prior oder nur die Vielfalt des Pools belegen.
- Auch die halbierte Streuung zwischen Starts (V-5) kann daher kommen: 16 verschiedene Bahnen gleichen schlechte Starts aus, 16 Kopien nicht.
- **Abhilfe:** neuer Gegner `tours16` mit 16 verschiedenen Touren. Prüfung und Regel stehen in [14b](../14b_test_plan.md).

### B3 (mittel): MISO-SBO vergleicht 32 mit 16 Kandidaten

14a nennt die Grenze selbst. Sie gehört aber in die Zusammenfassung. Auf VAL bringt eine Tour plus 15 Netzbahnen bei gleicher Poolgröße im Median nichts (Tabelle in 14b). Der Nutzen ist, wenn überhaupt, bei Ausreißern zu suchen.

### B4 (mittel): B2 (viele Dichten gleichzeitig) startet mit falscher Annahme

Der Vorschlag setzt voraus, dass die Touren teuer sind. Mit 0,012 s je Dichte auf einem CPU-Kern schaffen sie rund 80 Dichten pro Sekunde, `dit630_c1` einzeln etwa 5. Ob Batching das ausgleicht, ist offen. Ein Vorteil ist nicht zu erwarten.

### B5 (klein): Ein Sieg gegen eine andere Zielgröße

Bei `E_param` bleibt der Vorteil auch bei gleicher Zeit bestehen. Leitmetrik ist `E_arclen`, und der Löser optimiert `E_arclen`. Der Befund darf deshalb nur als Nebenbefund erscheinen.

## Auflagen

1. Hinweis am Anfang von 14a auf dieses Review (erledigt).
2. Kein N = 16-Vorteil gegen `tsp_fill` als Hauptaussage in `14_prior_advantages.md`, bevor `tours16` gelaufen ist.
3. Zeitvergleiche nur mit 2-opt-Touren.
