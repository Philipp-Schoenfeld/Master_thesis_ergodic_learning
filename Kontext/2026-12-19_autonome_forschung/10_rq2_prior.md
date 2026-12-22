# RQ2 · Was bringt der gelernte Start? (E2.1, E2.2, E2.2T, E2.4, E2.5)

Stand 22.12.2026 · Autor: Claude Code (#72) · **Status: noch nicht unabhängig geprüft.** Tabellen reproduziert und F2a sowie der Adam-Teil von F2b nachgerechnet ([Vorprüfung durch den Autor](reviews/e2_main_precheck_75.md), kein Urteil). Die Fehleranalyse (RQ2.5) steht in [09_e2_7.md](09_e2_7.md).

## Kurzantwort

1. **Gegen einfache Starts hilft der gelernte Start deutlich.** Ohne Optimierung liegt eine einzelne Netzbahn beim 0,07- bis 0,18-Fachen des Fehlers einer geraden Linie, auf beiden Formsätzen und bei allen drei Netzen. Der Abstand schrumpft mit der Optimierung, bleibt aber nach 1 000 Adam-Schritten bestehen (Faktor 0,49–0,62 je Einzelbahn, 0,56–0,67 beim besten von 16 Kandidaten).
2. **Gegen den stärksten einfachen Start (`tsp_fill`) ist kein Vorteil der Rohausgabe nachgewiesen.** `tsp_fill` legt eine kurze Rundreise durch die Maxima der bekannten Zieldichte. dit630 und unet630 liegen auf VAL gleichauf. old500 ist auf beiden Formsätzen schlechter, unet630 auf CONF25 knapp.
3. **Die Verfeinerung zerstört einen Teil der Glattheit.** Bis zum Ende der Optimierung verdoppelt sich der Ruck der dit630-Bahn bei Adam und TSVEC, bei Sun steigt er auf das 1,8- bis 1,9-Fache. Nach 25 Adam-Schritten sind es nur 7 %. Das gilt für die Fahrt mit konstanter Geschwindigkeit. In der Zeitparametrisierung des Splines steigt der Ruck mit Adam nicht.
4. **Praktische Folge:** Wenige Adam-Schritte (25–100) auf dem Netzstart nutzen den Vorteil am besten. Dort ist der Fehlerabstand noch groß und die Bahn noch glatt.

## Daten und Auswertung

- **Läufe:** `runs/e2_1_curves_val` (25 VAL-Formen, acht Starts), `runs/e2_5_curves_conf` (25 neue Formen, sechs Starts ohne `rw` und `lawn`), je drei Startpunkte, bekanntes Ziel, keine Hindernisse. Zeiten aus `runs/e2_2t_time_val` (zehn Formen, drei Wiederholungen).
- **Maß:** Verhältnis E/R* zum besten bekannten Wert, hauptsächlich nach Bogenlänge (E_arclen). N ist die Zahl der Kandidaten, aus denen der beste gewählt wird.
- **Statistik:** Mittel über drei Startpunkte je Dichte, Median der gepaarten Differenzen über 24 (VAL) bzw. 25 (CONF25) Dichten, Bootstrap-95-%-KI, Wilcoxon zweiseitig, Holm je Familie. Faktoren unter 1 sprechen für das Netz.
- **Festlegungen:** Die Familien F2a–F2c stammen vom 19.12. Zwei offene Details zu F2c wurden vor der Rechnung ergänzt (`decisions.md`, 22.12. 13:41). Die E2.7-Tabellen waren zu diesem Zeitpunkt bekannt.

## RQ2.1 · Qualität ohne Optimierung (Familie F2a, N = 1)

Quelle: `e2_main/{val,conf}/primary.csv`, Vergleich mit `tsp_fill`.

| Netz | VAL: Faktor [KI] | p_Holm | CONF25: Faktor [KI] | p_Holm |
|---|---|---:|---|---:|
| dit630 | 0,78 [0,61; 1,29] | 0,78 | 1,22 [0,77; 1,98] | 0,25 |
| unet630 | 1,09 [0,72; 1,32] | 0,78 | 1,37 [0,93; 1,83] | 0,044 |
| old500 | **1,69 [1,02; 2,70]** | **0,006** | **2,34 [2,13; 3,24]** | **7·10⁻⁵** |

Der Nachteil von old500 ist auf neuen Formen bestätigt. Bei unet630 ist der Test auf CONF25 knapp signifikant, das Intervall des Medians enthält die 1. Für dit630 bleibt die Richtung offen.

Gegen Starts ohne Zielwissen ist das Bild eindeutig (explorativ, `exploratory.csv`):

| Netz, N = 1 | gegen gerade Linie, VAL | gegen gerade Linie, CONF25 | gegen Lawnmower, VAL | gegen Random Walk, VAL |
|---|---|---|---|---|
| dit630 | 0,08 [0,05; 0,10] | 0,07 [0,04; 0,13] | 0,07 | 0,06 |
| unet630 | 0,09 [0,07; 0,12] | 0,07 [0,06; 0,11] | 0,10 | 0,08 |
| old500 | 0,16 [0,11; 0,22] | 0,18 [0,10; 0,26] | 0,14 | 0,12 |

- Die Netzbahnen sind dabei kürzer (Median 3,1–3,6 gegen 5,5 bei der Linie). Der Vorteil entsteht also nicht durch mehr Strecke.
- **Alle Rohausgaben sind weit von der Referenz entfernt.** Bei N = 1 liegt dit630 im Median bei 45 × R*, old500 bei 94–105 ×. Ohne Verfeinerung ist kein Start auch nur in der Nähe des Doppelten von R*.
- **Auswahl aus 16 Kandidaten** senkt den Median von dit630 von 45 auf 22–27 × R*. Gegen `tsp_fill` ergibt das auf VAL 0,50 [0,41; 0,87], auf CONF25 nur 0,80 [0,51; 1,26]. Bei `tsp_fill` sind die 16 Kandidaten nur leicht verrauschte Kopien. Ein Teil des Vorteils bei N = 16 kommt daher aus der Vielfalt der Netzstichproben.
- **Lehrervergleich:** nicht möglich. Von 75 Paaren stimmte bei keinem der Startpunkt mit der gespeicherten Lehrerbahn überein.

## RQ2.2 · Schnellere Konvergenz? (Familie F2b, N = 16)

**Der registrierte Endpunkt ist gesättigt.** Gezählt werden Schritte bis 1,5 × R*, höchstens 1 000 (Sun 600). In allen neun Vergleichen ist der Median der Differenz 0, kein Test ist nach Holm signifikant (kleinstes p_Holm 0,14).

Dafür gibt es zwei Gründe. Mit TSVEC und Sun erreicht fast kein Lauf die Schwelle. Bei Adam erreichen Netzstarts sie in 35–40 % der Läufe und Strahlen in 0–3 %, aber 21–25 der jeweils 26–30 Treffer fallen auf den letzten Messpunkt 1 000. Ein Treffer bei 1 000 zählt genauso viel wie ein Fehlschlag. **Eine Zahl gesparter Schritte lässt sich daraus nicht ableiten.**

Die wenigen Unterschiede gehen alle in dieselbe Richtung: Bei Adam erreicht der Netzstart die Schwelle auf 3–7 Dichten je Vergleich früher und auf keiner später.

**Gerichtete Bestätigung auf CONF25** (Plan §5, Richtung aus dem VAL-Median, einseitiger Wilcoxon-Test, Holm über die volle Familie, `e2_main/directional/f2_directional.csv`). Die Regel stammt vom 19.12. Wie Positionen mit VAL-Median 0 zählen, wurde erst nach Sicht der Daten festgelegt.

| Familie | Position | Richtung auf VAL | p einseitig | p_Holm | bestätigt |
|---|---|---|---:|---:|---|
| F2a | old500 gegen `tsp_fill` | schlechter | 1·10⁻⁵ | 3·10⁻⁵ | ja |
| F2a | unet630 gegen `tsp_fill` | schlechter | 0,011 | 0,022 | ja |
| F2a | dit630 gegen `tsp_fill` | besser | 0,88 | 0,88 | nein, Median dreht sich um |
| F2b | alle neun | keine (Median 0) | 1 | 1 | nicht prüfbar |
| F2c | Adam, TSVEC, Sun | Ruck steigt | 3·10⁻⁸ | 9·10⁻⁸ | ja, alle drei |

Bei unet630 enthält das zweiseitige Intervall des Medians weiterhin die 1, und auf VAL war der Unterschied nicht signifikant. Der Nachteil ist also klein und unsicher in der Größe. Liest man bei F2b nachträglich die einheitlichen Vorzeichen als Richtung, ergibt sich für dit630 mit Adam p = 0,008 unkorrigiert und 0,07 nach Holm.

Aussagekräftiger ist der Fehler bei festem Budget (Median E_arclen/R*, Adam, `arms.csv`):

| Start | 25 | 100 | 200 | 500 | 1 000 Schritte |
|---|---:|---:|---:|---:|---:|
| Strahlen, VAL / CONF25 | 104 / 98 | 23,6 / 31,3 | 12,2 / 14,2 | 5,3 / 5,2 | 2,8 / 3,1 |
| `tsp_fill` | 12,4 / 13,1 | 5,0 / 5,1 | 4,0 / 3,4 | 2,8 / 2,1 | 2,1 / 1,7 |
| dit630 | **9,2 / 9,0** | **3,8 / 3,8** | **2,8 / 2,9** | **2,0 / 2,0** | 1,7 / **1,6** |
| unet630 | 11,9 / 10,7 | 5,1 / 5,0 | 3,5 / 3,5 | 2,4 / 2,1 | 1,8 / 1,7 |
| old500 | 17,9 / 17,3 | 6,8 / 6,6 | 4,1 / 3,9 | 2,1 / 2,3 | **1,6** / 1,6 |

- **Gegen Strahlen** liegt dit630 bei 25, 100 und 1 000 Schritten beim 0,08-, 0,17- und 0,58-Fachen (VAL) bzw. 0,12-, 0,14- und 0,56-Fachen (CONF25), jeweils auf mindestens 23 der 24 bzw. 25 Dichten. Bei Sun gilt dasselbe Muster (0,42–0,44 nach 600 Schritten).
- **Gegen `tsp_fill`** beträgt der Faktor bei 25–100 Schritten 0,68–0,76. Auf CONF25 ist das für E_arclen knapp nicht signifikant, nach 1 000 Schritten ist kein Vorteil gesichert (Tabelle in [09_e2_7.md](09_e2_7.md)).
- **TSVEC** lief hier als gekoppelter Schwarm mit β = 1 und ist deshalb nicht deutbar (#57). Die Neumessung E2.1-T läuft noch.
- **Metrikkonflikt:** Adam optimiert E_arclen. E_param von dit630 steigt dabei zwischen 25 und 1 000 Schritten von 19 auf 39 × R* (VAL) und von 22 auf 33 × R* (CONF25). Lange Verfeinerung hilft nur in der optimierten Metrik. Die offene Wahl zwischen E_param und E_arclen ändert also das Ergebnis.

## RQ2.3 · Lohnt es sich nach Rechenzeit?

Gemessene Gesamtzeit mit Adam und N = 16, Median über zehn Formen (`e2_main/val/timing.csv`):

| Start | 0 | 25 | 100 | 500 Schritte |
|---|---:|---:|---:|---:|
| Strahlen | 0,02 s | 0,10 s | 0,32 s | 1,42 s |
| `tsp_fill` | 0,27 s | 0,35 s | 0,68 s | 1,62 s |
| dit630 | 0,36 s | 0,43 s | 0,69 s | 1,67 s |
| unet630 / old500 | 0,83 / 0,84 s | 0,90 / 0,91 s | 1,09 / 1,09 s | 2,09 / 2,12 s |

- **dit630 gegen Strahlen:** Das Netz mit 100 Schritten braucht 0,69 s, Strahlen mit 500 Schritten 1,42 s. Trotz halber Zeit ist der Fehler des Netzes im Median beim 0,77-Fachen (besser auf 6 von 10 Formen). Das ist ein Hinweis, kein Nachweis.
- **dit630 gegen `tsp_fill`:** gleiche Zeit bei 100 Schritten, Fehler im Median beim 0,67-Fachen (7 von 10 Formen). Beide Fehlerverhältnisse gelten für E_arclen und den besten von 16 Kandidaten. Ihre Intervalle schließen 1 ein (`e2_main/val/timing_error.csv`).
- **unet630 und old500** zahlen rund 0,8 s allein für die Inferenz. In dieser Zeit schafft `tsp_fill` bereits über 100 Schritte.
- Ein Zeitvergleich bis 1,5 × R* ist wegen der Sättigung nicht möglich.

## RQ2.4 · Bleibt die Bahn glatt? (Familie F2c)

Ruck bei konstanter Geschwindigkeit nach geteilt durch vor der Verfeinerung, derselbe dit630-Kandidat, N = 1. Alle Tests sind nach Holm signifikant (p < 10⁻⁶), der Ruck steigt auf jeder Dichte.

| Löser (Schritte) | VAL | CONF25 |
|---|---|---|
| Adam (1 000) | 2,22 [1,98; 2,41] | 2,02 [1,88; 2,19] |
| TSVEC (1 000) | 2,29 [1,98; 2,53] | 2,19 [1,96; 2,41] |
| Sun (600) | 1,93 [1,60; 2,11] | 1,79 [1,48; 2,12] |

- Nach 25 Adam-Schritten beträgt der Faktor 1,07 auf beiden Formsätzen.
- **Die Aussage hängt von der Zeitbasis ab.** In Parameterzeit liegt der Faktor nach 1 000 Adam-Schritten bei 0,86 (VAL) bzw. 0,96 (CONF25). Die Verfeinerung verteilt die Geschwindigkeit entlang der Bahn um. Maßgeblich für einen Roboter mit konstanter Geschwindigkeit ist die Tabelle oben.
- Die maximale Krümmung (95. Perzentil) steigt bis Schritt 1 000 auf das 1,6- bis 1,9-Fache, die Länge um 14–18 %.
- Strahlen werden durch Adam im Ruck nicht schlechter (0,85–0,92), `tsp_fill` steigt um 20–26 %. Bei N = 16 hat dit630 nach 1 000 Schritten trotzdem den niedrigsten medianen Ruck aller Starts (2,0–2,1 · 10⁴ gegen 2,3–2,5 · 10⁴ bei `tsp_fill` und Strahlen). **Das Netz startet glatter, die Optimierung verbraucht den Großteil dieses Vorsprungs.**

## Wie sicher ist das?

| Aussage | Sicherheit | Grund |
|---|---|---|
| Netzstart schlägt Strahlen roh und bei festem Budget | hoch | beide Formsätze, fast jede Dichte; explorative Familie, aber sehr kleine p-Werte |
| Kein nachgewiesener Rohvorteil gegen `tsp_fill`, old500 schlechter | hoch für old500, mittel für den Rest | registriert und auf CONF25 wiederholt; weite Intervalle bei dit630 und unet630 |
| Vorteil gegen `tsp_fill` bei 25–100 Adam-Schritten | mittel | gleiche Richtung auf beiden Sätzen, auf CONF25 für E_arclen p ≈ 0,06 |
| Verfeinerung verdoppelt den Ruck bei konstanter Geschwindigkeit | hoch | registriert, alle Dichten, beide Sätze; gilt nicht in Parameterzeit |
| Zeitvorteil gegen Strahlen | niedrig | nur zehn Formen, ein Start, ein Rechner |

**Grenzen**
- R* ist nicht auskonvergiert. Auf fünf Formen fanden längere Läufe im Median 16 % kleinere Werte (E_arclen). Die Verhältnisse zwischen zwei Starts ändert das nicht, die Schwellenquoten schon.
- `tsp_fill` und die Netze kennen beide das Ziel. Beim Active Sensing ist das Ziel nur geschätzt, dort gilt RQ1.
- Nicht abgedeckt sind Hindernisse und stark abweichende Formen (E2.3) sowie der Einfluss von ODE-Schritten und Poolgröße (E2.6).

## Reproduktion

```powershell
# from the repo root, CPU, about one minute each; --out must not exist
$k = 'Kontext/2026-12-19_autonome_forschung'
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e2.py --run e2_1_curves_val --time_run e2_2t_time_val --out $k/e2_main/<new>  # incl. timing_error.csv
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e2.py --run e2_5_curves_conf --out $k/e2_main/<new>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_directional.py --family F2 --out $k/e2_main/<new>
```
