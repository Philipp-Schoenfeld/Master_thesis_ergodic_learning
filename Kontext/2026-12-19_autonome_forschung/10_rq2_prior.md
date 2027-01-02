# RQ2 · Was bringt der gelernte Start? (E2.1, E2.2, E2.2T, E2.4, E2.5)

Stand 22.12.2026 · Autor Claude Code (#72) · **[Unabhängig geprüft und nach Korrekturen freigegeben](reviews/e2_main_result_review_r1.md)**. Die gerichteten Tests sind nachträglich präzisiert. Die Fehleranalyse steht in [09_e2_7.md](09_e2_7.md).

## Kurzantwort

1. **Gegen einfache Starts hilft der gelernte Start deutlich.** Ohne Optimierung liegt eine einzelne Netzbahn beim 0,07- bis 0,18-Fachen des Fehlers eines am Rand reflektierten Strahls, auf beiden Formsätzen und bei allen drei Netzen. Der Abstand schrumpft mit der Optimierung, bleibt aber nach 1 000 Adam-Schritten bestehen (Faktor 0,49–0,62 je Einzelbahn, 0,56–0,67 beim besten von 16 Kandidaten).
2. **Gegen `tsp_fill` ist bei einem startprojizierten Kandidaten kein Netzvorteil nachgewiesen.** `tsp_fill` verbindet räumlich getrennte Punkte hoher Zieldichte zu einer offenen Tour und ergänzt Punkte bis zum Streckenbudget. Auf VAL sind die Unterschiede für dit630 und unet630 unsicher. old500 schneidet auf beiden Formsätzen schlechter ab, unet630 auf CONF25 ebenfalls.
3. **Der Ruck steigt bei normierter Fahrzeit.** Bis zum Ende der Optimierung verdoppelt sich der Ruck der dit630-Bahn bei Adam und TSVEC, bei Sun steigt er auf das 1,8- bis 1,9-Fache. Nach 25 Adam-Schritten sind es nur 7 %. Das gilt für die Fahrt mit konstanter Geschwindigkeit. In Parameterzeit ist nach 1 000 Adam-Schritten kein Anstieg nachweisbar.
4. **Praktische Folge** · Wenn wenige Adam-Schritte verfügbar sind, ist dit630 eine plausible Wahl. Bei 100 Schritten ist der Ruck eines Einzelkandidaten bereits um 35–40 % höher als vor der Verfeinerung. Ein optimales Budget lässt sich daraus nicht ableiten.

## Daten und Auswertung

- **Läufe:** `runs/e2_1_curves_val` (25 VAL-Formen, acht Startverfahren), `runs/e2_5_curves_conf` (25 neue Formen, sechs Startverfahren ohne `rw` und `lawn`), je drei Startpunkte, bekanntes Ziel, keine Hindernisse. Zeiten aus `runs/e2_2t_time_val` (zehn Formen, drei Wiederholungen).
- **Maß:** Verhältnis E/R* zum besten bekannten Wert, hauptsächlich nach Bogenlänge (E_arclen). N ist die Zahl der Kandidaten, aus denen der beste gewählt wird.
- **Statistik** · Je Dichte werden die gepaarten Differenzen über die drei Starts gemittelt, bei A und greek_upper_0 gemeinsam über sechs. Es folgen der Median über 24 bzw. 25 Dichten, ein 95-%-Bootstrap-Intervall und ein zweiseitiger Wilcoxon-Test mit Holm-Korrektur je Hauptfamilie. Fehler- und Ruckfaktoren entstehen durch Rücktransformation der Logdifferenzen. Bei N = 16 entscheidet E_arclen auch für den zusätzlich berichteten E_param-Wert.
- **Festlegungen:** Die Familien F2a–F2c stammen vom 19.12. Zwei offene Details zu F2c wurden vor der Rechnung ergänzt (`decisions.md`, 22.12. 13:41). Die E2.7-Tabellen waren zu diesem Zeitpunkt bekannt.

## RQ2.1 · Qualität ohne Optimierung (Familie F2a, N = 1)

Quelle ist `e2_main/{val,conf}/primary.csv`. F2a vergleicht **S1** mit `tsp_fill`. S1 umfasst Resampling nach Bogenlänge, Spline-Anpassung und Fixierung des Starts. Schon dieser Schritt verändert die Fehler. Bei selfsup liegt der mediane Startfehler vor der Projektion bei 0,482 auf VAL und 0,421 auf CONF25, bei old500 bei 0,068 und 0,069 (je 75 Einzelbahnen, deskriptiv). Bei beiden Netzen erfüllt keine S0-Bahn alle Zulässigkeitsbedingungen.

Nach der Projektion sind bei N = 1 für dit630, unet630, selfsup und die Strahlen jeweils 75/75 Bahnen zulässig, für old500 auf beiden Sätzen 69/75 und für `tsp_fill` 74/75 bzw. 72/75. Ohne Hindernisse gehen auch Grenzverletzungen in die Fehlerstatistik ein. Die Zahlen messen Energie und garantieren keine Ausführbarkeit. Quelle sind `curves.csv`, Spalten `stage`, `start_error` und `feasible`.

| Netz | VAL: Faktor [KI] | p_Holm | CONF25: Faktor [KI] | p_Holm |
|---|---|---:|---|---:|
| dit630 | 0,78 [0,61; 1,29] | 0,78 | 1,22 [0,77; 1,98] | 0,25 |
| unet630 | 1,09 [0,72; 1,32] | 0,78 | 1,37 [0,93; 1,83] | 0,044 |
| old500 | **1,69 [1,02; 2,70]** | **0,006** | **2,34 [2,13; 3,24]** | **7·10⁻⁵** |

Der Nachteil von old500 ist auf neuen Formen bestätigt. Bei unet630 ist der Test auf CONF25 knapp signifikant, das Intervall des Medians enthält die 1. Für dit630 bleibt die Richtung offen.

Gegen Starts ohne Zielwissen ist das Bild eindeutig (explorativ, `exploratory.csv`):

| Netz, N = 1 | gegen Strahl, VAL | gegen Strahl, CONF25 | gegen Lawnmower, VAL | gegen Random Walk, VAL |
|---|---|---|---|---|
| dit630 | 0,08 [0,05; 0,10] | 0,07 [0,04; 0,13] | 0,07 | 0,06 |
| unet630 | 0,09 [0,07; 0,12] | 0,07 [0,06; 0,11] | 0,10 | 0,08 |
| old500 | 0,16 [0,11; 0,22] | 0,18 [0,10; 0,26] | 0,14 | 0,12 |

- Die Netzbahnen sind dabei kürzer (Median 3,1–3,6 gegen 5,5 beim Strahl). Der Vorteil entsteht also nicht durch mehr Strecke.
- **Abstand zur Referenz** · Bei N = 1 liegt dit630 im Median bei 45 × R*, old500 bei 94–105 ×. Keine der ausgewählten S1-Bahnen erreicht 2 × R* nach Bogenlänge.
- **Auswahl aus 16 Kandidaten** senkt den Median von dit630 von 45 auf 22–27 × R*. Gegen `tsp_fill` ergibt das auf VAL 0,50 [0,41; 0,87], auf CONF25 nur 0,80 [0,51; 1,26]. Bei `tsp_fill` sind die 16 Kandidaten nur leicht verrauschte Kopien. Die unterschiedliche Vielfalt ist eine mögliche Erklärung. Ihr Beitrag wurde nicht isoliert.
- **Lehrervergleich:** nicht möglich. Von 75 Paaren stimmte bei keinem der Startpunkt mit der gespeicherten Lehrerbahn überein.

## RQ2.2 · Schnellere Konvergenz? (Familie F2b, N = 16)

**Der registrierte Endpunkt ist gesättigt.** Gezählt werden Schritte bis 1,5 × R*, höchstens 1 000 (Sun 600). Auf beiden Formsätzen und in allen neun Vergleichen ist der Median der Differenz 0, kein Test ist nach Holm signifikant (kleinstes p_Holm 0,14).

Bei TSVEC und Sun erreicht fast kein Lauf die Schwelle. Mit Adam erreichen 26–30 von 75 Netzstarts und 0–2 von 75 Strahlenfächern das Ziel. Bei den Netzstarts liegen 21–25 Treffer je Arm erst am letzten Messpunkt. So erreichen auf CONF25 30 dit630-Läufe die Schwelle, davon 21 erstmals bei 1 000 Schritten. Bei den Strahlen sind es 0 von 75. Ein Treffer bei 1 000 zählt im Iterationsvergleich genauso viel wie ein Fehlschlag. **Das begrenzt die Aussage über eingesparte Schritte.**

Die wenigen Unterschiede gehen alle in dieselbe Richtung: Bei Adam erreicht der Netzstart die Schwelle auf 3–7 Dichten je Vergleich früher und auf keiner später.

**Gerichtete Bestätigung auf CONF25** (Plan §5, Richtung aus dem VAL-Median, einseitiger Wilcoxon-Test, Holm über die volle Familie, `e2_main/directional/f2_directional.csv`). Die Regel stammt vom 19.12. Wie Positionen mit VAL-Median 0 zählen, wurde erst nach Sicht der Daten festgelegt.

| Familie | Position | Richtung auf VAL | p einseitig | p_Holm | bestätigt |
|---|---|---|---:|---:|---|
| F2a | old500 gegen `tsp_fill` | schlechter | 1·10⁻⁵ | 3·10⁻⁵ | ja |
| F2a | unet630 gegen `tsp_fill` | schlechter | 0,011 | 0,022 | ja |
| F2a | dit630 gegen `tsp_fill` | besser | 0,88 | 0,88 | nein, Median dreht sich um |
| F2b | alle neun | keine (Median 0) | 1 | 1 | nicht prüfbar |
| F2c | Adam, TSVEC, Sun | Ruck steigt | 3·10⁻⁸ | 9·10⁻⁸ | ja, alle drei |

Bei unet630 enthält das zweiseitige Intervall des Medians weiterhin die 1, und auf VAL war der Unterschied nicht signifikant. Die Größe des Nachteils bleibt unsicher. Liest man bei F2b nachträglich die einheitlichen Vorzeichen als Richtung, ergibt sich für dit630 mit Adam auf CONF25 p = 0,008 unkorrigiert und 0,07 nach Holm.

Aussagekräftiger ist der Fehler bei festem Budget (Median E_arclen/R*, Adam, `arms.csv`):

| Start | 25 | 100 | 200 | 500 | 1 000 Schritte |
|---|---:|---:|---:|---:|---:|
| Strahlen, VAL / CONF25 | 103,7 / 98,1 | 23,6 / 31,3 | 12,2 / 14,2 | 5,2 / 5,2 | 2,8 / 3,1 |
| `tsp_fill` | 12,4 / 13,1 | 5,0 / 5,1 | 4,0 / 3,4 | 2,8 / 2,1 | 2,1 / 1,7 |
| dit630 | **9,2 / 8,9** | **3,8 / 3,8** | **2,8 / 2,9** | **2,0 / 2,0** | 1,7 / **1,6** |
| unet630 | 11,9 / 10,7 | 5,1 / 5,0 | 3,5 / 3,5 | 2,3 / 2,1 | 1,8 / 1,7 |
| old500 | 17,9 / 17,3 | 6,8 / 6,6 | 4,1 / 3,9 | 2,1 / 2,3 | **1,6** / 1,6 |

- **Gegen Strahlen** liegt dit630 bei 25, 100 und 1 000 Schritten beim 0,08-, 0,17- und 0,58-Fachen (VAL) bzw. 0,12-, 0,14- und 0,56-Fachen (CONF25), jeweils auf mindestens 23 der 24 bzw. 25 Dichten. Bei Sun gilt dasselbe Muster (0,42–0,44 nach 600 Schritten).
- **Gegen `tsp_fill`** beträgt der Faktor bei 25–100 Schritten 0,68–0,76. Auf CONF25 ist das für E_arclen knapp nicht signifikant, nach 1 000 Schritten ist kein Vorteil gesichert (Tabelle in [09_e2_7.md](09_e2_7.md)).
- **TSVEC** lief bei N = 16 als gekoppelter Schwarm mit β = 1. Die späte Verschlechterung begrenzt Aussagen über den Nutzen des Priors (#57). Die Neumessung E2.1-T ([09_e2_7.md](09_e2_7.md), explorativ, [geprüft #119](reviews/e2_1t_result_review_r1.md)) zeigt gegen tsp_fill auch bei β = 100 einen replizierten Nachteil von dit630 ab 100 Schritten, ohne Kopplung (β = 1) dagegen einen Vorteil bei E_arclen; gegen den ungekoppelt stärksten konventionellen Start (`ray`, Netz `old500`) bleibt dieser E_arclen-Vorteil nur nach 25 Schritten. Das betrifft den Einzelkandidaten in F2c nicht.
- **Metrikkonflikt:** Adam optimiert E_arclen. E_param von dit630 steigt dabei zwischen 25 und 1 000 Schritten von 19 auf 39 × R* (VAL) und von 22 auf 33 × R* (CONF25). Lange Verfeinerung hilft nur in der optimierten Metrik. Die offene Wahl zwischen E_param und E_arclen ändert also das Ergebnis.

![RQ2 Anytime-Konvergenz, Metrikkonflikt und gemessene End-to-End-Laufzeit](section7a_seed_rq2_figures/fig_rq2_anytime_and_time.png)

## RQ2.3 · Lohnt es sich nach Rechenzeit?

Gemessene Gesamtzeit mit Adam und N = 16, Median über zehn VAL-Formen mit einem Start je Form, zuvor Median über drei Wiederholungen. Gemessen wurde nach dem Aufwärmen einschließlich Zielaufbereitung, Initialisierung, Projektion, Optimierung und Auswahl, ohne Modellladen (`e2_main/val/timing.csv`).

| Start | 0 | 25 | 100 | 500 Schritte |
|---|---:|---:|---:|---:|
| Strahlen | 0,02 s | 0,10 s | 0,32 s | 1,42 s |
| `tsp_fill` | 0,27 s | 0,35 s | 0,68 s | 1,62 s |
| dit630 | 0,36 s | 0,43 s | 0,69 s | 1,67 s |
| unet630 / old500 | 0,83 / 0,84 s | 0,90 / 0,91 s | 1,09 / 1,09 s | 2,09 / 2,12 s |

- **dit630 gegen Strahlen:** Das Netz mit 100 Schritten braucht 0,69 s, Strahlen mit 500 Schritten 1,42 s. Trotz halber Zeit ist der Fehler des Netzes im Median beim 0,77-Fachen (besser auf 6 von 10 Formen). Das ist ein Hinweis, kein Nachweis.
- **Hinweis vom 02.01.2027** gemäß [Nachprüfung](reviews/test_plan_14b_review_r1.md). Erzeugung und Projektion der Tour benötigen im Median 0,238 s mit dem bisherigen exakten Teilschritt und 0,012 s mit 2-opt. Der Unterschied von 0,226 s erklärt einen Großteil der ursprünglichen 0,27 s vor der Optimierung. Zudem sind die 16 Kandidaten von `tsp_fill` leicht verrauschte Kopien einer Tour. Aussagen zu Zeitgewinn und Hindernissen gelten nur gegenüber diesem konkreten Vergleichsverfahren ([14b](14b_test_plan.md)).
- **dit630 gegen `tsp_fill`:** ähnliche Medianzeit bei 100 Schritten, Fehler im Median beim 0,67-Fachen (7 von 10 Formen). Beide Fehlerverhältnisse gelten für E_arclen und den besten von 16 Kandidaten. Die 95-%-Intervalle betragen [0,47 bis 1,20] und [0,44 bis 1,09] (`e2_main/val/timing_error.csv`).
- **unet630 und old500** benötigen ohne Optimierung 0,83 bzw. 0,84 s für die gesamte Pipeline. In dieser Zeit schafft `tsp_fill` im Median bereits 100 Adam-Schritte.
- Ein Zeitvergleich bis 1,5 × R* ist wegen der Sättigung nicht möglich.

## RQ2.4 · Bleibt die Bahn glatt? (Familie F2c)

Ruck bei konstanter Geschwindigkeit nach geteilt durch vor der Verfeinerung, derselbe dit630-Kandidat, N = 1. Alle Tests sind nach Holm signifikant (p < 10⁻⁶), der Ruck steigt auf jeder Dichte.

| Löser (Schritte) | VAL | CONF25 |
|---|---|---|
| Adam (1 000) | 2,22 [1,98; 2,41] | 2,02 [1,88; 2,19] |
| TSVEC (1 000) | 2,29 [1,98; 2,53] | 2,19 [1,96; 2,41] |
| Sun (600) | 1,93 [1,60; 2,11] | 1,79 [1,48; 2,12] |

- Nach 25 Adam-Schritten beträgt der Faktor 1,07 auf beiden Formsätzen, nach 100 Schritten 1,40 auf VAL und 1,35 auf CONF25. Diese Zwischenwerte sind explorativ.
- **Zeitbasis** · In Parameterzeit liegt der Faktor nach 1 000 Adam-Schritten bei 0,86 (VAL, p = 0,16) bzw. 0,96 (CONF25, p = 0,46), jeweils unbereinigt. Der Ruck wird über dritte Differenzen auf einer normierten Zeitachse berechnet. Beim Resampling nach Bogenlänge ist die Geschwindigkeit je Bahn konstant, variiert aber mit der Bahnlänge. Die Messung belegt weder eine Änderung der Differenzierbarkeitsklasse noch einen physischen Ruck bei identischer Fahrgeschwindigkeit.
- Das 95. Perzentil der Krümmung steigt unter Adam bis Schritt 1 000 auf das 1,6- bis 1,9-Fache, die Länge um 14–18 %.
- Der geschätzte Ruckfaktor der Strahlen liegt unter 1 (0,85–0,92), `tsp_fill` steigt um 20–26 %. Bei N = 16 hat dit630 nach 1 000 Schritten trotzdem den niedrigsten medianen Ruck aller Starts (2,0–2,1 · 10⁴ gegen 2,3–2,5 · 10⁴ bei `tsp_fill` und Strahlen). Bei N = 16 können vor und nach der Verfeinerung verschiedene Kandidaten gewinnen.

![RQ2.4 Pareto-Verläufe: Ergodizität gegen Ruck bei konstanter Geschwindigkeit](section7a_seed_rq2_figures/fig_rq2_smoothness_pareto.png)

## Wie sicher ist das?

| Aussage | Sicherheit | Grund |
|---|---|---|
| Netzstart schlägt Strahlen roh und bei festem Budget | hoch | beide Formsätze, fast jede Dichte; explorative Familie, aber sehr kleine p-Werte |
| Kein nachgewiesener Rohvorteil gegen `tsp_fill`, old500 schlechter | hoch für old500, mittel für den Rest | registriert und auf CONF25 wiederholt; weite Intervalle bei dit630 und unet630 |
| Vorteil gegen `tsp_fill` bei 25–100 Adam-Schritten | mittel | gleiche Richtung auf beiden Sätzen, auf CONF25 für E_arclen p ≈ 0,06 |
| dit630, N = 1, Ruck nach Bogenlängen-Resampling steigt deutlich | hoch | registriert, alle Dichten, beide Sätze; gilt für Adam in Parameterzeit offen |
| Zeitvorteil gegen Strahlen | niedrig | nur zehn Formen, ein Start, ein Rechner |

**Grenzen**
- R* ist nicht auskonvergiert. Auf fünf Formen fanden längere Läufe im Median 16 % kleinere Werte (E_arclen). Die Verhältnisse zwischen zwei Starts ändert das nicht, die Schwellenquoten schon.
- `tsp_fill` und die Netze kennen beide das Ziel. Beim Active Sensing ist das Ziel nur geschätzt, dort gilt RQ1.
- Nicht abgedeckt sind Hindernisse und stark abweichende Formen (E2.3) sowie der Einfluss von ODE-Schritten und Poolgröße (E2.6).

## Stratifizierung nach Formfamilie (Auftrag §7a, explorativ, geprüft)

**Stand 24.12.2026 · Autor: Antigravity (#121) · Status: [durch Claude Code geprüft, 26.12.](reviews/section7a_families_failures_review_r1.md).** Read-only-CPU-Auswertung über `e2_1_curves_val` (24 unabhängige Dichten: `glyph n=7` mit zusammengelegtem Paar `A`/`greek_upper_0`, `gmm n=6`, `ana_poly n=7`, `organic n=4`) und `e2_5_curves_conf` (25 Dichten: `8/6/7/4`). Alle Gruppen sind klein (`small_n = True`, keine neuen Haupt-Holm-Familien). Quellen: `section7a_families_failures/rq2_family_{summary,contrasts}.csv`, [family_stratification_summary.png](section7a_families_failures/family_stratification_summary.png).

Gepaarte Fehlerfaktoren **`dit630` relativ zur Vergleichsmethode** (< 1 = `dit630` besser; Median mit 95-%-Dichte-Bootstrap-KI) sowie Glattheitsfaktor (Ruck nach/vor Verfeinerung, `N = 1`, konstant-geschwindigkeitsskaliert):

| Panel | Familie (n) | Roh S1 (N=1) `E_arclen` vs `tsp_fill` | Adam 100 (N=16) `E_arclen` vs `tsp_fill` | Adam 100 (N=16) `E_param` vs `tsp_fill` | Adam 100 (N=16) `E_arclen` vs `ray` | Glattheit `dit630` N=1 Adam 1 000 / S1 |
|---|---|---|---|---|---|---|
| VAL | Glyphs (7) | 0,76 [0,62; 0,82] (6/7) | 0,74 [0,70; 0,87] (7/7) | 0,65 [0,54; 0,84] (7/7) | 0,18 [0,16; 0,29] (7/7) | 2,35 [2,17; 3,02] (7/7 schlechter) |
| VAL | GMM (6) | 1,17 [0,62; 1,89] (2/6) | 0,73 [0,56; 0,97] (5/6) | 0,50 [0,42; 1,32] (4/6) | 0,30 [0,27; 0,35] (6/6) | 2,07 [1,73; 2,41] (6/6 schlechter) |
| VAL | Ana. Polygone (7) | 0,48 [0,46; 1,33] (4/7) | 0,63 [0,54; 1,29] (5/7) | 0,49 [0,42; 0,75] (7/7) | 0,13 [0,05; 0,20] (7/7) | 2,15 [1,68; 2,49] (7/7 schlechter) |
| VAL | Organic (4) | 1,29 [0,58; 4,50] (2/4) | **1,16** [0,58; 2,86] (2/4) | 0,68 [0,32; 2,19] (2/4) | 0,12 [0,04; 0,15] (4/4) | 2,05 [1,42; 2,58] (4/4 schlechter) |
| CONF25 | Glyphs (8) | 0,88 [0,51; 1,49] (6/8) | 0,76 [0,44; 1,02] (5/8) | 0,74 [0,56; 1,15] (6/8) | 0,13 [0,12; 0,25] (8/8) | 2,01 [1,81; 2,18] (8/8 schlechter) |
| CONF25 | GMM (6) | 1,70 [0,87; 2,63] (1/6) | 0,71 [0,58; 1,07] (5/6) | 0,57 [0,35; 0,77] (6/6) | 0,30 [0,19; 0,44] (6/6) | 1,91 [1,60; 2,18] (6/6 schlechter) |
| CONF25 | Ana. Polygone (7) | 0,80 [0,51; 1,98] (4/7) | 0,65 [0,59; 0,88] (6/7) | 0,56 [0,47; 0,95] (6/7) | 0,08 [0,06; 0,13] (7/7) | 2,24 [1,98; 2,99] (7/7 schlechter) |
| CONF25 | Organic (4) | 3,30 [0,51; 4,69] (1/4) | **3,07** [0,75; 9,80] (1/4) | 0,94 [0,70; 2,84] (2/4) | 0,14 [0,09; 0,26] (4/4) | 2,08 [1,50; 2,76] (4/4 schlechter) |

- **Gegen reflektierte Strahlen (`ray`) gewinnt `dit630` nach 100 Adam-Schritten in jeder Formfamilie auf allen Dichten** (`24/24` VAL und `25/25` CONF25 bei `E_arclen`, Faktor `0,08–0,30`; auch bei `E_param` `0,12–0,32`).
- **Der Gesamtvorteil gegenüber `tsp_fill` bei Adam 25–100 wird von `organic` (`n = 4`) gebremst.** In `glyph`, `gmm` und `ana_poly` liegt `dit630` nach 25 und 100 Adam-Schritten auf beiden Panels konsistent vor `tsp_fill` (`E_arclen` `0,53–0,84`, `17/20` VAL und `16/21` CONF25 besser bei Adam 100; `E_param` `0,49–0,74`, `18/20` VAL und `18/21` CONF25). Bei **`organic`** ist `tsp_fill` dagegen bei `E_arclen` schon roh überlegen (CONF25 Median `14,3 × R*` gegen `36,9 × R*` bei `dit630`) und bleibt auch nach 100 bzw. 1 000 Adam-Schritten vorn (`3,07×` bzw. `1,65×` auf CONF25; `1,16×` bzw. `1,05×` auf VAL). Das erklärt mit, warum der CONF25-Gesamttest mit N = 16 bei Adam 100 knapp über `0,05` blieb (`p = 0,063`). Bei `N = 1` roh (S1) liegt `tsp_fill` zudem auf beiden Panels auch bei `gmm` vor `dit630` (`1,17×` VAL, `1,70×` CONF25), während mit 16 Kandidaten und 100 Adam-Schritten `dit630` vorn liegt (`0,73×` / `0,71×`).
- **Glattheitsverlust durch Verfeinerung gilt familieneinheitlich.** Nach 1 000 Adam-Schritten (und 600 Sun-Schritten: Faktor `1,43–2,49×`) steigt der konstant-geschwindigkeitsskalierte Ruck von `dit630` in jeder einzelnen der `24` VAL- und `25` CONF25-Dichten (`1,91–2,35×`).

## Nicht-Fourier-Metrikprüfung (Sinkhorn-Divergenz & RBF-MMD) und 25-Formen-Panels (Abschnitt 7a)

**Explorativ, [nach Korrekturen geprüft](reviews/section7a_nonfourier_panels_review_r1.md) (Antigravity #124, Codex #125).** Zur Prüfung, ob die RQ2-Ergebnisse an der Fourier-Metrik hängen (vgl. [03_related_work.md](03_related_work.md) §1.2), wurden alle gespeicherten Gewinnerbahnen (`winner_xy`, `3 000` Bahnen auf VAL über 8 Verfahren und `2 250` auf CONF25 über 6 Verfahren; fünf Regime `N1_S1`, `N16_S1`, `N16_A25`, `N16_A100`, `N16_A1000`) bogenlängen-äquidistant auf `M = 128` Punkte neu abgetastet und mit zwei sample-basierten Nicht-Fourier-Abständen gegen die Zieldichte bewertet: (1) entropische debiased Wasserstein-2-Sinkhorn-Divergenz (`geomloss`, `p = 2`, `blur = 0,05`, `scaling = 0,8`) gegen die exakt 2×2-blockintegrierte 32×32-Zieldichte (`sinkhorn_32`) sowie (2) mehrskalige isotrope RBF-MMD (`σ ∈ {0,03; 0,06; 0,12; 0,24}`) gegen die 64×64-Rastermassen (`mmd_64`). Beide Maße legen die Masse an Zellmitten. Die Stichproben des Dichtegenerators schließen dagegen die Gebietsgrenzen ein. Massen ≤ 10⁻¹² werden vor der Neunormierung verworfen. Die Sinkhorn-Divergenz verwendet halbe quadratische Transportkosten und entropische Regularisierung. Ausgaben: [section7a_nonfourier_panels/](section7a_nonfourier_panels/).

1. **Sehr hohe Übereinstimmung mit `E_arclen`, starker Abfall von `E_param` nach Verfeinerung** ([rq2_nonfourier_correlations.csv](section7a_nonfourier_panels/rq2_nonfourier_correlations.csv), Median der form-internen Spearman-Korrelation [95-%-KI] über `24` gemergte VAL- bzw. `25` CONF25-Dichten):

| Panel | Regime | `Sinkhorn` vs. `E_arclen` | `MMD` vs. `E_arclen` | `Sinkhorn` vs. `E_param` | `MMD` vs. `E_param` |
|---|---|---:|---:|---:|---:|
| VAL | Alle 5 Regime (`3 000`) | **0,983** [0,979; 0,986] | **0,979** [0,977; 0,981] | 0,703 [0,657; 0,780] | 0,688 [0,634; 0,773] |
| VAL | `N1_S1` / `N16_A25` / `N16_A100` | 0,974 / 0,962 / 0,939 | 0,942 / 0,957 / 0,947 | 0,948 / 0,905 / 0,775 | 0,906 / 0,905 / 0,787 |
| VAL | `N16_A1000` (letztes Budget) | **0,832** [0,743; 0,926] | **0,851** [0,550; 0,890] | **0,277** [0,070; 0,377] | **0,221** [−0,004; 0,329] |
| CONF25 | Alle 5 Regime (`2 250`) | **0,979** [0,972; 0,983] | **0,973** [0,972; 0,977] | 0,652 [0,520; 0,701] | 0,614 [0,506; 0,674] |
| CONF25 | `N1_S1` / `N16_A25` / `N16_A100` | 0,959 / 0,955 / 0,940 | 0,926 / 0,944 / 0,936 | 0,903 / 0,872 / 0,657 | 0,856 / 0,864 / 0,635 |
| CONF25 | `N16_A1000` (letztes Budget) | **0,856** [0,794; 0,940] | **0,787** [0,674; 0,870] | **0,232** [0,146; 0,304] | **0,220** [0,079; 0,401] |

   - **Befund für die offene Metrikwahl:** Beide Nicht-Fourier-Maße (Optimal Transport und Kern-MMD bei konstanter Geschwindigkeit) folgen `E_arclen` über alle Regime hinweg eng (`ρ = 0,79–0,98`), während `E_param` nach 1 000 Adam-Schritten weitgehend entkoppelt (`ρ = 0,22–0,28`).

2. **Die Richtung der Unterschiede bleibt für die meisten Vergleiche erhalten** ([rq2_nonfourier_contrasts.csv](section7a_nonfourier_panels/rq2_nonfourier_contrasts.csv), [fig_rq2_nonfourier_comparison.png](section7a_nonfourier_panels/fig_rq2_nonfourier_comparison.png)):
   - Über alle 80 gepaarten Kontraste (`4` Netze × `2` Baselines × `5` Regime × `2` Panels) stimmen `sinkhorn_32` in **75/80** und `mmd_64` in **74/80** Fällen in der Richtung mit `E_arclen` überein; bei allen Kontrasten mit `E_arclen` `p_raw < 0,05` beträgt die Richtungsübereinstimmung **59/59 (100 %)** für beide Nicht-Fourier-Metriken. In dieser anhand von `E_arclen` ausgewählten Teilmenge unterschreiten 56 Sinkhorn- und 54 MMD-Tests ebenfalls 0,05. Diese p-Werte sind unkorrigiert. Alle drei Maße bewerten dieselben, nach Bogenlängenenergie ausgewählten Pfade bei konstanter Geschwindigkeit. Der Vergleich prüft weder eine neue Kandidatenauswahl noch die Ausführung in Parameterzeit.
   - Gepaartes Median-Verhältnis `dit630 / Baseline` (`< 1` besser für `dit630`, `[95-%-KI]`):
     - **`dit630 / ray`:** bis einschließlich Adam 100 auf **24/24** VAL- und **25/25** CONF25-Dichten besser unter Sinkhorn (`N1_S1` `0,091 / 0,090`, `N16_A25` `0,169 / 0,194`, `N16_A100` `0,347 / 0,287`, `N16_A1000` `0,834 / 0,717`) und MMD (`0,447 / 0,417` bis `0,937 / 0,898`, alle `p_raw < 0,00872`). Bei Adam 1 000 gewinnt dit630 auf VAL nach Sinkhorn auf 19/24 und nach MMD auf 15/24 Dichten, auf CONF25 jeweils auf 20/25.
     - **`dit630 / tsp_fill` (CONF25):** roh `N1_S1` kein Vorteil (`1,240` Sinkhorn, `1,001` MMD, `1,217` `E_arclen`), nach 25 und 100 Adam-Schritten (`N = 16`) im Median vor `tsp_fill` (`A100`: `0,807` [0,730; 0,972] Sinkhorn `18/25`, `0,947` [0,866; 0,986] MMD `17/25`, `0,761` `E_arclen` `17/25`), bei `A1000` Angleichung (`0,974` / `0,971` / `1,020`). Auf CONF25 liegen bei A25 und A100 alle sechs unbereinigten p-Werte für diese drei Metriken über 0,05. Die Intervalle für den Median und die Rangtests prüfen unterschiedliche Aspekte. Auf VAL sind bei A25 und A100 jeweils 19–22/24 Dichten über die vier Maße besser (p_raw ≤ 0,014).
3. **Vollständige 25-Formen-Panels und Mean/Median/Max-Übersichten (Auftrag §2):**
   - RQ2-Panels (alle 25 Formen, Saat 0, N = 16, `dit630@0` vs. `dit630+A100`, jeweils der Stufengewinner): [fig_panel25_rq2_val.png](section7a_nonfourier_panels/fig_panel25_rq2_val.png) und [fig_panel25_rq2_conf25.png](section7a_nonfourier_panels/fig_panel25_rq2_conf25.png); vollständige Mean/Median/Max-Tabelle über alle 25 Formen: [table_panel25_rq2_stats.csv](section7a_nonfourier_panels/table_panel25_rq2_stats.csv).

## Systematische Prüfung alternativer Erklärungen (Abschnitt 7a, explorativ, geprüft)

**Stand 24.12.2026 · Autor: Antigravity · Status: [durch Claude Code geprüft, 26.12.](reviews/section7a_alt_explanations_review_r1.md).** Zur Prüfung alternativer Erklärungen (Auftrag §7a: Kandidatenauswahl/Vielfalt, Pfadlänge, Startposition, Projektionsstufe S0→S1) wurden sämtliche gespeicherten `N = 16`-S1-Kandidatenpools (`600` VAL- und `450` CONF25-Zellen = `16 800` Einzelbahnen, Abweichung der 1 050 neu bestimmten Minima von den gespeicherten S1-Siegerenergien in den Zell-JSONs `max_rel_err = 0,0` auf beiden Panels) sowie alle `N = 1`- und `N = 16`-Kurven read-only auf der CPU ausgewertet. Ausgaben: [section7a_alt_explanations/](section7a_alt_explanations/) und Übersichtsgrafik [fig_alternative_explanations.png](section7a_alt_explanations/fig_alternative_explanations.png).

1. **Kandidaten-Vielfalt und Best-of-16-Selektionsbeitrag (klärt den offenen Punkt aus RQ2.1):**
   - **15-fache Pool-Vielfalt gegenüber `tsp_fill`** ([rq2_pool_diversity_summary.csv](section7a_alt_explanations/rq2_pool_diversity_summary.csv)): Die überwachten Netze erzeugen stark streuende Pools (`pool_spread` Median VAL/CONF25: `dit630` `0,305 / 0,308`, `unet630` `0,354 / 0,363`, `old500` `0,280 / 0,285`), während die leicht verrauschten `tsp_fill`-Kopien eng beisammen liegen (`0,019 / 0,020`; `selfsup` `0,091 / 0,093`, 16-Winkel-Strahl `ray` `0,619 / 0,619`). Entsprechend senkt Best-of-16 den Fehler relativ zum Pool-Median (`E_min / E_median`) bei `dit630` auf **`0,543 / 0,556×`** (`unet630` `0,511 / 0,499×`, `old500` `0,522 / 0,504×`), bei `tsp_fill` dagegen nur auf **`0,861 / 0,839×`** (`ray` `0,412 / 0,455×`).
   - **Gegen `tsp_fill` profitiert `dit630` stärker von der Auswahl des besten S1-Kandidaten** ([rq2_pool_decomposition_contrasts.csv](section7a_alt_explanations/rq2_pool_decomposition_contrasts.csv), `E_arclen`, gepaarter Faktor `dit630 / Baseline` [< 1 = `dit630` besser]):

| Vergleich (`E_arclen`) | Panel | `S1 N=1` (Einzelzug) | `S1 N=16` Pool-Median | `S1 N=16` Best-of-16 | Selektions-Delta (`best/med`) | `A25 N=1` vs. `A25 N=16` | `A100 N=1` vs. `A100 N=16` |
|---|---|---:|---:|---:|---:|---:|---:|
| `dit630 / tsp_fill` | VAL | 0,781 (p=0,39) | 0,725 (p=0,36) | **0,505** (p=0,002) | **0,672** (24/24, p=1,2·10⁻⁷) | 0,859 (p=0,24) vs. **0,678** | 0,925 (p=0,55) vs. **0,728** |
| `dit630 / tsp_fill` | CONF25 | 1,217 (p=0,25) | 1,063 (p=0,22) | 0,802 (p=0,16) | **0,681** (25/25, p=6,0·10⁻⁸) | 0,976 (p=0,96) vs. **0,713** | 1,003 (p=0,92) vs. **0,761** |
| `dit630 / ray` | VAL | **0,077** (24/24) | **0,089** (24/24) | **0,112** (24/24) | 1,218 (p=4,3·10⁻⁴) | **0,043** vs. **0,080** | **0,114** vs. **0,174** |
| `dit630 / ray` | CONF25 | **0,072** (25/25) | **0,102** (25/25) | **0,118** (25/25) | 1,152 (p=1,2·10⁻⁴) | **0,037** vs. **0,118** | **0,079** vs. **0,137** |

   - **Deutung:** Bei `N = 1` (ohne Pool-Auswahl und ohne Stein-Kopplung) sind `dit630` und `tsp_fill` auf CONF25 bei Adam 25, 100 und 1 000 praktisch gleichauf (`0,976`, `1,003`, `1,017`, alle `p ≥ 0,41`). Die Einzelzugmediane sind kein Äquivalenztest. Die günstigere Auswahl aus 16 Vorschlägen passt zur höheren Streuung bei `dit630`. Für `tsp_fill` entstehen die Kandidaten aus einer Tour mit leichtem Rauschen. Der Rohvergleich der Sieger ist auf CONF25 unsicher (p = 0,16). Nach Verfeinerung hängt der Vergleich zusätzlich von der Stein-Kopplung ab. Der isolierte Beitrag der Vielfalt ist damit offen. **Gegen `ray` wirkt Best-of-16 dagegen zugunsten von `ray`** (`Selektions-Delta 1,15–1,22`); `dit630` schlägt `ray` bereits bei `N = 1` auf `24/24` VAL- und `25/25` CONF25-Dichten bis Adam 1 000 (`0,488 / 0,515×`, `p ≤ 1,2·10⁻⁷`).
2. **Pfadlängen-Prüfung (`rq2_length_confound.csv`):**
   - Gegen `ray` sind `dit630`-Bahnen auf CONF25 bei N = 16 im Median **15–40 % kürzer** (`len_ratio` CONF25: `0,605` bei `S1 N=16`, `0,760` bei `A25`, `0,807` bei `A100`, `0,848` bei `A1000`). Mehr gefahrene Strecke erklärt diese Medianvorteile nicht.
   - Gegen `tsp_fill` ist `dit630` bei `A25–A100` geringfügig länger (`len_ratio` `1,05–1,13`, z. B. CONF25 `A100`: `3,60` vs. `3,54`), mit schwacher Korrelation über Dichten (`ρ = −0,10` bis `−0,29`). Auf **`organic`** (CONF25, `n = 4`, S1 bis Adam 100 bei N = 16) ist `dit630` ebenfalls länger als `tsp_fill` (`1,07–1,11×`), verliert dort aber `2,46–3,07×` in `E_arclen` — die `organic`-Schwäche ist also kein Pfadlängen-Defizit. Pool-intern korreliert Länge kaum mit `E_arclen` (Median |ρ| bis 0,102 bei den überwachten Netzen und bis 0,189 bei selfsup, jeweils Betrag des berichteten Medians).
3. **Stufen-Prüfung S0→S1 bei N = 1 (`rq2_stage_s0_s1.csv`):**
   - Bei N = 16 können die Sieger wechseln. Trotz `raw_start_error = 0,000` (`feasible = 1,00 → 1,00`) erhöht der S1-Spline-Refit + Konstantgeschwindigkeits-Resampling `E_arclen` bei `dit630` um **`+10–17 %`** (`1,167×` VAL, `1,098×` CONF25; `E_param` `+59–96 %`) und bei `unet630` um **`+12–13 %`**. Bei `old500` (`raw_start_error = 0,062–0,079`, `feasible 0,00 → 0,92`) beträgt `S1/S0` `1,13–1,15×`, bei `selfsup` (`0,418–0,457`, `0,00 → 1,00`) dagegen **`1,65–1,95×`** (`E_param` `2,07–2,24×`).
4. **Startpositions-Sensitivität (`rq2_start_sensitivity.csv`, nächster vs. fernster Start je Form):**
   - `dit630` schlägt `ray` bei nahen wie fernen Starts auf `24/24` VAL- und `25/25` CONF25-Dichten (`near/far = 0,81–0,99`, `p ≥ 0,19`). Gegen `tsp_fill` bei `A25/A100 N=16` auf CONF25 schneidet `dit630` im gepaarten Vergleich bei fernen Starts günstiger ab (`0,70 / 0,85` fern vs. `0,75 / 0,81` nah, gepaartes `near/far = 1,19 / 1,26`, `p = 0,034 / 0,037`). Die Mediane der Einzelgruppen können dabei eine andere Richtung zeigen als der Median der gepaarten Quotienten. Die p-Werte sind unbereinigt. Bei `selfsup` wächst der S0→S1-Projektionsverlust erwartungsgemäß stark mit der Startdistanz zum Träger (`near 1,47×` vs. `far 1,94–2,27×`, `p = 0,009 / 0,027`, `ρ = +0,37 / +0,48`).

## Start-Stabilität und Varianzzerlegung (Abschnitt 7a, explorativ, geprüft)

**Stand 24.12.2026 · Autor: Antigravity · Status: [durch Claude Code geprüft, 26.12.](reviews/section7a_seed_rq2_figures_review_r1.md).** Über alle 3 Starts je Form auf VAL (`e2_1_curves_val`, 24 unabhängige Dichten) und CONF25 (`e2_5_curves_conf`, 25 Dichten) wurde per unbalancierter Einweg-Zufallseffekt-ANOVA (`variance_decomposition.csv`) die Varianz von `log(E_arclen/R*)` und `log(jerk_constant)` in Form- (`σ_b²`) und Startvarianz (`σ_w²`) zerlegt sowie die Einzelstart- und Leave-One-Start-Out-(LOSO-)Stabilität aller Kernkontraste geprüft (`seed_contrast_stability.csv`, `seed_rank_stability.csv`, [fig_seed_stability_variance.png](section7a_seed_rq2_figures/fig_seed_stability_variance.png)):

- **Formvarianz dominiert (`ICC` Median `0,511` VAL / `0,571` CONF25 für `log(E_arclen/R*)`):** Unter dem Einwegmodell würden unendlich viele Starts je Form den Standardfehler des Gesamtmittels im Median nur um **`12,9 %` (VAL) / `10,6 %` (CONF25)** senken.
- **Ausgewählte gepaarte Kontraste hängen stark von der Form ab:** Bei `dit630 / tsp_fill` (`Adam 25/100, N = 16`) auf CONF25 beträgt **`ICC = 0,79`** (maximaler SE-Gewinn `3 → ∞` Starts nur **`4,2 %`**), bei `dit630 / ray` **`ICC = 0,57–0,64`** (`8,2–10,6 %`) und bei `F2a old500 / tsp_fill` **`ICC = 0,63–0,64`** (`8,4–8,6 %`). Die Modellrechnung betrifft den Standardfehler eines Mittelwerts bei nominell drei Starts. Sie quantifiziert weder die Teststärke für den Median noch die Streuung über Trainingsläufe.
- **Einzelstart- und LOSO-Stabilität:** Die folgenden ausgewählten RQ2-Kontraste (`old500 / tsp_fill` F2a, `dit630 / ray` bei Adam 25/100/1 000, alle drei `F2c`-Ruckanstiege bei Adam/TSVEC/Sun) zeigen auf beiden Panels **`3/3` Einzelstart- und `3/3` LOSO-Übereinstimmung** in Vorzeichen und `p < 0,05` (z. B. CONF25 `dit630 / ray` bei Adam 100: Einzelstarts `0,17 / 0,13 / 0,19`, `F2c` Adam: `2,19 / 2,13 / 1,91`). Die Einzelstart-Rangfolge nach E_arclen/R* korreliert in `S1`, `A25` und `A100` sehr hoch (`ρ̄ = 0,87–0,97`) und flacht erst bei `A1000` auf CONF25 ab (`ρ̄ = 0,58`), wo fünf Verfahren zwischen `1,6` und `1,7 × R*` eng beisammenliegen.

## Plan-Nachprüfungen P10, RQ2.3 und P12: Mehr-Löser-Laufzeit, Äquivalenzanteile und physikalische Glattheit (explorativ, nach Korrekturen geprüft)

**Stand 24.12.2026 · Autor: Antigravity · Status: [Prüfung #136, Claude Code, 26.12.](reviews/plan_gaps_audit_review_r1.md).** Vier im Forschungsplan (`02_research_plan.md` P10, P12, §2) vorgesehene, aber bisher offene Read-only-CPU-Auswertungen wurden auf `e2_2t_time_val` (`5 760` Messungen über alle drei Löser), `e6_2_time_val` (`2 160` Messungen) sowie den vollständigen VAL-, CONF25- und E2.1-T-Kurven nachgerechnet (`analyze_plan_gaps.py`, `7/7` Unit-Tests in `tests/test_plan_gaps.py` bestanden; Ausgaben unter [plan_gaps_audit/](plan_gaps_audit/)).

1. **Plan-P10-Validierung interpolierter Zeiten (`p10_interpolation_validation.csv`) und Mehr-Löser-Laufzeiten (`p10_timing_summary.csv`, `p10_multisolver_time_error.csv`):**
   - **Proportionale Zeitverteilung (`K/500 · t(500)`, altes `solver_adapters`-Muster) scheitert an der P10-Schwelle (`≤ 15 %`):** nur `30/144` Zellen in `e2_2t_time_val` bestehen (bei `K = 0` `0/48` mit `100 %` Fehler; bei `K = 25` `6/48`, Medianfehler `38,3 %`, bis `88,3 %` bei gelernten Netzen).
   - **Zweipunkt-Linearinterpolation (`t(0) + (K/500)(t(500) − t(0))`):** besteht auf `89/96` Zellen im Median (`43/48` bei `K = 25`, Medianfehler `6,4 %`; `46/48` bei `K = 100`, `4,1 %`), darunter `100 %` aller gelernten Netze in `e2_2t_time_val` und `e6_2_time_val`, verfehlt aber die `15 %`-Grenze auf **7/96 Zellen** (u. a. `adam tsp_fill K=100` `−20,3 %`, `adam ray K=25` `−17,3 %`, `sun N=1 lawn/ray/rw K=25` `−15,9` bis `−19,9 %` wegen nicht-linearer Startkosten). Gemäß P10 bleiben deshalb für Methodenvergleiche die **gemessenen Stützpunkte** maßgeblich.
   - **Amortisation der Netzinferenz bei langsamem Löser (Sun FM-Stein, `N = 16`, 10 VAL-Formen, deskriptiv):** Während 100 Adam- oder TSVEC-Schritte nur `0,32–0,69 s` kosten (wodurch `dit630` mit `0,36 s` Rohzeit keinen belegten Zeitvorteil gegen `ray@500` erreicht), benötigen 100 bzw. 500 Sun-Schritte **`3,38–3,95 s`** bzw. **`17,11–17,49 s`** (`selfsup` `0,043 s` roh, `unet630/old500` `0,83–0,84 s`). Unter Sun schlägt `dit630` deshalb bereits bei einem Drittel bis Viertel der gemessenen Wanduhrzeit sowohl Strahlen als auch `tsp_fill` auf nahezu allen Formen:
     - `dit630@25` (`1,20 s`) vs. `ray@100` (`3,38 s`, **0,36× Zeit**): `E_arclen`-Faktor **0,28 [0,16; 0,42]** (`10/10` Formen), `E_param` `0,22` (`9/10`).
     - `dit630@25` (`1,20 s`) vs. `tsp_fill@100` (`3,70 s`, **0,33× Zeit**): `E_arclen`-Faktor **0,56 [0,44; 0,70]** (`10/10` Formen), `E_param` `0,67` (`7/10`).
     - `dit630@100` (`3,95 s`) vs. `tsp_fill@500` (`17,14 s`, **0,23× Zeit**): `E_arclen`-Faktor **0,55 [0,36; 0,89]** (`8/10` Formen), `E_param` `0,73` (`8/10`).

2. **Plan-RQ2.3-Äquivalenzanteil („Wann ist ein naiver Start gleich gut?“: `|log(E_Netz/E_Basis)| < log 1,1`, `rq2_naive_equivalence.csv`):**
   - **Gegen Strahlen (`ray`, `N = 16`, `E_arclen`):** Bei Adam 25 und 100 gewinnt `dit630` auf **`100 %`** der Dichten um > 10 % (`24/24` VAL, `25/25` CONF25; `0 %` äquivalent). Selbst nach 1 000 Adam-Schritten bleibt `dit630` auf **`88 %` (VAL) bzw. `92 %` (CONF25)** um > 10 % besser (`8 %` äquivalent, `0–4 %` `ray` besser); bei Sun 600 sind es `88 % / 92 %`.
   - **Gegen `tsp_fill` (`N = 16`, `E_arclen`):** Auf CONF25 gewinnt `dit630` bei Adam 25 bzw. 100 auf **`60 %` (`15/25`) bzw. `64 %` (`16/25`)** um > 10 %, `16–20 %` (`4–5/25`) liegen innerhalb `±10 %` äquivalent und `20 %` (`5/25`) zugunsten `tsp_fill` (VAL: `83 % / 71 %` > 10 % besser, `4–8 %` äquivalent, `12–21 %` schlechter). Nach 1 000 Adam-Schritten auf CONF25 sind `tsp_fill` und `dit630` ausgeglichen (`36 %` `dit630` > 10 % besser, **`24 %` äquivalent**, `40 %` `tsp_fill` > 10 % besser; bei `N = 1` Adam 100 `40 % / 20 % / 40 %`). Unter Sun 600 bleibt `dit630` auf **`75 %` (VAL) bzw. `72 %` (CONF25)** um > 10 % vor `tsp_fill` (`4–8 %` äquivalent); unter gekoppeltem `TSVEC β = 100` (`K = 100`) liegt dagegen `tsp_fill` auf `100 %` (`49/49`) vorn, während ungekoppeltes TSVEC das Bild umkehrt (`83 %` VAL / `76 %` CONF25 > 10 % zugunsten `dit630`). Gegen `ray` hat `dit630` unter ungekoppeltem TSVEC ab 100 Schritten keinen klaren Vorteil mehr (Medianfaktor `1,00 / 0,87` bei 100 und `1,05 / 1,03` bei 1 000).

3. **Plan-P12-Glattheit bei konstanter physikalischer Geschwindigkeit (`v = 1`) und Randkontakte (`rq2_smoothness_{ratios,absolute}.csv`):**
   - **Klärung des Längenvorbehalts aus RQ2.4 (`dit630`, `N = 1`, derselbe Kandidat nach/vor Verfeinerung):** Da `acc_constant` und `jerk_constant` auf fester normierter Dauer `T = 1` ausgewertet werden, skaliert die reale physikalische Beschleunigung bei konstanter Fahrgeschwindigkeit `v = 1` exakt mit `acc_phys = acc_constant / L²` und der physikalische Ruck mit `jerk_phys = jerk_constant / L³` (im Unit-Test an Kreisbögen überprüft). Die Pfadverlängerung (`L = 1,12–1,18×`, also `L³ ≈ 1,41–1,64×`) entspricht auf der Log-Skala bei Adam und TSVEC rund 60–74 % des `2,0–2,3×`-Anstiegs von `jerk_constant`, bei Sun rund 50 % (VAL) und 42 % (CONF25). **Ein physikalischer Rauheitsanstieg bleibt bei voller Verfeinerung über alle drei Löser bestehen.** Nach 25 Adam-Schritten ist keine Änderung erkennbar, Gleichwertigkeit wurde nicht getestet:
     - **Adam 25:** `jerk_phys` **0,97 [0,90; 1,12]** (VAL) / **0,97 [0,90; 1,08]** (CONF25), `acc_phys` `0,98 / 0,99`, `curvature_p95` `1,06 / 1,01` (kein Verlust erkennbar).
     - **Adam 100:** `jerk_phys` `1,19 [1,07; 1,37]` (VAL) / `1,07 [0,99; 1,20]` (CONF25), `acc_phys` `1,06 / 1,02`, `curvature_p95` `1,36 / 1,17`.
     - **Adam 1 000:** `jerk_phys` **1,37 [1,12; 1,51]** / **1,20 [1,03; 1,42]**, `acc_phys` `1,15 / 1,10`, `curvature_p95` `1,88 / 1,64` (bei `jerk_param` `0,86 / 0,96`).
     - **TSVEC 1 000 (`N = 1`):** `jerk_phys` **1,34 [1,06; 1,55]** / **1,26 [1,10; 1,48]**, `acc_phys` `1,16 / 1,14`, `curvature_p95` `1,77 / 1,88` (`jerk_param` `0,83 / 0,92`).
     - **Sun 600:** `jerk_phys` **1,39 [1,19; 1,57]** / **1,40 [1,07; 1,60]**, `acc_phys` `1,17 / 1,17`, `curvature_p95` `1,49 / 1,48` — und **nur bei Sun** verdoppelt sich zugleich der Parameterzeit-Ruck (`jerk_param` **1,81 / 1,95×**), möglicherweise, weil Sun direkt auf Wegpunkten statt auf B-Spline-Kontrollpunkten arbeitet. Das ist eine Hypothese, kein Test von C23/C24.
   - **Randkontakte (`< 0,01` zum Rand) und Zulässigkeit (`CONF25, N = 16`):** Roh auf Stufe S1 sind `dit630` und `unet630` zu `98,7 %` zulässig (`0,01–0,03` Randpunkte im Mittel, `1–3 %` Läufe mit Kontakt), `old500` und `selfsup` zu `94,7 %` (`old500` `0,56` Randpunkte, `11 %` Kontakt), `tsp_fill` zu `97,3 %` (`0,24` Randpunkte). **Adam und TSVEC erreichen bei `K = 100` und `1 000` über alle sechs Arme `100,0 %` Zulässigkeit (`0,00 %` außerhalb, `0,00` Randpunkte)**, während **Sun 600** auf `96,0–98,7 %` (`1–7 %` Randkontakt) abfällt. Gekoppeltes `TSVEC β = 100` (`N = 16, K = 1 000`) treibt zudem `curvature_p95` der überwachten Netze auf **`101,0–117,8`** (knapp dreimal so hoch wie Adam `38,6–40,4` oder ungekoppeltes TSVEC `36,4–42,8`) — ein geometrischer Ausdruck der Schwarmabstoßung aus #57/#60.

![Plan-Nachprüfungen RQ2: P10-Zeitinterpolation, RQ2.3-Äquivalenzanteile, P12-physikalische Glattheit und Randkontakte](plan_gaps_audit/fig_rq2_plan_gaps.png)

## Trainingsdaten-, Lehrer- und `organic`-Prüfung (explorativ, nach Korrekturen geprüft)

**Stand 24.12.2026 · Autor: Antigravity · Status: [Prüfung #136, Claude Code, 26.12.](reviews/teachers_c18_c30_review_r1.md).** Zur Klärung des Lehrer-Benchmarks (Auftrag §3a.7 / RQ2.1) und der im Formfamilien-Audit gefundenen `organic`-Schwäche von `dit630` gegen `tsp_fill` wurden beide Trainingsdatenbanken (`transfer/ergodic_dataset_lm_nxi25.db`, 7 032 Zeilen, davon 3 480 Wahrheits-Lehrerbahnen vollständig ausgewertet; `transfer/ergodic_dataset_775.db`, alle 775 Sun-FM-Stein-Lehrerbahnen) strikt read-only mit identischen RQ2-Metriken ausgewertet (`analyze_teachers_c18_c30.py`, `7/7` Unit-Tests inkl. reiner NumPy-Äquivalenz `< 10⁻⁵` gegen `confirm_shapes.grid`, Ausgaben unter [teachers_c18_c30/](teachers_c18_c30/)).

1. **Mögliche Gründe der `organic`-Schwäche von `dit630` (`organic_rootcause_table.csv`, `teacher_dataset_composition.csv`):**
   - **Massive Unterrepräsentation im Training (4,05 % statt 16 %):** In `ergodic_dataset_lm_nxi25.db` (`train`, 3 408 Wahrheitszeilen, Trainingsbasis für `dit630`, `unet630` und W8) entfallen **`51,32 %` (1 749)** auf `glyph`, **`22,36 %` (762)** auf `gmm`, **`22,27 %` (759)** auf `ana_poly` — aber nur **`4,05 %` (138)** auf `organic` (**12,7× weniger als `glyph`**, **4,1× unterrepräsentiert** gegenüber dem 16-%-Anteil in VAL und CONF25; ähnlich in `ergodic_775`: nur `46/750 = 6,13 %`).
   - **Zwei andere Erklärungen finden keine Stütze:** Weder sind die `organic`-Lehrerbahnen qualitativ schlechter (LM-Train-Median `E_arclen = 0,901`, `100 %` zulässig, `jerk_phys = 211,8`, `L = 3,50` — auf Augenhöhe mit `glyph` `0,868` und `ana_poly` `0,894`, besser als `gmm` `1,244`), noch liegen CONF25-`organic`-Formen weiter vom Training entfernt (`nearest_train H = 0,311`, näher als `glyph` `0,414` und `ana_poly` `0,469`). Die systematische Umkehr von `dit630 / tsp_fill` auf `organic` (CONF25 `2,46–3,07×` vs. `0,54–0,88×` auf `glyph`/`ana_poly`) passt zum **Trainingsdaten-Ungleichgewicht**, belegt es aber nicht als Ursache. Je Panel gibt es nur vier `organic`-Dichten (alle `p ≥ 0,25`), und `gmm` ist bei N = 1 roh ebenfalls schwächer als `tsp_fill`, obwohl es 22 % der Trainingsdaten stellt. Ein Training mit ausgeglichenen Familien wäre der direkte Test.

| Familie | LM-Train (`n` / %) | 775-Train (`n` / %) | Nächster Train-H (VAL / CONF25) | LM-Lehrer `E_arclen` / `L` | `dit630 / tsp_fill` S1 N=16 (VAL / CONF25) | `dit630 / tsp_fill` A100 N=16 (VAL / CONF25) |
|---|---:|---:|---:|---:|---:|---:|
| `glyph` | 1 749 (51,3 %) | 197 (26,3 %) | 0,297 / 0,414 | 0,868 / 5,00 | **0,45 / 0,54** | **0,74 / 0,76** |
| `gmm` | 762 (22,4 %) | 254 (33,9 %) | 0,172 / 0,184 | 1,244 / 4,47 | 0,80 / 1,29 | **0,73 / 0,71** |
| `ana_poly` | 759 (22,3 %) | 253 (33,7 %) | 0,496 / 0,469 | 0,894 / 2,51 | **0,36 / 0,57** | **0,63 / 0,65** |
| `organic` | **138 (4,05 %)** | **46 (6,13 %)** | 0,406 / 0,311 | 0,901 / 3,50 | **1,10 / 2,46** | **1,16 / 3,07** |

2. **Lehrer-Benchmark vs. `R*` und RQ2-Arme (`teacher_vs_rq2_val.csv`, `teacher_quality_val_and_train.csv` — Startpunkte nicht gepaart, §3a.7):**
   - **0/72 exakte Startpunkt-Übereinstimmungen** mit den RQ2-VAL-Starts (Startverteilung `ergodic_775`: stark in `[0,05; 0,25]²` unten links konzentriert, `55–60 %` in `[0,1; 0,9]²`; `lm_nxi25`: über `[0,1]²` verteilt, `67–79 %` in `[0,1; 0,9]²`). Der Vergleich dient daher strikt als ungepaarter Verteilungs-Benchmark auf denselben 24 VAL-Dichten.
   - **Niveau der LM-Lehrer und der Rohnetze:** Die `lm_teacher`-Bahnen (optimiert auf `E_param`, `K = 16`, `100 %` zulässig, glatt `jerk_param = 3 897`, `jerk_phys = 192`) erreichen im Median **`E_param = 0,050`** (`2,18 × R*_param`, 12–20× besser als rohes `dit630`), aber bei **`E_arclen` nur `0,723`** (`val`, 1 Start) bzw. **`0,759`** (`val + val_start`, 3 Starts; `13,3–14,7 × R*_arclen`). Der beste von 16 Rohpfaden von **`dit630` liegt mit `0,686` nahe am Median einzelner Lehrerbahnen.** Ein Einzelpfad (N = 1) liegt mit `1,144` deutlich darüber, und relativ zu R* bleibt auch N = 16 schlechter (`27,8` gegen `13,3`). Die Starts sind nicht gepaart, während `dit630+A25` (`0,247`) und `dit630+A100` (`0,138`) den Lehrer in `E_arclen` um den Faktor **3–5× übertreffen**.
   - **Sun-775-Lehrer (`old500`-Trainingsbasis) deutlich rauer und oft unzulässig:** `ergodic_775` (Sun FM-Stein, `val`, 24 Dichten) hat `E_arclen = 1,091` (`25,9 × R*`), `E_param = 0,517` (`12,1 × R*`), siebenmal höheren Parameterzeit-Ruck (`jerk_param = 27 426`), mehr als doppelte Krümmung (`curv95 = 52,3` vs. `19,8`) und nur **`83,3 %` (`train`, `gmm` nur `53,9 %`) bzw. `87,5 %` (`val`)** Zulässigkeit — was sowohl den Roh-Rückstand als auch die niedrigere S1-Zulässigkeit von `old500` gegenüber `dit630`/`unet630` aus den Trainingsdaten stammen könnte. Architektur und Training unterscheiden sich ebenfalls.

![Trainingsdaten-Zusammensetzung, organic-Ursache, Lehrer-Benchmark und Startpunktverteilungen](teachers_c18_c30/fig_teacher_and_organic_rootcause.png)

## E2.6 Sensitivität zu ODE-Schritten und Poolgröße (VAL, F-STEP geprüft)

*Präregistrierung: `decisions.md` 22.12.2026 14:17; Code-Review freigegeben in `reviews/e2_3_6_implementation_r1.md`; Daten: `runs/e2_6_steps_val`, `runs/e2_6_pools_val` (Exit `0`; bitidentische Gegenprüfung gegen `e2_1_curves_val` bei `steps = 16`: `450/450` bzw. `150/150` Zeilen mit `max |ΔE_arclen| = 0,0` und `max |ΔE_param| = 0,0`), `runs/e2_6_time_val` (**für Zeitvergleiche gesperrt**, siehe Audit unten); Auswertung: `e2_main/steps_val/{primary,pool_rule,arms,exploratory,timing,timing_audit}.csv`, `timing_audit.json`. [Prüfung #136](reviews/e2_6_result_review_r1.md) bestätigt die Qualitätsvergleiche. Die ursprünglichen Zeitmessungen sind für Vergleiche unbrauchbar.*

1. **Präregistrierte Primärfamilie `F-STEP` (16 vs. 100 ODE-Schritte, `N = 16`, Adam `K = 25`, Nichtunterlegenheitsgrenze `1,10`, einseitiger Wilcoxon über 24 gemergte VAL-Dichten / 75 Paare, Holm über 3):**

| Modell | Median-Faktor `E_arclen(16) / E_arclen(100)` | 95-%-Cluster-KI | `n_lower / n_higher` | `p_raw` | `p_Holm` | Urteil (`≤ 1,10`) |
|---|---:|---:|---:|---:|---:|---|
| `unet630` | **1,031** | `[1,001; 1,091]` | 7 / 17 | 0,00241 | **0,00722** | **bestätigt** |
| `dit630` | **1,080** | `[1,019; 1,114]` | 4 / 20 | 0,0505 | 0,101 | nicht bestätigt (knapp) |
| `old500` | **1,155** | `[1,049; 1,209]` | 3 / 21 | 0,911 | 0,911 | nicht bestätigt |

2. **Explorative ODE-Schritt-Kurve (`steps ∈ {4, 8, 16, 32, 100}`, `N = 16`, Faktor gegen `100` Schritte):**
   - **4 und 8 Schritte brechen bei allen drei Netzen stark ein:** Bei 4 Schritten steigt `E_arclen` um **`2,32–3,47×`** (`dit630` `3,12×` roh / `3,47×` bei `K = 25`; `unet630` `2,44 / 2,52×`; `old500` `2,32 / 2,41×`), bei 8 Schritten noch um **`1,51–1,76×`** (gleiches Bild bei `E_param`: `2,40–3,45×` bzw. `1,47–1,76×`).
   - Bei 32 gegenüber 100 Schritten liegen die Faktoren nach Adam 25 nahe eins (`dit630` 0,980 [0,965, 0,997], `unet630` 0,992 [0,968, 1,005], `old500` 1,019 [0,996, 1,041]). Die Auswertung ist explorativ. Ein Konvergenznachweis und eine belastbare Aussage zum schnellsten Verfahren fehlen.

3. **Poolgröße (`N ∈ {1, 4, 16, 64}`, Seed 0, 16 ODE-Schritte, Faktor gegen `N = 64`):**
   - **Präregistrierte Pool-Sättigungsregel (`pool_rule.csv`):** Weder roh (`K = 0`) noch nach 25 Adam-Schritten (`K = 25`) tritt unterhalb von `N = 64` eine Sättigung ein (`no saturation below 64`).
   - Bei `E_arclen` (`K = 25`, 16 Schritte) verliert `N = 1` gegen `N = 64` um **`1,67–1,72×`** (`dit630` `1,684`, `unet630` `1,724`, `old500` `1,671`), `N = 4` um **`1,23–1,41×`** (`1,225 / 1,289 / 1,410`), und `N = 16` liegt noch **`1,07–1,19×`** über `N = 64` (`unet630` `1,074 [0,973; 1,131]`, `dit630` `1,142 [1,064; 1,293]`, `old500` `1,190 [1,057; 1,400]`). Bei `E_param` ist der Restabstand von `N = 16` zu `N = 64` bei den beiden modernen Netzen bereits klein (`dit630` `1,029`, `unet630` `1,024`; `old500` `1,149`).

4. **Prüfung der Laufzeiten und saubere Einzelmodell-Neumessung (`e2_6_time_clean_val`, explorativ, [geprüft](reviews/e2_6_clean_e2_8_result_review_r1.md)):**
   - **Ursprüngliche Messreihe `e2_6_time_val` (gesperrt, [Prüfung #136](reviews/e2_6_result_review_r1.md)):** Alle 15 Kombinationen bei `N = 16, K = 0` überschritten den Streuungsgrenzwert `2,0` (`max/min = 2,32–28,06×`; `dit630` bei 16 Schritten bis `9,37 s`), verursacht durch mehrfaches Modellladen über den 4-Platz-Cache (`timing_audit.json`).
   - **Saubere Neumessung `e2_6_time_clean_val` (`ext_e26t.log`, Exit `0`, `time_e26_steps_clean.py`, `e2_main/steps_val_clean/`):** Mit höchstens einem Modell gleichzeitig im VRAM (`model_loads = 3`, Peak-VRAM `dit630 311,8 MiB`, `unet630/old500 695,4 MiB`) bestehen **`60/60` Zellen** den Streuungstest (`0` markierte Zellen; alle `15/15` `N = 16, K = 0`-Zellen mit `max/min ≤ 1,313×`, alle `60/60` Zellen `≤ 1,997×`). `primary.csv` und `pool_rule.csv` sind bitidentisch zu `e2_main/steps_val/`.

| Modell | Schritte | `N = 1, K = 0` (s) | `N = 1, K = 25` (s) | `N = 16, K = 0` (s) | `N = 16, K = 25` (s) | Median `E_arclen` (`N = 16, K = 25`, 3 Seed-Med.) |
|---|---:|---:|---:|---:|---:|---:|
| `dit630` | 4 | 0,057 | 0,118 | 0,100 | 0,174 | 0,807 |
| `dit630` | 8 | 0,104 | 0,170 | 0,180 | 0,252 | 0,315 |
| `dit630` | **16** | **0,199** | **0,262** | **0,341** | **0,413** | **0,244** |
| `dit630` | 32 | 0,378 | 0,426 | 0,672 | 0,744 | 0,251 |
| `dit630` | 100 | 1,086 | 1,141 | 2,087 | 2,169 | 0,246 |
| `unet630` | 4 | 0,038 | 0,101 | 0,207 | 0,275 | 0,792 |
| `unet630` | 8 | 0,065 | 0,129 | 0,396 | 0,467 | 0,437 |
| `unet630` | **16** | **0,123** | **0,182** | **0,782** | **0,842** | **0,312** |
| `unet630` | 32 | 0,240 | 0,295 | 1,559 | 1,631 | 0,296 |
| `unet630` | 100 | 0,721 | 0,775 | 4,840 | 4,915 | 0,306 |
| `old500` | 4 | 0,039 | 0,100 | 0,205 | 0,274 | 1,184 |
| `old500` | 8 | 0,067 | 0,135 | 0,397 | 0,468 | 0,713 |
| `old500` | **16** | **0,125** | **0,188** | **0,780** | **0,854** | **0,488** |
| `old500` | 32 | 0,234 | 0,292 | 1,559 | 1,626 | 0,448 |
| `old500` | 100 | 0,717 | 0,784 | 4,846 | 4,921 | 0,449 |

   - **Zeit und Qualität (`fig_e2_6_steps_clean_timing.png`):** Die Laufzeit wächst nahezu linear mit der Schrittzahl. Bei N = 16 ohne Verfeinerung braucht `dit630` 0,34 s mit 16 und 2,09 s mit 100 Schritten, die U-Nets 0,78 und 4,84 s. 25 Adam-Schritte kosten zusätzlich 0,06 bis 0,08 s.
   - **`dit630` mit 16 Schritten ist halb so teuer wie `unet630` mit 16 Schritten (0,41 gegen 0,84 s, N = 16, Adam@25) und genauer:** gepaarter Faktor 0,83 [0,73; 0,89] bei E_arclen und 0,86 [0,68; 0,95] bei E_param. Gegen `old500` sind es 0,52 [0,47; 0,59] und 0,60 [0,53; 0,72].
   - **Mehr Schritte machen `dit630` noch etwas besser.** Mit 16 Schritten ist der Fehler bei E_arclen im gepaarten Vergleich 8 % größer als mit 32 (1,08 [1,06; 1,12], p = 0,0001) und mit 100 Schritten (1,08 [1,02; 1,11], p = 0,0014). Die fast gleichen Mediane der Tabelle (0,244, 0,251, 0,246) verdecken das. Bei E_param ist der Unterschied nicht gesichert. 32 Schritte kosten 0,74 statt 0,41 s, 100 Schritte 2,17 s. Welche Schrittzahl sich lohnt, hängt also vom Zeitbudget ab.
   - **Bei einer einzelnen Bahn** sind die U-Nets schneller (0,12 bis 0,13 gegen 0,20 s bei 16 Schritten).
   - Die Zeiten stammen von zehn Formen und einem Rechner. Die p-Werte sind nicht für Mehrfachtests korrigiert.

![E2.6 Saubere Einzelmodell-Schrittlaufzeiten und Qualitäts-Latenz-Pareto (VAL)](e2_main/steps_val_clean/fig_e2_6_steps_clean_timing.png)

![ODE-Schritte, Poolgröße, Abstand zur Referenz und Audit der alten Messreihe](e2_main/steps_val/fig_e2_6_steps_pools_audit.png)



## E2.3 Fremde Formen (OOD-Stress-Set: 126 Formen, 7 Familien, geprüft)

[Prüfung #136](reviews/e2_3_obs_result_review_r1.md) bestätigt F-OOD und F-OBS. Auch die ergänzenden Tabellen und Abbildungen wurden reproduziert. Die Auswertungen einzelner Familien bleiben explorativ.

*Präregistrierung: `decisions.md` 22.12.2026 14:17; Code-Review freigegeben in `reviews/e2_3_6_implementation_r1.md`; Daten: `runs/e2_3_stress` (`1 512/1 512` Zellen, `27 216` Kurvenzeilen, Exit `0`), `runs/e2_3_ref_stress` (`126/126` Referenzen `8 × 1 000`, Exit `0`); Auswertung: `analyze_e2_ext.py ood` → `e2_main/ood_stress/{primary,exploratory,arms}.csv` sowie vertiefte Diagnose und Abbildungen `analyze_e23_ood_report.py` (`5/5` Tests in `tests/test_e23_ood_report.py`, exakte Reproduktion von `F-OOD` mit `max |Δ| = 0,0`) → `e2_main/ood_stress/{ood_overall_arms,ood_family_summary,ood_level_degradation,ood_id_vs_ood_comparison,ood_failure_and_win_cases}.csv`, `ood_diagnostics.json`, `fig_e2_3_ood_{overview,failure_cases}.png`. **Status: Ergebnisreview offen (ungeprüft).***

1. **Präregistrierte Primärfamilie `F-OOD` (`6` zweiseitige Wilcoxon-Tests gegen `tsp_fill` auf `E_arclen`, `42` unabhängige `Familie × Instanz`-Einheiten über `126` Stressformen, Holm über 6):**

| Netz vs. `tsp_fill` | Setting | `n_units` (`lo/hi`) | Median-Faktor `E_arclen` | 95-%-Instanz-KI | 95-%-Familien-KI (7 Cluster) | `p_raw` | `p_Holm` | Urteil (Holm) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `dit630` | `N = 1, S1 (K = 0)` | 42 (22/20) | `0,950` | `[0,757; 1,205]` | `[0,679; 1,676]` | 0,795 | 1,000 | nicht belegt |
| `unet630` | `N = 1, S1 (K = 0)` | 42 (18/24) | `1,050` | `[0,871; 1,191]` | `[0,677; 1,492]` | 0,647 | 1,000 | nicht belegt |
| `old500` | `N = 1, S1 (K = 0)` | 42 (16/26) | `1,414` | `[0,960; 1,702]` | `[0,696; 2,311]` | 0,0407 | 0,203 | nicht belegt |
| **`dit630`** | **`N = 16, Adam@100`** | **42 (31/11)** | **`0,887`** | **`[0,752; 0,967]`** | `[0,737; 1,017]` | **0,00555** | **0,0333** | **bestätigt (`dit630` besser)** |
| `unet630` | `N = 16, Adam@100` | 42 (23/19) | `0,982` | `[0,802; 1,049]` | `[0,755; 1,111]` | 0,552 | 1,000 | nicht belegt |
| `old500` | `N = 16, Adam@100` | 42 (16/26) | `1,149` | `[0,963; 1,311]` | `[0,768; 1,318]` | 0,285 | 1,000 | nicht belegt |

   - **F-OOD.** Auf diesen 126 Stressformen erzielt `dit630` mit 16 Kandidaten und Adam 100 gegenüber `tsp_fill` einen Faktor von **0,887** (31/42 Einheiten besser, p_Holm = 0,0333). Das über sieben Familien gebildete Intervall [0,737, 1,017] enthält 1. Der Vorteil lässt sich nicht gesichert auf neue Familien übertragen. Bei einem Rohkandidaten betragen die Faktoren für `dit630`, `unet630`, `old500` und `selfsup` jeweils 0,950, 1,050, 1,414 und 1,509. Nähe zu 1 allein belegt keine Äquivalenz.
   - **Gegen Strahlen (`ray`, explorativ, `42` Einheiten):** `dit630` schlägt `ray` auf **`42/42` Einheiten über alle 7 Familien** sowohl roh (`N = 1: 0,169× [0,132; 0,198]`, `N = 16: 0,203×`, `p = 4,6·10⁻¹³`) als auch bei `N = 16, Adam@25/100` (`0,107×` / `0,129×`, `42/42`) und noch bei `Adam@1000` (`0,588×`, `39/42`, `p = 1,5·10⁻¹¹`).
   - **Pool-Selektion, `E_param` und OOD-Replikation von E2.1-T (`TSVEC β = 100`):** Wie im In-Distribution-Vergleich verstärkt `N = 16` den Vorsprung gegen `tsp_fill` schon roh (`dit630` `0,641× [0,483; 0,819]`, `32/42`, `p = 0,00103`; `unet630` `0,675×`, `33/42`; `dit630+A25` `0,687×`; `dit630+A1000` `0,935×`, `28/42`, `p = 0,023`). Unter **`E_param`** ist der Vorteil von `dit630` gegen `tsp_fill` auf OOD noch stärker (`N = 16`: roh `0,548×`, `A25 0,526×`, `A100 0,624× [0,512; 0,750]`, `35/42`, `p = 6,25·10⁻⁷`; `A1000 0,790×`, `30/42`). **Unabhängige OOD-Replikation von E2.1-T:** Unter gekoppeltem `TSVEC β = 100` (`N = 16, K = 1 000`) verliert jedes Netz deutlich gegen `tsp_fill` (`dit630 2,206×`, `unet630 2,913×`, `old500 3,062×`, `selfsup 2,000×`; `0–7/42` Siege, `p ≤ 2,1·10⁻⁸`) mit höherer Krümmung bei den drei überwachten Netzen (Median von `curv95` je Netz 127–131 gegenüber 76–81 bei Adam, Faktor 1,60–1,71, bei selfsup 78 gegenüber 72), schlägt aber `ray` (`0,21–0,44×`).

2. **Familien- und Schwierigkeitszerlegung sowie geometrische Fehlerfall-Mechanik (`ood_family_summary.csv`, `ood_level_degradation.csv`, `ood_failure_and_win_cases.csv`):**

| Stress-Familie (`6` Inst. × `3` Stufen) | `dit630 / tsp_fill` `N=1 S1` [KI] | `dit630 / tsp_fill` `N=16 A100` [KI] | Schwierigkeits-Trend (`N=16 A100`, leicht → schwer) | Mechanik (`dit630` vs. `tsp_fill` bei `S1`) |
|---|---:|---:|---|---|
| **`far`** (ferner Patch) | **`0,264` `[0,188; 0,543]`** (6/0) | **`0,586` `[0,535; 0,821]`** (6/0) | `0,68 → 0,46 → 0,61` | `tsp_fill` verliert `70,7 %` seiner kurzen Bahn (`L = 0,54`) im leeren Transit (`dwell 28,5 %`); `dit630` schlägt kompakte Schleifen im Ziel (`L = 0,97`, `dwell 53,1 %`, `cov_r05 95,8 %` vs. `82,9 %`). |
| **`imbalance`** (kleine Satelliten) | **`0,740` `[0,550; 0,940]`** (6/0) | **`0,732` `[0,714; 0,796]`** (6/0) | `0,85 → 0,81 → 0,62` | Stärkster Gewinn bei extremem Masseverhältnis `ρ = 0,03` (`0,45×` roh, `0,62×` A100, `6/0`): `dit630` steuert abgelegene Satelliten direkt an. |
| **`islands`** (`k = 2/4/8` Inseln) | **`0,679` `[0,594; 0,778]`** (6/0) | **`0,859` `[0,749; 0,976]`** (6/0) | `0,83 → 0,82 → 1,06` | Klarer Vorteil bei `k = 2/4` (`dwell 46,9 %` vs. `37,1 %`, `cov_r05 87,9 %` vs. `77,4 %`); bei `k = 8` ausgeglichen (`1,06×`). |
| **`thin`** (dünner Streckenzug) | `1,090 [0,711; 1,396]` (2/4) | `0,647 [0,533; 1,224]` (4/2) | `0,64 → 0,88 → 0,67` | Roh neutral (`dwell 81 %` bei beiden), nach 100 Adam-Schritten Vorteil für `dit630` (bester Einzelsieg `thin/sigma0.012_s5`: `0,18×`). |
| **`multiscale`** (Blob + dünne Schleife) | `1,293 [0,850; 2,020]` (2/4) | `0,953 [0,811; 1,088]` (5/1) | `0,72 → 0,93 → 1,14` | Roh verliert `dit630` bei hohem Linienanteil `f = 0,5` (`1,87×`, `dwell 52,0 %` vs. `77,0 %`), holt per Adam@100 auf (`0,95×` gesamt). |
| **`strokes`** (`n = 3/6/10` Striche) | `1,181 [1,072; 1,676]` (0/6) | `0,964 [0,868; 1,085]` (4/2) | `0,82 → 1,01 → 1,22` | Monotone Verschlechterung mit der Stückzahl; bei `n = 10` (`1,95×` roh, `1,22×` A100) ist eine TSP-Tour über 10 Fragmente topologisch direkter. |
| **`rings`** (hohler Ring, leerer Kern) | **`3,918` `[2,559; 6,246]`** (0/6) | **`1,363` `[1,160; 2,512]`** (0/6) | **`0,57 → 1,15 → 7,59`** | **Zentraler OOD-Fehlerfall:** Während `r = 0,15` noch klar gewonnen wird (`0,56×` roh / `0,57×` A100), bricht `dit630` auf großen hohlen Ringen **`r = 0,40`** katastrophal ein (**`14,04×` roh**, **`7,59×` selbst nach `N = 16, Adam@100`**, `0/6` Siege; `unet630` bis `42×` auf `r0.4_s5`). Ursache: `tsp_fill` bildet auf Ringpunkten bereits roh eine fast perfekte Ringbahn (`E_arclen = 0,22–0,58`, `dwell 96,1 %`), während die auf gefüllten Formen trainierten Flow-Netze quer durch das leere Zentrum schneiden (`low_dens 9,0 %` vs. `3,1 %`, `L = 2,37` vs. `1,61`) und Adam@100 die über das Loch gespannte Kurve oft nicht vollständig entwirrt (z. B. `rings/r0.4_s4`: `13,51×`). |

3. **Zulässigkeit, S0→S1-Strafe, Verteilungsverschiebung (VAL / CONF25 / OOD) & Grenzen (`ood_overall_arms.csv`, `ood_id_vs_ood_comparison.csv`):**
   - **Zulässigkeit & Glattheit:** `dit630`, `unet630`, `selfsup`, `tsp_fill` und `ray` sind auf allen `126/126` (`100 %`) Stressformen schon roh auf S1 zulässig (`old500` `96,8 %` S1 → `100 %` nach Adam/TSVEC). Die S0→S1-Startprojektion kostet bei `dit630`/`unet630`/`old500` `+12–17 %` `E_arclen`, bei `selfsup` `+30 %` (`raw_start_error = 0,384`). Bei konstanter physikalischer Geschwindigkeit (`v = 1`) sinkt `jerk_phys` von `dit630` sogar leicht von `705` (S1) auf `652` (Adam@100) bzw. `532` (Adam@1000) und bleibt klar glatter als `tsp_fill` (`896` bei A100, `646` bei A1000).
   - **Vergleich ID vs. OOD (`dit630 / tsp_fill`, `E_arclen`, `N = 16`):** Der Vorteil von `dit630` bleibt vom In-Distribution-Panel VAL (`S1 0,505×`, `A25 0,678×`, `A100 0,728×`, `A1000 0,861×`) über CONF25 (`0,802 / 0,713 / 0,761 / 1,020×`) bis auf das 126-Formen-Stress-Set (**`0,641 / 0,687 / 0,887 / 0,935×`**) qualitativ erhalten — die OOD-Verwundbarkeit ist **kein breiter Kollaps**, sondern scharf auf große topologische Hohlräume (`rings/r0.4`) und hochfragmentierte Ziele (`strokes/n10`) lokalisiert.
   - **Einschränkungen:** Ein Start je Stressform (`seed = 0`); die günstigere `8 × 1 000`-Referenz wird bei `Adam@1000` in `19–28 %` der Zellen unterboten (kürzt sich aber aus allen registrierten und explorativen Paarvergleichen exakt heraus); die Hindernis-Stufe folgt im nächsten Abschnitt.

![E2.3 OOD-Stress-Benchmark: F-OOD-Familien, Schwierigkeits-Heatmap, Anytime-Kurven und ID-vs.-OOD-Verschiebung](e2_main/ood_stress/fig_e2_3_ood_overview.png)

![E2.3 OOD-Trajektorienvergleich: Hohlring- und Multistrich-Fehlerfälle gegenüber Fern- und Imbalance-Siegen](e2_main/ood_stress/fig_e2_3_ood_failure_cases.png)

## E2.3 Hindernis-Benchmark (VAL × 4 Hindernis-Layouts, `1 200` Zellen, geprüft)

**Stand 26.12.2026 · Antigravity · [F-OBS und ergänzende Tabellen geprüft](reviews/e2_3_obs_result_review_r1.md).** Die vier präregistrierten Hindernis-Layouts (`narrow_gate`, `diagonal_barrier`, `u_trap`, `dice6`, je `25` VAL-Formen × `Seed 0` = `100` Zellen je Arm, `22 800` Kurvenzeilen, je Layout eigene `8 × 1 000`-Adam-Referenz `e2_3_ref_<layout>` mit `25/25` zulässigen Referenzen in jedem Layout) wurden vollständig abgeschlossen (`runs/logs/e2_3_obs_chain.log`, Exit `0`) und mit `analyze_e2_ext.py obs` sowie `analyze_e23_obs_report.py` (`5/5` Unit-Tests in `tests/test_e23_obs_report.py`, exakte Reproduktion von `F-OBS` mit `max |Δmedian| = 0,0` und `max |Δp_Holm| = 0,0`; Ausgaben unter [e2_main/obstacles_val/](e2_main/obstacles_val/)) ausgewertet.

1. **Präregistrierte Familie `F-OBS` (`6` Tests gegen `tsp_fill`, Win-Score ∈ `{−1, 0, +1}` für Zulässigkeit und `E_arclen`, 25 Formen × 4 Layouts = 100 Zellen je Arm, 24 Dichten nach Zusammenlegung, Holm über 6; `primary.csv`, `obs_win_decomposition.csv`):**

| Kontrast (`a` vs. `tsp_fill`) | Pool `N` | `K` | Median Win-Score [95-%-KI] | Mittel | Besser / Schlechter (`24` Einh.) | Zulässigkeit `a / b` | Zerlegung `wF / wE / tie / lE / lF` | Kond. Faktor `E_arclen` [KI] | `p_raw` | `p_Holm` | Urteil |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| `old500` (S2) | 1 | 0 | **−0,375** `[−0,750; 0,000]` | −0,365 | `6 / 16` | `66 % / 74 %` | `6 / 15 / 20 / 45 / 14` | `1,729 [1,231; 2,131]` | `0,00210` | **`0,0126`** | **sign. schlechter** |
| `dit630` (S2) | 1 | 0 | −0,125 `[−0,500; +0,250]` | −0,104 | `9 / 12` | `69 % / 74 %` | `7 / 29 / 19 / 33 / 12` | `0,931 [0,760; 2,777]` | `0,3706` | `0,741` | n. s. |
| `unet630` (S2) | 1 | 0 | −0,250 `[−0,500; 0,000]` | −0,208 | `5 / 13` | `72 % / 74 %` | `10 / 22 / 16 / 40 / 12` | `1,507 [1,005; 2,010]` | `0,0429` | `0,129` | n. s. |
| `old500` (Adam) | 16 | 100 | 0,000 `[−0,250; +0,500]` | +0,083 | `10 / 9` | `91 % / 79 %` | `14 / 36 / 7 / 41 / 2` | `1,089 [0,850; 1,368]` | `0,4482` | `0,741` | n. s. |
| **`dit630` (Adam)** | **16** | **100** | **`+0,500`** `[0,000; +1,000]` | **+0,427** | **`16 / 3`** | **`90 % / 79 %`** | **`15 / 53 / 6 / 22 / 4`** | **`0,694`** `[0,527; 1,222]` | `0,00531` | **`0,0212`** | **bestätigt** |
| **`unet630` (Adam)** | **16** | **100** | **`+0,500`** `[0,000; +1,000]` | **+0,417** | **`16 / 4`** | **`96 % / 79 %`** | **`18 / 51 / 3 / 27 / 1`** | **`0,790`** `[0,648; 1,065]` | `0,00331` | **`0,0166`** | **bestätigt** |

   - **Zulässigkeit und Auswahl in den Kandidatenpools** (`obs_stage_progression.csv`, `obs_win_decomposition.csv`)
     - **Roh ohne Hindernis-Guidance (`S0`) scheitern fast alle Bahnen** (`dit630`/`unet630` `2 %`, `old500`/`selfsup` `0 %`, `tsp_fill` `1 %`, `ray` `42 %` zulässig). Erst die identische `S2`-Politur (`1,74–1,84 s` Median bei `N = 16`, `p90 2,78–2,99 s`, Korrektur `0,030–0,056`) schafft Ausführbarkeit (`dit630 92 %`, `unet630 95 %`, `old500 90 %`, `ray 100 %`, `tsp_fill 79 %`, `selfsup 43 %`).
     - Auf `u_trap` sind nach der Reparatur S2 mit einem Kandidaten für `dit630`, `unet630` und `old500` jeweils 20, 28 und 12 % der Fälle zulässig. Mit 16 Kandidaten steigen die Quoten auf **68, 80 und 60 %** (Median 2, 3 und 1 zulässige Kandidaten). Für `tsp_fill` steigt die Quote von 28 auf 36 %. Erst nach Adam 100 liegen die vier Quoten bei **64, 84, 64 und 48 %**. Welche Homotopieklassen die Pfade durchlaufen, wurde nicht erhoben. Der Vergleich mit dem C27-Archiv isoliert die Wirkung der Reparatur nicht. Die p-Werte von F-OBS beziehen sich auf den kombinierten Score aus Zulässigkeit und Energie. Bei beidseitiger Zulässigkeit enthalten die Energieintervalle für `dit630` und `unet630` jeweils 1.
     - **Zusammensetzung der `F-OBS`-Gewinne (`N = 16, Adam@100`):** Rund drei Viertel der Siege stammen aus niedrigerer Energie auf beidseitig zulässigen Zellen (`dit630`: `53` Energie- vs. `15` reine Zulässigkeitssiege; `unet630`: `51` vs. `18`), gegen nur `4` bzw. `1` Zulässigkeitsverluste. Unter **`E_param`** zeigen die explorativen Tests für beidseitig zulässige Fälle niedrigere Energien (`dit630 0,650× [0,451; 0,828]`, `p = 0,00049`; `unet630 0,793× [0,581; 0,838]`, `p = 0,00533`; `old500 0,836×`, `p = 0,0315`). Gegen `ray` dominieren alle überwachten Netze (`dit630`/`unet630` `med +1,000`, `cfac 0,254–0,298×`, `p ≤ 2·10⁻⁵`); `selfsup` fällt wegen schwacher Zulässigkeit (`47 %`, `u_trap 16 %`, `narrow_gate 28 %`) stark hinter `tsp_fill` zurück (`mean −0,340`, `p = 0,0038`). Auch bei den `8 × 1 000`-Adam-Referenzen (`e2_3_ref_*`, `25/25` je Layout zulässig) stellt `dit630` trotz nur `2/8` (`25 %`) Neustartanteil **`74/100`** (`E_arclen`: `17` `narrow_gate`, `18` `diagonal_barrier`, `14` `u_trap`, **`25/25` `dice6`**) bzw. **`77/100`** (`E_param`) der Referenzminima.

2. **Layout-Aufschlüsselung, Löserübergänge und Hindernisstrafe (`obs_stage_progression.csv`, `obs_solver_transitions.csv`, `obs_vs_free_penalty.csv`):**

| Layout (`25` VAL, `N = 16`) | Zulässigkeit `Adam@100` (`dit630 / unet630 / old500 / selfsup / tsp_fill / ray`) | `dit630` vs. `tsp_fill` `Adam@100` (`mean` / `cfac`) | Zulässigkeit `TSVEC@1000` (`dit630 / unet630 / tsp_fill / ray`) | Hindernisstrafe `dit630 A100` vs. frei (`same_start`, `E_arclen` / `jerk_phys`) |
|---|---|---|---|---|
| `narrow_gate` | `96 / 100 / 100 / 28 / 84 / 100 %` | `+0,360` / `0,699×` (`unet630 +0,600, p=0,0018`) | `80 / 84 / 80 / 52 %` | `5,43× [3,89; 12,77]` / `1,31×` |
| `diagonal_barrier` | `100 / 100 / 100 / 64 / 84 / 96 %` | **`+0,600`** / `0,562×` (`p = 0,0043`) | `64 / 32 / 76 / 4 %` | `4,81× [2,67; 6,83]` / `1,28×` |
| `u_trap` (konkav) | `64 / 84 / 64 / 16 / 48 / 76 %` | `+0,280` / `0,551×` (`unet630 84 % vs. 48 %`) | `32 / 16 / 24 / 8 %` | `7,75× [3,46; 11,27]` / `1,44×` |
| `dice6` (6 Kreise) | `100 / 100 / 100 / 80 / 100 / 88 %` | **`+0,440`** / `0,832×` (`p = 0,0218`) | `76 / 68 / 84 / 16 %` | `3,29× [2,10; 3,98]` / `1,26×` |

   - **Kritische Löser-Kollisionsregression unter gekoppeltem `TSVEC β = 100` (`obs_solver_transitions.csv`):** Während `Adam@100` und `Adam@1000` das Zulässigkeitsniveau nach `S2`-Politur stabil halten (`dit630`: `92 → 90 → 92 %`, `2–3` Regressionen vs. `1–2` Rettungen; `unet630`: `95 → 96 → 94 %`, `0` Regressionen bei `A100`; `old500`: `90 → 91 → 91 %`; nur bei `Adam@25` kurzzeitiger Einbruch um `−5` bis `−10 Pp.`, bei `tsp_fill` sogar `−23 Pp.`), **drückt gekoppeltes `TSVEC β = 100` (`K = 1 000`) die Zulässigkeitsquote der ausgewählten Bahnen gegenüber S2 deutlich nach unten**: `dit630` fällt `92 → 63 %` (`29` Regressionen / `0` Rettungen), `unet630` `95 → 50 %` (`45` Regressionen), `old500` `90 → 54 %` (`36` Regressionen) und `ray` `100 → 20 %` (`80` Regressionen). Zudem repliziert `TSVEC β = 100` den E2.1-T-Befund auch mit Hindernissen (`tsp_fill` schlägt alle Netze nach `K = 100` und `K = 1 000`: `Win-Score −0,49` bis `−0,59`, `cfac 2,54–3,36×`, `p ≤ 6,4·10⁻⁴`).
   - **Formfamilien (`obs_by_family.csv`, 100 Zellen je Arm, 24 Dichten nach Zusammenlegung, `N = 16, Adam@100`, explorativ, `small_n`):** Sowohl `dit630` als auch `unet630` erreichen in **allen 4/4 Familien** einen positiven mittleren Win-Score gegen `tsp_fill`: `glyph` (`n = 7`: `+0,500 / +0,500`, `94 %` vs. `81 %`, `cfac 0,527 / 0,824`), `gmm` (`n = 6`: `+0,417 / +0,417`, `92–96 %` vs. `67 %`, `wF = 8` je Netz, `old500 100 %`), `ana_poly` (`n = 7`: `+0,429 / +0,393`, `cfac 0,683 / 0,672`) und selbst `organic` (`n = 4`: `+0,250 / +0,250`, `88–100 %` vs. `81 %`).
   - **Glattheit & Einschränkungen:** Nach `S2`-Politur bleibt der physikalische Ruck `jerk_phys` von `dit630` über `Adam@25/100/1000` praktisch flach (`288 → 299 → 296 → 311`) und liegt deskriptiv unter `tsp_fill` (`417 → 525 → 460 → 321`). **Grenzen:** Ein Start (`seed = 0`) je Form und Layout auf VAL (keine CONF25-Hinderniswiederholung); alle Netze sind hindernisfrei trainiert (die ausgewertete Pipeline verwendet die S2-Politur, deren isolierte Wirkung hier offen bleibt); die `8 × 1 000`-Referenz wird bei `Adam@1000` in `28–33 %` der zulässigen Zellen unterboten (kürzt sich aber aus `F-OBS` und allen Paarvergleichen exakt heraus).

![E2.3 Hindernis-Benchmark (VAL): Zulässigkeit, F-OBS-Zerlegung, Pareto-Front und Löser-Trajektorien](e2_main/obstacles_val/fig_e2_3_obs_overview.png)

![E2.3 Hindernis-Trajektorien (VAL, N = 16): Siege, Fehlerfälle, S2/Adam-Rettungen und TSVEC-Regressionen](e2_main/obstacles_val/fig_e2_3_obs_failure_cases.png)

## Plan-P9-Referenzhülle (`R_extended`) und Sensitivität der Schwellen-Endpunkte (VAL + CONF25, geprüft)

*Umsetzung der Plan-P9-[R2]-Vorgabe (`02_research_plan.md` §0 P9): Zusammenführung der Best-known-Hülle über alle vergleichbaren Läufe ohne Hindernisse bei exakter Startpunkt-Paarung (`≤ 10⁻¹⁰`, `0` unzulässige Unterbietungen, `0` Diskrepanzen bei der Neuberechnung aller `thresholds.csv`-Einträge; Skript: `research_2026_12/analyze_reference_hull.py`, 4/4 Tests in `tests/test_reference_hull.py`, Ausgaben unter `e2_reference_hull/`). **Status: explorativ, [geprüft](reviews/p9_reference_hull_review_r1.md).***

1. **Zusammensetzung von `R_frozen` (16 Neustarts × 3 000 Adam-Schritte: 4 `dit630` = 25 %, 8 `ray` = 50 %, 4 `rw` = 25 %) — der gelernte Prior dominiert selbst bei 3 000 Schritten (`ref_winner_composition.csv`):**
   - Bei `E_arclen` gewinnt `dit630` **`61,3 %` (46/75)** der VAL-Zellen und **`60,0 %` (45/75)** der CONF25-Zellen (**2,4×** seines 25-%-Neustartanteils), während `ray` (50 % Budget) nur `22,7–24,0 %` und `rw` `16,0 %` gewinnen.
   - Bei `E_param` ist die Dominanz noch stärker: `dit630` gewinnt **`85,3 %` (64/75)** auf VAL und **`74,7 %` (56/75)** auf CONF25 (**3,0–3,4×** seines Anteils; `ray` `8,0–14,7 %`, `rw` `6,7–10,7 %`).

2. **Globale Best-known-Hülle `R_hull` vs. `R_frozen` (`hull_summary.csv`, `beating_by_arm.csv`, `hull_per_cell.csv`):**
   - **`E_param` bei `≤ 1 000` Schritten vollständig dicht:** In keinem einzigen der vergleichbaren Standardläufe (`0/75` auf VAL, `0/75` auf CONF25 über ~85 000 Zeilen) unterbietet eine zulässige Bahn `R_frozen`. Nur die 6 000-Schritt-Driftprobe (`e2_0b_drift6000_val`, 5 Stabilitätsformen) drückt `R_frozen` in `13/15` Zellen (Median `0,906`, max. `−17,2 %`).
   - **`E_arclen` wird in `16/75` (`21,3 %`) Zellen auf VAL und `16/75` (`21,3 %`) auf CONF25 schon bei `≤ 1 000` Schritten unterboten** (Median unter den Unterbietungen `0,856` VAL / `0,864` CONF25; geometrisches Gesamtmittel `0,950` / `0,939`; tiefste Abfälle `−48,6 %` VAL, `−74,5 %` CONF25).
   - **Organische Formen.** Sechs der sieben stärksten Unterbietungen der Standardhülle entfallen auf vier organische Formen. Vier stammen von `tsp_fill`, je eine von `old500` und `old500_c1`, alle mit Adam 1000. Der kleinste Faktor beträgt 0,255 auf `conf_organic_900013`. Mehrere Starts derselben Form sind abhängig. Der Anteil organischer Trainingsbeispiele ist eine mögliche Erklärung. Diese Auswertung isoliert seine Wirkung nicht.

3. **Sensitivität von F2b, Ausfallquoten und `E/R*`-Abständen (`threshold_sensitivity.csv`, `gap_sensitivity.csv`):**
   - **Gepaarte Kreuzverhältnisse zweier Verfahren (`log(E_a/R*) − log(E_b/R*)`) sind mathematisch und numerisch strikt invariant gegen `R*` (`max |Δ| = 1,78·10⁻¹⁵`).**
   - **Sättigung von F2b (`1,5 × R*`, Adam `N = 16`, `dit630` vs. `ray`) erklärt sich quantitativ aus dem P9-Stabilitätsupgrade:**

| Panel | Referenzvariante | `n` | `1,5×R*` Treffer `dit630` / `tsp_fill` / `ray` | `1,5×R*` `ΔIt` (`dit630−ray`, `p_Holm`) | `2,0×R*` Ausfall `dit630` / `tsp_fill` / `ray` | `2,0×R*` `ΔIt` (`dit630−ray`, `p_Holm`) | `dit630` `E/R*` (`K=0 / 25 / 100 / 1000`) |
|---|---|---:|---:|---|---:|---|---:|
| VAL | `R_1000` (`8×1000`) | 24 | `90,7 % / 61,3 % / 36,0 %` | **`−333,3` (`0,00050`)** | `2,7 % / 14,7 % / 37,3 %` | **`−483,3` (`0,00024`)** | `16,3 / 5,53 / 2,63 / 1,12` |
| VAL | `R_frozen` (`16×3000`) | 24 | `40,0 % / 29,3 % / 2,7 %` | `0,0` (`0,25`, gesättigt) | `24,0 % / 44,0 % / 74,7 %` | **`−333,3` (`0,00162`)** | `26,5 / 9,19 / 3,84 / 1,70` |
| VAL | `R_hull_standard` | 24 | `32,0 % / 24,0 % / 1,3 %` | `0,0` (`0,50`, gesättigt) | `26,7 % / 48,0 % / 76,0 %` | **`−208,3` (`0,00232`)** | `29,0 / 10,09 / 4,55 / 1,79` |
| VAL5 | `R_6000` (`8×6000`) | 5 | `26,7 % / 13,3 % / 0,0 %` | `0,0` (`1,0`, `n=5`) | `40,0 % / 53,3 % / 93,3 %` | `−166,7` (`1,0`, `n=5`) | `35,7 / 14,20 / 7,36 / 2,40` |
| CONF25 | `R_frozen` (`16×3000`) | 25 | `40,0 % / 41,3 % / 0,0 %` | `0,0` (`0,14`, gesättigt) | `17,3 % / 26,7 % / 80,0 %` | **`−266,7` (`0,00220`)** | `21,9 / 8,95 / 3,84 / 1,56` |
| CONF25 | `R_hull_standard` | 25 | `32,0 % / 40,0 % / 0,0 %` | `0,0` (`0,28`, gesättigt) | `22,7 % / 26,7 % / 82,7 %` | **`−166,7` (`0,00355`)** | `21,9 / 9,25 / 3,84 / 1,61` |

   - **Einordnung.** Die nachträgliche Rechnung mit 8 × 1000 auf VAL ergibt bei 1,5 × R für dit630 gegen ray −333,3 Schritte (p_Holm = 0,00050). Die eingefrorene Referenz bleibt maßgeblich. Bei 2 × R liegt p_Holm in allen auf dem jeweiligen vollständigen Panel verfügbaren Varianten unter 0,00433. Die Rechnung mit 8 × 1000 liegt nur für VAL vor. Die separate Fünf-Formen-Kontrolle ist nicht signifikant. Holm gilt jeweils innerhalb der neun Vergleiche je Variante, Metrik und Faktor.

![Plan P9 Referenzhülle, Gewinnerzusammensetzung und Sensitivität der F2b-Schwellen](e2_reference_hull/fig_reference_hull_sensitivity.png)

## W6-Reserve #4: Offline-Prüfung adaptiver Abbruchregeln (VAL + CONF25, nach Korrekturen geprüft)

**Stand 24.12.2026 · Autor: Antigravity · Status: explorativ, [Prüfung #136, Claude Code, 26.12.](reviews/early_stopping_review_r1.md).** Gemäß `03_related_work.md` §6.6 Rang 4 (*„Adam stoppt, wenn `E_arclen` über 5 Iterationen um < 1 % fällt; Ziel: ±5 % Endqualität bei ≤ 60 % der Iterationen gegen feste 100 — rein offline in E2.2 ausgewertet“*) wertet `thesis_architecture/research_2026_12/analyze_early_stopping.py` (`4/4` Unit-Tests in `tests/test_early_stopping.py`, Ausgaben unter [e2_early_stopping/](e2_early_stopping/)) alle gespeicherten Kurven aus `e2_1_curves_val`, `e2_5_curves_conf`, `e2_1t_tsvec_{b100,free}_val` und `e2_5t_tsvec_{b100,free}_conf` zusammen mit gemessenen E2.2T-Laufzeiten sowie einer 5-Formen-CPU-Verifikation mit exakter 5-Schritt-Protokollierung (`0, 5, …, 100`) aus.

1. **Annahmekriterium für Adam-SVGD verfehlt (`0/14` Zellen bei `K_cap = 100`, `0/14` bei `K_cap = 500`, `0/20` im Schwellen-Sweep `τ ∈ {0,5 %, 1 %, 2 %, 5 %}` angenommen; `early_stop_primary.csv`, `early_stop_sweep.csv`):**

| Panel | Budget `K_cap` | Verfahren (`N = 16`, `τ = 1 % / 5 It.`) | Ausgelöst | Mittel `K_stop / K_cap` | Geschätzte Zeit `t_stop / t_cap` (E2.2T) | Median `E(K_stop) / E(K_cap)` [95-%-KI] | `p_TOST` (±5 %) | Angenommen? |
|---|---:|---|---:|---:|---:|---|---:|---|
| CONF25 | 100 | `dit630` | 17 % | `0,866` | `0,934` | `1,000 [1,000; 1,372]` | `0,769` | **nein** |
| CONF25 | 100 | `unet630` | 27 % | `0,763` | `0,944` | `1,000 [1,000; 1,785]` | `0,975` | **nein** |
| CONF25 | 100 | `old500` | 16 % | `0,849` | `0,966` | `1,000 [1,000; 1,693]` | `0,880` | **nein** |
| CONF25 | 100 | `tsp_fill` | 36 % | `0,671` | `0,800` | `1,735 [1,000; 2,897]` | `0,996` | **nein** |
| CONF25 | 100 | `ray` | 21 % | `0,809` | `0,820` | `1,000 [1,000; 1,755]` | `0,943` | **nein** |
| CONF25 | 500 | `dit630` | 89 % | `0,667` | `0,748` | `1,197 [1,170; 1,866]` | `1,000` | **nein** |
| CONF25 | 500 | `unet630` | 88 % | `0,651` | `0,789` | `1,870 [1,131; 2,640]` | `1,000` | **nein** |
| CONF25 | 500 | `tsp_fill` | 87 % | `0,606` | `0,678` | `2,208 [1,000; 4,852]` | `0,998` | **nein** |

   - **Zwei Beobachtungen (5-Schritt-Kontrolle auf fünf Formen mit `dit630` und `ray`, `early_stop_dense5_check.csv`):** (a) Adam-SVGD (`β = 100`) flacht innerhalb der ersten `100` Schritte kaum unter `1 % / 5 It.` ab — in **`9/10`** Fällen stimmen exakte 5-Schritt-Regel und Checkpoint-Raster (`0, 5, 10, 25, 50, 100`) bitidentisch überein (`ΔK = 0`; `4/5` `dit630`-Läufe laufen bis `100` durch, nur `organic_30` stoppt bei `80` mit `1,058×` Fehler); (b) kurzzeitige Aufwärm-Plateaus bei `K = 5` lösen in dieser Kontrolle bei zwei `ray`-Läufen vorzeitige Abbrüche mit **`3,3–3,9×`** Fehler aus. Wegen der festen Netz-Inferenzzeit schrumpft die Wanduhr-Ersparnis zusätzlich (`0,93–0,98` bei `K = 100`).
   - **Gelernte Priors stoppen nicht früher als naive Starts (`early_stop_prior_vs_naive.csv`):** Bei `K_cap = 100` stoppen `dit630`/`old500` auf VAL sogar später als `ray` (`91,5–91,7` vs. `66,7`, `p_Holm = 0,0046`), weil `ray` häufiger an frühen Plateaus fehlauslöst; auf CONF25 gibt es bei `K_cap = 100` keinen Unterschied (`p_Holm ≥ 0,056`).
2. **Deutlicher Kontrast: Eine Monotonie-Wache vermeidet offline die Spätdrift von gekoppeltem `TSVEC β = 1` (`early_stop_tsvec_rescue.csv`, `K_cap = 1 000`):**
   - Stoppt man `TSVEC β = 1` (`N = 16`) beim ersten Anstieg von `E_arclen` und behält den besten bis dahin gesehenen Stand, sinkt der Endfehler bei nur `7–11 %` der Iterationen massiv: auf **CONF25** auf **`0,293× [0,201; 0,348]`** für `dit630` (`97,3 %` der Zellen besser, `K_med = 67`, `p = 1,2·10⁻⁷`), **`0,298×`** für `unet630` (`96,0 %`, `K_med = 70`), **`0,378×`** für `old500` (`94,7 %`, `K_med = 103`), **`0,301×`** für `selfsup` (`96,0 %`), **`0,177×`** für `tsp_fill` (`92,0 %`, `K_med = 83`) und `0,872×` für `ray` (`60,0 %`, `p = 0,096`); VAL zeigt dasselbe Bild (`dit630 0,254×`, `100 %` verbessert; `unet630 0,361×`, `100 %`; `tsp_fill 0,190×`, `94,7 %`).
   - **Einordnung:** Für Adam-SVGD bringt die geprüfte Steigungsregel nicht die geforderte Ersparnis. Für gekoppeltes TSVEC mit `β = 1` ist es sinnvoll, den besten bisherigen Stand zu behalten. Die Auswertung nutzt gespeicherte Stützstellen. Die zusätzliche Bewertung von `E_arclen` im Löser kostet Zeit, die hier nicht gemessen ist. Der Bezug ist der verschlechterte Endstand bei 1 000 Schritten. Ein kurzes festes Budget wurde nicht dagegen verglichen.

![W6-Reserve #4: Offline-Prüfung adaptiver Abbruchregeln und TSVEC-Monotoniewache](e2_early_stopping/fig_early_stopping_audit.png)

## E2.8 Sensitivität zur Partikelzahl und Varianzzerlegung (VAL, Abschnitt 7a — explorativ, geprüft)

*Präregistrierung: `decisions.md` 24.12.2026 17:30; Code-Review freigegeben in `reviews/extension_implementation_136_r1.md` und `reviews/ext_and_prune_review_r1.md`; Daten: `runs/e2_8_particles_val` (`600/600` Zellen, Exit `0`), `runs/e2_8_variance_val` (`300/300` Zellen, Exit `0`), `runs/e2_8_timing_val` (`240/240` Zellen, `model_loads = 4`, Exit `5` wegen genau **`1/24`** markierter Zelle `selfsup_M128`, siehe unten); Auswertung: `e2_8_particles/{particle_arm_medians,particle_contrasts_vs_256,particle_variance_summary}.csv`, `fig_e2_8_complete.png`. **Status: explorativ, nach Textkorrekturen [geprüft](reviews/e2_6_clean_e2_8_result_review_r1.md). Ein Seed je Form.***

Beim Wiederanlauf am 28.12. las die Kette alle fertigen Zellen erneut ein. Die aktuellen Statusdateien zeigen daher `model_loads = 0` für diesen Aufruf. Die vier Modellladungen oben beziehen sich auf die ursprüngliche Messung. Die Markierung von `selfsup_M128` blieb bestehen.

1. **Partikelzahl-Sensitivität (`M ∈ {32, 64, 128, 256, 512, 1024}`, `N = 16`, 24 gemergte VAL-Dichten, gepaarte Faktoren `E_arclen(M) / E_arclen(256)` mit 95-%-Cluster-KI und Holm über 5 Vergleiche je Modell und Stufe):**

| Modell | Stufe | `M = 32` | `M = 64` | `M = 128` | `M = 512` | `M = 1024` |
|---|---|---:|---:|---:|---:|---:|
| `dit630` | Roh (`S1`) | **2,93** `[1,63; 4,56]`* | **1,49** `[1,29; 2,20]`* | **1,13** `[1,03; 1,44]`* | 0,93 `[0,87; 1,06]` | 0,83 `[0,74; 1,07]` |
| `dit630` | Adam `K = 25` | **2,42** `[1,88; 3,89]`* | **1,45** `[1,20; 1,78]`* | 1,09 `[1,00; 1,24]` | 0,98 `[0,92; 1,04]` | 0,93 `[0,87; 1,00]` |
| `unet630` | Roh (`S1`) | **3,23** `[1,79; 4,03]`* | **1,54** `[1,39; 2,12]`* | **1,14** `[1,05; 1,52]`* | 0,96 `[0,87; 1,17]` | 0,99 `[0,83; 1,07]` |
| `unet630` | Adam `K = 25` | **2,36** `[1,80; 3,64]`* | **1,52** `[1,36; 1,82]`* | **1,27** `[1,06; 1,34]`* | **0,95** `[0,85; 1,00]`* | **0,91** `[0,84; 0,94]`* |
| `old500` | Roh (`S1`) | **1,99** `[1,60; 3,25]`* | **1,36** `[1,13; 2,38]`* | 1,06 `[0,91; 1,32]` | 0,91 `[0,78; 1,11]` | 0,87 `[0,74; 1,22]` |
| `old500` | Adam `K = 25` | **1,91** `[1,49; 2,51]`* | **1,36** `[1,10; 1,71]`* | 1,01 `[0,94; 1,26]` | 0,94 `[0,82; 1,04]` | **0,91** `[0,79; 0,99]`* |
| `selfsup` | Roh (`S1`) | **2,63** `[1,49; 3,57]`* | **1,35** `[1,10; 1,57]`* | **1,13** `[0,98; 1,20]`* | 1,02 `[0,96; 1,04]` | 1,01 `[0,97; 1,04]` |
| `selfsup` | Adam `K = 25` | **1,56** `[1,36; 2,21]`* | **1,20** `[1,08; 1,34]`* | 1,00 `[0,98; 1,06]` | 1,00 `[0,96; 1,02]` | 0,99 `[0,96; 1,04]` |

*\* `p_Holm < 0,05` innerhalb der 5 Vergleiche je Modell und Stufe. Gleiches Muster bei Einzelpfaden (`N = 1, S1`: `M = 32` `2,18–3,27×`, alle `p_Holm ≤ 0,0033`; `M ∈ {512, 1024}` kein signifikanter Unterschied, alle `p_Holm ≥ 0,105`) und unter `E_param` (`dit630` Adam@25: `M = 32` `2,11×`, `M = 64` `1,34×`, `M = 512/1024` `0,90/0,91×`, `p_Holm ≥ 0,18`).*

   - **Weniger als 128 Partikel schaden deutlich.** Mit 32 Partikeln wächst der Fehler auf das 1,56- bis 3,23-Fache, mit 64 auf das 1,20- bis 1,54-Fache (alle p_Holm ≤ 0,013). Mit 128 Partikeln sind `dit630`, `unet630` und `selfsup` roh noch 13 bis 14 % schlechter (p_Holm ≤ 0,041, bei `selfsup` schließt das Intervall 1 knapp ein), `unet630` auch nach 25 Adam-Schritten (1,27, p_Holm = 0,008).
   - **Die vorab erwartete Sättigung ab 256 Partikeln ist nur für `selfsup` bei E_arclen belegt.** Erwartet war eine Änderung unter 5 % bei 512 und 1 024 Partikeln. Nur dort liegt auch das ganze Intervall in diesem Bereich. Bei `dit630` ist der Gewinn mit 1 024 Partikeln nicht gesichert (roh 0,83 [0,74; 1,07], verfeinert 0,93 [0,87; 1,00]), ausgeschlossen ist er aber auch nicht.
   - **Die U-Nets profitieren nach Verfeinerung noch etwas:** `unet630` um 5 % bei 512 und 9 % bei 1 024 Partikeln, `old500` um 9 % bei 1 024 (p_Holm ≤ 0,029). Das kostet die 1,6- bzw. 2,6-fache Erzeugungszeit.
   - **Folge:** 256 Partikel sind ein vertretbarer Kompromiss, aber kein nachgewiesenes Optimum.

2. **Varianzzerlegung der Pool-Vielfalt (`M = 256, N = 16, S1`, `particle_variance_summary.csv`):**
   - **Beide Quellen erzeugen Vielfalt, das Flow-Rauschen mehr.** Bei festem Rauschen und je Kandidat neu gezogenen Partikeln bleiben im Median je Dichte 68 % der Vielfalt des Normalbetriebs bei `dit630`, 47 % bei `unet630`, 57 % bei `old500` und 44 % bei `selfsup` (paarweiser RMS-Abstand, alle p ≤ 1,3·10⁻⁵). Der Partikelanteil ist also nicht klein, vor allem bei `dit630`. Die Anteile addieren sich nicht.
   - **Beides zugleich zu variieren bringt keinen nachweisbaren Qualitätsgewinn** (E_arclen: `dit630` 0,89, `unet630` 1,01, `old500` 1,08, `selfsup` 0,99, alle p ≥ 0,33). Die Vielfalt wächst nur bei `selfsup` gesichert, um rund 10 % (1,10 [1,04; 1,19], p = 0,0002). Eine gemeinsame Partikelwolke je Ziel schränkt den Normalbetrieb demnach kaum ein. Gleichwertigkeit ist damit nicht gezeigt, die Intervalle sind breit (`dit630` 0,72 bis 1,11).

3. **Laufzeitskalierung über `M` (`e2_8_timing_val`, `N = 16, K = 0`, 10 E2.2T-Formen, `vram_audit.json`):**
   - `dit630`: `0,219 s` (`M = 32`) → `0,243 s` (`64`) → `0,262 s` (`128`) → **`0,348 s` (`256`)** → `0,522 s` (`512`) → `0,847 s` (`1024`) (`max/min ≤ 1,50×`).
   - `unet630` / `old500`: `0,445–0,452 s` (`32`) → `0,601–0,605 s` (`128`) → **`0,782–0,787 s` (`256`)** → `1,213–1,222 s` (`512`) → `2,047–2,048 s` (`1024`) (`max/min ≤ 1,16×`).
   - `selfsup`: `0,031 s` (`32`) → `0,034 s` (`64`) → `0,036 s` (`128`, markiert) → **`0,044 s` (`256`)** → `0,055 s` (`512`) → `0,083 s` (`1024`).
   - **Eine von 24 Zellen ist auffällig:** `selfsup` mit 128 Partikeln (größte durch kleinste Zeit 2,40, erlaubt 2,0). Deshalb endete die Stufe mit Exit 3. Betroffen sind vor allem die drei Wiederholungen auf `rand_gmm_complex_10` (49, 57 und 79 ms) und die erste auf `organic_0` (59 ms), sonst liegen die Werte bei 33 bis 42 ms. Auch die übrigen `selfsup`-Zeiten streuen stark (Verhältnis bis 1,95), weil die Messung nur 30 bis 80 ms dauert. Die Zeiten von `selfsup` sind daher nur Größenordnungen. Bei den drei anderen Netzen liegt das Verhältnis höchstens bei 1,50. Eine Neumessung ist nicht nötig, weil keine Aussage daran hängt.

![E2.8 Partikelzahl-Sensitivität, Varianzzerlegung der Pool-Vielfalt und Laufzeitskalierung (VAL)](e2_8_particles/fig_e2_8_complete.png)

## Reproduktion

```powershell
# from the repo root, CPU, about one minute each; --out must not exist
$k = 'Kontext/2026-12-19_autonome_forschung'
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e2.py --run e2_1_curves_val --time_run e2_2t_time_val --out $k/e2_main/<new>  # incl. timing_error.csv
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e2.py --run e2_5_curves_conf --out $k/e2_main/<new>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e2_ext.py steps --runs e2_6_steps_val e2_6_pools_val --time_run e2_6_time_val --out $k/e2_main/<new>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e26_audit_and_plot.py --out $k/e2_main/steps_val
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_e26_audit_and_clean_timing.py
# E2.3 OOD stress benchmark (126 shapes, 42 units) synthesis, failure diagnostics & figures
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e2_ext.py ood --runs e2_3_stress --out $k/e2_main/<new_ood>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e23_ood_report.py --out $k/e2_main/ood_stress
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_e23_ood_report.py
# E2.3 obstacle benchmark (4 layouts on VAL, 1 200 cells, 22 800 curve rows) synthesis, diagnostics & figures
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e2_ext.py obs --runs e2_3_narrow_gate e2_3_diagonal_barrier e2_3_u_trap e2_3_dice6 --out $k/e2_main/<new_obs>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e23_obs_report.py --out $k/e2_main/obstacles_val
.venv/Scripts/python.exe thesis_architecture/research_2026_12/plot_e23_cases.py obs --runs e2_3_narrow_gate e2_3_diagonal_barrier e2_3_u_trap e2_3_dice6 --out $k/e2_main/<new_obs_cases>
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_e23_obs_report.py
# E2.6 clean single-model-resident timing + E2.8 particle sensitivity & figures
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e2_ext.py steps --runs e2_6_steps_val e2_6_pools_val --time_run e2_6_time_clean_val --out $k/e2_main/<new_steps_clean>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/run_particle_sensitivity.py analyze --sweep_run $k/runs/e2_8_particles_val --variance_run $k/runs/e2_8_variance_val --timing_run $k/runs/e2_8_timing_val --out $k/e2_8_particles_replay
$env:CUDA_VISIBLE_DEVICES = '-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'
.venv/Scripts/python.exe thesis_architecture/research_2026_12/plot_e26_e28_clean.py --e26_dir $k/e2_main/steps_val_clean --e26_audit $k/runs/e2_6_time_clean_val/vram_audit.json --e28_dir $k/e2_8_particles --e28_audit $k/runs/e2_8_timing_val/vram_audit.json --e26_out $k/e2_main/steps_val_clean/fig_e2_6_steps_clean_timing.png --e28_out $k/e2_8_particles/fig_e2_8_complete.png
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_plot_e26_e28_clean.py
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_directional.py --family F2 --out $k/e2_main/<new>
.venv/Scripts/python.exe "$k/reviews/check_101.py"  # independent checks, including S0 and S1 feasibility
# Section 7a family stratification (VAL + CONF25)
$env:CUDA_VISIBLE_DEVICES = '-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_families_and_failures.py all --out $k/section7a_families_failures
# Section 7a non-Fourier metric check (Sinkhorn/MMD) & 25-shape panels (VAL + CONF25)
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_nonfourier_and_panels.py all --out $k/section7a_nonfourier_panels
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_nonfourier_and_panels.py
# Section 7a alternative explanations audit (VAL + CONF25)
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_alternative_explanations.py all --out $k/section7a_alt_explanations
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_alternative_explanations.py
# Section 7a seed/start stability, variance decomposition, and RQ2/W6 anytime/Pareto figures
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_seed_stability_and_rq2_figures.py all --out $k/section7a_seed_rq2_figures
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_seed_stability_and_rq2_figures.py
# Plan gaps audit: P10 timing validation, RQ2.3 equivalence, P12 physical smoothness/boundary, E3.11 round targets
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_plan_gaps.py all --out $k/plan_gaps_audit
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_plan_gaps.py
# Teacher dataset audit (lm_nxi25, 775), organic root-cause, and RQ3 C18/C30 direct archive audits
.venv/Scripts/python.exe -m thesis_architecture.research_2026_12.analyze_teachers_c18_c30 all --out $k/teachers_c18_c30
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_teachers_c18_c30.py
# Plan P9 R_extended global reference hull & RQ2 threshold sensitivity (VAL + CONF25)
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_reference_hull.py --out $k/e2_reference_hull
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_reference_hull.py
# W6 Reserve #4: offline early-stopping refinement audit & TSVEC monotone guard (VAL + CONF25 + 5-shape CPU dense check)
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_early_stopping.py all --out $k/e2_early_stopping
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_early_stopping.py
# Prepared Section 7a conditioning particle-count sensitivity & variance decomposition (E2.8; ~12 min GPU after gpu_sequence.ps1)
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_particle_sensitivity.py
# .venv/Scripts/python.exe thesis_architecture/research_2026_12/run_particle_sensitivity.py sweep --exp_id e2_8_particles_val --device cuda
# .venv/Scripts/python.exe thesis_architecture/research_2026_12/run_particle_sensitivity.py variance --exp_id e2_8_variance_val --device cuda
# .venv/Scripts/python.exe thesis_architecture/research_2026_12/run_particle_sensitivity.py timing --exp_id e2_8_timing_val --device cuda
```
