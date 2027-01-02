# 14 Wo der gelernte ergodische Prior hilft und wo nicht

- **Stand:** 02.01.2027 · **Autor:** Claude Code · **Prüfstatus:** Ergebnisse von Teil B und dieser Bericht sind nach Korrektur [unabhängig geprüft und freigegeben](reviews/part_b_result_review_r1.md) (`#185`). Aussagen aus älteren Berichten sind geprüft und entsprechend verlinkt.
- **Grundlage:** Teil B auf 60 neuen Formen (`HOLD60`), Regeln vorab in [14b §4](14b_test_plan.md) und [decisions.md](decisions.md) (02.01., 07:18 und 10:20). Dazu die [Evidenzkarte 14a](14a_prior_evidence_map.md) und die [Literatur 13](13_literature_deep_dive.md).
- **Maß:** `E_arclen`. Ein Faktor unter 1 heißt: kleinerer Fehler mit Netz. In Klammern steht das 95-%-Intervall.

## 1 Das Ergebnis in Kürze

1. **Der Prior ist viel besser als ein Start ohne Wissen über das Ziel.** Das gilt auf allen 60 neuen Formen, auch bei gleicher Rechenzeit.
2. **Auf schwierigen Zielen schlägt er auch 16 verschiedene Touren bei gleicher Zeit** (Faktor 0,76, bestätigt). Schwierig heißt hier: weit getrennte, sehr ungleiche, sehr schmale oder flache Ziele. **Gegen eine einzelne schnelle Tour ist der Vorteil dort nicht belegt** (0,88).
3. **Mit dem teuren Löser Sun FM-Stein ist der Abstand auf schwierigen Zielen größer** (0,35 bis 0,62). Das ist ein Hinweis, kein Beleg: Der registrierte Test über alle 60 Formen ist nicht bestanden.
4. **Bei sehr kurzer Rechenzeit verliert der Prior.** Mit Adam liegen einfache Touren bis etwa 0,25 s klar vorn. Das Netz braucht allein 0,15 s für seine Vorschläge.
5. **Die Netzbahnen sind länger**, im Median um 15 bis 18 %, auf hohlen Ringen um rund 70 %.

Von zehn registrierten Tests in Teil B sprechen zwei für Verfahren mit Netzbahnen, acht sind offen, keiner spricht dagegen.

![Alle Gruppen bei gleicher Rechenzeit](prior_advantages/part_b_conf/supplement/fig_regimes.png)

## 2 Aufbau von Teil B

| Punkt | Festlegung |
|---|---|
| Formen | 60 neue Formen in drei Gruppen zu je 20: Standardformen, schwierige Ziele (je fünf weit getrennte, ungleich gewichtete, schmale, flache), hohle Ringe |
| Verfahren | `dit630_c1` (16 Netzbahnen), `tours16` (16 verschiedene Touren), `tsp_2opt` (eine schnelle Tour, 16 leicht verrauschte Kopien), `ray` (16 Strahlen), `mix1` (eine Tour und 15 Netzbahnen) |
| Auswahl | immer der beste von 16 Kandidaten nach der Verfeinerung |
| Gleiche Zeit | Wer schneller startet, bekommt mehr Löserschritte. Mit Adam: 100 Schritte für das Netz, 130 für `tours16`, 155 für `tsp_2opt`, zusammen je rund 0,41 s |
| Kontrolle der Zeit | auf zwölf Formen direkt gemessen (Mediane: 0,43 s Adam, 0,99 s Sun 25, 3,41 s Sun 100). Alle Verhältnisse zu `dit630_c1` liegen zwischen 0,96 und 1,03 (warme Läufe 0,95 bis 1,02), also innerhalb der erlaubten 5 % ([Tabelle](runs/partb_clock/end_to_end_ratios.csv)) |
| Statistik | Mittel je Form, zweiseitiger Wilcoxon-Test, Holm je Testfamilie. „Hilft“ nur bei p < 0,05 und Intervall ganz unter 1 |

## 3 Alle registrierten Tests

| Test | Gruppe | Faktor | besser auf | p (Holm) | Urteil |
|---|---|---|---:|---:|---|
| Adam, Netz gegen `tours16` | Standard | 1,10 [0,80; 1,34] | 8/20 | 1 | offen |
| Adam, Netz gegen `tsp_2opt` | Standard | 0,92 [0,75; 1,03] | 13/20 | 0,45 | offen |
| Adam, Netz gegen `tours16` | schwierig | **0,76 [0,71; 0,87]** | 16/20 | **0,022** | **hilft** |
| Adam, Netz gegen `tsp_2opt` | schwierig | 0,88 [0,72; 1,10] | 12/20 | 0,88 | offen |
| Adam, Netz gegen `tours16` | Ringe | 0,62 [0,54; 0,99] | 14/20 | 0,49 | offen |
| Adam, Netz gegen `tsp_2opt` | Ringe | 0,85 [0,73; 1,46] | 12/20 | 1 | offen |
| Adam, `mix1` gegen Netz allein | Ringe | 1,02 [0,90; 1,04] | 8/20 | 0,57 | offen |
| Adam, `mix1` gegen `tours16` | Ringe | **0,63 [0,59; 0,75]** | 19/20 | **0,00002** | **hilft** |
| Sun 25, Netz gegen `tours16` | alle 60 | 0,82 [0,66; 1,10] | 35/60 | 1 | offen |
| Sun 100, Netz gegen `tours16` | alle 60 | 0,88 [0,66; 1,21] | 34/60 | 1 | offen |

„Offen“ heißt nicht „gleich gut“. Ein Test auf Gleichwertigkeit war nicht vorgesehen.

## 4 Die stärksten haltbaren Aussagen

### A1 · Gegen Starts ohne Zielwissen ist der Nutzen groß (Sicherheit: hoch)

> *A learned ergodic prior greatly outperforms uninformed initialisations, both before refinement and at equal wall-clock time.*

- Ohne Verfeinerung hat eine einzelne Netzbahn auf CONF25 das 0,07-Fache [0,04; 0,13] des Fehlers einer Strahlenbahn, besser auf 25 von 25 Formen ([geprüft](reviews/e2_main_result_review_r1.md)).
- Auf `HOLD60` beträgt der Faktor bei gleicher Zeit mit Adam 0,21 [0,16; 0,30], besser auf 60 von 60 Formen. Mit Sun sind es 0,22 und 0,29. (Nebenvergleiche, neu)
- **Grenze:** Strahlen sind ein schwacher Gegner. Diese Aussage allein reicht nicht für „der Prior lohnt sich“.
- **Literatur:** WARP ([2605.05728](https://arxiv.org/abs/2605.05728)) zeigt für ein anderes Problem, dass solche Gewinne gegen einen gut gewählten einfachen Start verschwinden können. Deshalb stehen A1 und A2 getrennt.

### A2 · Auf schwierigen Zielen schlägt der Prior einen vielfältigen Tourenpool (Sicherheit: mittel)

> *On targets with distant, strongly imbalanced, thin or plateau-like modes, the learned prior yields lower ergodic error than a pool of 16 distinct tours at equal wall-clock time. An advantage over a single fast tour with more solver steps was not established.*

- Registriert und bestätigt: 0,76 [0,71; 0,87], 16 von 20 Formen, p = 0,022 nach Holm.
- Passt zu den 126 Stressformen: 0,80 nach 25 und 0,83 nach 100 Schritten, dort bei gleicher Schrittzahl ([geprüft, explorativ](reviews/test_plan_14b_review_r1.md)).
- **Grenzen:**
  - Gegen `tsp_2opt` ist nichts belegt (0,88 [0,72; 1,10]).
  - Die Untergruppen stammen mit Ausnahme der flachen Ziele aus denselben Generatoren wie die Stressformen, mit neuen Zufallswerten. Bestätigt sind also neue Formen, keine neuen Formfamilien.
  - Je Untergruppe gibt es nur fünf Formen. Welche Untergruppe den Effekt trägt, lässt sich nicht sicher sagen ([Tabelle](prior_advantages/part_b_conf/t1_tour_weak_subtypes.csv)).
  - Die Netzbahnen sind hier im Median 14 % länger als `tours16`.

### A3 · Netzbahnen ergänzen Touren sinnvoll (Sicherheit: mittel bis hoch für Ringe)

> *Replacing 15 of 16 tours by learned proposals reduces the error on hollow rings at equal wall-clock time.*

- Registriert und bestätigt: `mix1` gegen `tours16` auf Ringen 0,63 [0,59; 0,75], 19 von 20 Formen.
- Über alle 60 Formen 0,79 [0,76; 0,88], 43 von 60 (explorativ, p = 0,011 nach nachträglicher Korrektur über 48 Vergleiche).
- **Grenzen:** Gegen das Netz allein bringt die Tour auf Ringen im Median nichts (1,02), über alle Formen ist der gemischte Pool bei gleicher Zeit sogar 3 % schlechter (1,03 bei 95 statt 100 Adam-Schritten; bei gleicher Schrittzahl 100 gegen 100 ist der Faktor 1,01, p = 0,50). Ob sie Ausreißer verhindert, ist offen (90-%-Quantil 1,04 [0,72; 1,04]). Auch gegen `tsp_2opt` ist auf Ringen nichts belegt (0,86, p = 0,19 unkorrigiert).
- **Literatur:** MISO ([2411.02158](https://arxiv.org/abs/2411.02158)) nutzt ebenfalls mehrere Startwerte. Die dortige Garantie, nie schlechter als der Standardstart zu sein, gilt für `mix1` nicht, weil unsere 16 Kandidaten über den Löser gekoppelt sind. ProxPI ([2609.00941](https://arxiv.org/abs/2609.00941)) zeigt, dass ein unpassender Prior schaden kann, behandelt aber keinen gemischten Pool.

### A4 · Im Active Sensing verbessert der gelernte Start den ergodischen Planer mit Sun (Sicherheit: hoch für diesen Vergleich)

> *Within a Stein-based ergodic planner, learned initialisation leads to earlier belief recovery than uninformed initialisation. Simple non-learned planners remain equally good or better.*

- CONF25: `dit630+S60` rekonstruiert 7,7 (RBF) und 4,3 (AK) Streckeneinheiten früher als Strahlen mit Sun, p ≤ 0,006 nach Holm ([geprüft](reviews/e1_6_sun_result_review_r1.md), [08 §21](08_rq1_e1_1.md)).
- **Grenzen:** Das registrierte Gesamturteil dieses Versuchs ist formal nicht erreicht. Gegen `tsp_ucb` ist kein Vorteil belegt, und `tsp_ucb` plant in 0,35 s statt rund 3 s. Bei RBF ist `gpmi1` besser.

### A5 · Hinweis: Beim teuren Löser wird der Vorteil auf schwierigen Zielen größer (Sicherheit: gering bis mittel)

> *Exploratory results suggest that the benefit on difficult targets grows when each solver step is expensive.*

| Schwierige Ziele, gleiche Zeit | gegen `tours16` | gegen `tsp_2opt` |
|---|---|---|
| Sun, rund 0,9 s | 0,62 [0,39; 0,84], 16/20, p = 0,19 | 0,35 [0,19; 0,66], 18/20, p = 0,005 |
| Sun, rund 3,2 s | 0,62 [0,49; 0,84], 17/20, p = 0,046 | 0,38 [0,17; 0,51], 18/20, p = 0,0006 |

Die p-Werte sind nachträglich über alle 48 Vergleiche der [Übersichtstabelle](prior_advantages/part_b_conf/supplement/regimes.csv) korrigiert.

- **Mögliche Erklärung:** Der Zeitrückstand des Netzes gegenüber `tsp_2opt` entspricht bei Adam rechnerisch rund 59 Schritten (im 5er-Raster von Abschnitt 2 sind es 55 Schritte), bei Sun nur fünf.
- **Schlechte Fälle:** Über alle 60 Formen liegt das 90-%-Quantil des Fehlers mit Netz bei 3,0 statt 15,4 (`tours16`, 0,9 s) und 3,9 statt 12,1 (3,2 s). Das mitgemessene Intervall des Verhältnisses liegt jeweils ganz unter 1. Es stützt sich nur auf die etwa sechs schwersten Formen. Der größte Einzelfehler ist fast gleich (129 gegen 132 und 81 gegen 88).
- **Grenze:** Der registrierte Test über alle Formen ist nicht bestanden. Auf Standardformen und Ringen liegt der Median eher auf der Seite der 16 Touren (1,10 bis 1,32, alle offen). Hier gab es nur einen Start je Form. Für eine Hauptaussage bräuchte es neue Formen mit einem Test, der nur die schwierigen Ziele prüft.
- **Literatur:** Takubo et al. ([2606.17317](https://arxiv.org/abs/2606.17317)) berichten für gelernte Starts ebenfalls weniger sehr schlechte Fälle, in einer anderen Anwendung und nur beim Abbruch an der ersten zulässigen Lösung.

## 5 Wo kein Vorteil belegt ist

![Verlauf über die Rechenzeit mit Adam](prior_advantages/part_b_conf/supplement/fig_time_curve.png)

| Situation | Befund | Status |
|---|---|---|
| **sehr kurze Zeit, Adam** | Bei 0,16 s hat das Netz den 2,9-fachen (`tours16`) und 3,8-fachen Fehler (`tsp_2opt`), bei 0,24 s noch den 1,3-fachen. Gleichstand bei etwa 0,3 s. | neu, explorativ |
| **Standardformen, Adam** | kein Vorteil gegen beide Touren (1,10 und 0,92) | neu, registriert |
| **eine schnelle Tour, Adam** | in keiner Gruppe gesichert. Über alle Formen 0,88 [0,75; 1,00] bei 0,41 s, 0,87 [0,78; 0,96] bei 0,56 s (p = 0,008 unkorrigiert) | neu, teils explorativ |
| **hohle Ringe** | roh schlechter als `tours16` (1,88 [1,06; 3,22]), nach Verfeinerung offen. Gegenüber `tours16` ist die Bahn rund 1,74-mal so lang und der Ruck bei gleicher Gesamtdauer (`jerk_constant`) 2,0-mal (Adam) bis 4,3-mal (Sun) so groß — vor allem wegen der größeren Länge; bei gleicher Geschwindigkeit (`jerk_phys`) ist der Ruck mit 0,46-fach (Adam) bis 0,71–0,79-fach (Sun) kleiner | neu, teils explorativ |
| **Bahnlänge** | über alle Formen mit Adam 18 % länger als `tours16` und 15 % länger als `tsp_2opt` | neu, mitgemessen |
| **Hindernisse** | Vorteil nur gegen 16 Kopien einer Tour. Gegen `tours16` offen, das mit 96 % statt 90 % öfter zulässige Bahnen liefert | [geprüft](reviews/test_plan_14b_review_r1.md), explorativ |
| **viele Ziele gleichzeitig** | kein Durchsatzvorteil, siehe unten | neu, beschreibend |
| **gekoppeltes TSVEC (β = 100)** | Netzstart nach 100 Schritten schlechter als `tsp_fill` (Faktor 2,31 auf CONF25) | [geprüft](reviews/e2_1t_result_review_r1.md), explorativ |
| **viele Schritte (1 000, Adam)** | auf CONF25 kein Unterschied zu `tsp_fill` nachweisbar (1,02) | [geprüft](reviews/e2_main_result_review_r1.md) |
| **Active Sensing gegen starke einfache Planer** | `tsp_ucb` schlägt das rohe Netz auf beiden Kerneln, `gpmi1` bei RBF. Gegen `dit630+S60` ist kein Vorteil des Netzes belegt | [geprüft](reviews/e1_9_conf_result_review_r1.md) |

**Die Zeiten der Kurve sind geschätzt** (gemessene Startzeit plus Schrittzahl mal Schrittzeit). Direkt kontrolliert ist nur der Punkt bei 0,41 s. Der Gleichstand bei 0,3 s ist deshalb ein Richtwert für diesen Rechner.

**Durchsatz (T3).** Bei je einer Bahn pro Ziel und 64 Zielen schafft das Netz auf der GPU 164 Ziele je Sekunde, `tsp_2opt` mit zwei CPU-Prozessen 167 (dort mit 16 Kopien). Bei 16 Vorschlägen sind es höchstens 12,6 gegen 16,4 für `tours16`. Mit 64 Zielen und 16 Vorschlägen bricht das Netz auf 2,1 ein — ohne OOM-Auslösung (`oom_chunked = 0`), vermutlich wegen GPU-Speicher-Auslagerung (Shared-Memory-Paging bei 64×16 Bahnen), nicht weiter untersucht. Je Punkt gibt es nur zwei gewertete Messungen.

**Nebenbefund `E_param`.** Nach diesem Maß ist das Netz bei gleicher Zeit mit Adam deutlich besser als beide Touren (0,71 und 0,47 über alle Formen). Die Leitmetrik ist `E_arclen`, deshalb ist das keine Hauptaussage. Die Thesis sollte aber sagen, dass das Urteil gegen `tsp_2opt` vom Maß abhängt.

**Kleine Nebenspitze (E2.7-P).** `dit630` besucht eine entfernte Spitze mit 10 % Masse in 36 von 36 Fällen, `tsp_fill` in einem. Der mittlere Fehler von `tsp_fill` ist trotzdem kleiner. Die Messung nutzt zudem den alten Pool aus Kopien und beruht auf Drehungen einer Form ([geprüft](reviews/e2_7p_result_review_r1.md), beschreibend). Deshalb keine Hauptaussage.

## 6 Empfohlene Darstellung in der Thesis

1. **Leitfrage:** „Wann lohnt sich ein gelernter Startwert?“ statt „Der gelernte Startwert ist besser“.
2. **Antwort in einem Satz:** Der Prior hilft, wenn das Ziel für eine Tour schwierig ist und genug Zeit zum Verfeinern bleibt. Auf einfachen Zielen oder bei sehr kurzer Zeit genügt eine Tour.
3. **Immer zwei Gegner zeigen:** Strahlen für den Nutzen gegenüber einem blinden Start und schnelle Touren für den Nutzen gegenüber einem guten einfachen Start.
4. **Eigener Beitrag:** der faire Vergleich bei gleicher gemessener Zeit mit starken einfachen Gegnern. Die [Literatursuche](13_literature_deep_dive.md) fand keine Arbeit, die das für ergodische Startwerte macht.
5. **Nicht schreiben:** „schneller als Heuristiken“, „robust bei Hindernissen“, „besser auf unbekannten Formen“ ohne den Zusatz, gegen wen und auf welchen Zielen.

## 7 Grenzen

- Ein Rechner (RTX 2070 SUPER, Ryzen 5 3600X) und eigene Python-Umsetzungen. Andere Hardware verschiebt den Punkt des Gleichstands.
- Ein Netz (`dit630`) mit CFG 1, 2D, 25 Kontrollpunkte, keine Hindernisse in Teil B.
- `tours16` entstand nach den früheren Ergebnissen. `HOLD60` wurde danach erzeugt und vor dem Lauf eingefroren.
- Die Gruppe „schwierig“ wurde gewählt, weil der Prior auf ähnlichen Stressformen gut war. Die Bestätigung gilt für diese Auswahl. Sie sagt nichts darüber, wie häufig solche Ziele in der Praxis sind.
- Die Zeitkontrolle umfasst zwölf der 60 Formen. Bei Sun mit 3,2 s bekam `tours16` im Median 4 % weniger Zeit.
- Abschnitt 4 A5, die Zeitkurve und die Vergleiche über alle Formen entstanden nach Sicht auf die Daten.

## 8 Nachrechnung und Reproduktion

Die registrierte Auswertung ist bytegleich reproduziert (11 von 11 Dateien). Die zehn Faktoren und p-Werte habe ich zusätzlich mit getrenntem Code direkt aus den Kurven berechnet, sie stimmen überein. Das ersetzt keine unabhängige Prüfung.

```powershell
$r = "Kontext/2026-12-19_autonome_forschung"; $c = "thesis_architecture/research_2026_12"
$out = "$r/runs/part_b_check_$([guid]::NewGuid().ToString('N'))"
# Section 3, T3 and the sub-group table (registered analysis)
.venv\Scripts\python.exe $c/analyze_part_b.py --clock_summary $r/runs/partb_clock/clock_summary.json --t1_run $r/runs/partb_t1_adam --t2_run $r/runs/partb_t2_sun --t3_run $r/runs/partb_t3_batch --out $out
# Both figures, A3 (all shapes), A5 and the time curve (exploratory supplement)
.venv\Scripts\python.exe $c/report_prior_advantages.py --out "$out/supplement"
.venv\Scripts\python.exe -m pytest $c/tests/test_report_prior_advantages.py $c/tests/test_part_b.py
```

Die Rohkurven von T1 (`partb_t1_adam/curves.csv`, 9 MB) liegen nur lokal, die von T2 im Repo. Ausgewertete Tabellen: [part_b_conf/](prior_advantages/part_b_conf/).
