# 14b Testauswahl: Wo lohnt sich ein fairer Test des gelernten Priors?

- **Stand:** 02.01.2027, 06:40 Uhr · **Autor:** Claude Code (#174) · **Prüfung durch einen Nichtautor: offen**
- **Grundlage:** [Evidenzkarte 14a](14a_prior_evidence_map.md) mit [Review](reviews/prior_evidence_map_review_r1.md), [Literatur 13](13_literature_deep_dive.md)
- **Status:** Vorschlag. Vor einem GPU-Lauf müssen Präregistrierung und Code unabhängig geprüft sein (#175).

## 1. Neuer Befund, der die Auswahl ändert

Der bisher stärkste einfache Gegner `tsp_fill` war in zwei Punkten zu schwach:

1. **Zu langsam.** Von 0,27 s entfallen rund 0,24 s auf ein exaktes Verfahren in reinem Python. Mit 2-opt dauert die Tour 0,012 s.
2. **Ohne Vielfalt.** Die 16 Kandidaten sind leicht verrauschte Kopien einer Tour. Das Netz liefert 16 verschiedene Bahnen.

Ich habe deshalb `tours16` gebaut: dieselbe Tourregel, aber 16 verschiedene Touren mit 2-opt. Das Ergebnis auf VAL (24 Dichten, je 3 Starts, explorativ, p unkorrigiert, Werte unter 1 sprechen für das erste Verfahren):

| Vergleich, N = 16 | `E_arclen` | `E_param` |
|---|---|---|
| `tours16` gegen `tsp_fill`, je 100 Schritte | 0,84 [0,77; 0,97], p = 0,001 | 0,81 [0,65; 1,14], p = 0,11 |
| `dit630_c1` gegen `tsp_fill`, je 100 Schritte | 0,75 [0,62; 0,84], p = 0,006 | 0,72 [0,57; 0,82], p = 0,001 |
| `dit630_c1` gegen `tours16`, je 25 Schritte | 0,89 [0,72; 1,04], p = 0,10 | **0,68** [0,56; 0,75], p = 4·10⁻⁵ |
| `dit630_c1` gegen `tours16`, je 100 Schritte | 0,91 [0,74; 1,01], p = 0,25 | 0,74 [0,66; 0,95], p = 0,05 |

`tours16` und `dit630_c1` brauchen vor Adam etwa gleich lang (0,18 und 0,19 s). Gleiche Schrittzahl ist hier also auch etwa gleiche Zeit. Die Zeiten sind aus getrennten Messungen zusammengesetzt und nicht direkt gemessen.

Gegen eine einzelne schnelle Tour (16 verrauschte Kopien, 2-opt) bei gleicher geschätzter Zeit:

| Formen | Zeit | Schritte Netz / Tour | `E_arclen` | `E_param` |
|---|---:|---|---|---|
| VAL | 0,32 s | 50 / 100 | 1,05 [0,92; 1,14] | 0,53 [0,45; 0,66] |
| VAL | 0,58 s | 150 / 200 | 0,89 [0,79; 0,98], p = 0,17 | 0,64 [0,55; 0,91] |
| CONF25 | 0,32 s | 50 / 100 | **1,26** [0,96; 1,90], p = 0,02 | 0,63 [0,52; 1,13], p = 0,003 |
| CONF25 | 0,58 s | 150 / 200 | 1,02 [0,93; 1,15] | 0,78 [0,54; 0,90], p = 0,001 |

**Was das heißt:**

- **Im freien Raum ist mit Adam bei `E_arclen` kein sicherer Zeitvorteil des Priors übrig.** Die Schätzung liegt gegen `tours16` bei rund 10 % weniger Fehler, das ist nicht gesichert.
- Ein Teil des bisherigen Vorteils bei N = 16 kommt von der Vielfalt des Pools.
- Bei `E_param` bleibt ein früher Vorteil. Die Leitmetrik ist aber `E_arclen`. Das ist ein Nebenbefund.
- Eine Tour im Netz-Pool (1 + 15) ändert auf VAL nichts (1,00 [0,98; 1,01] nach 100 Schritten).
- **Grenzen:** `tours16` wurde erst nach Sicht auf die bisherigen Ergebnisse gebaut. Seine Parameter standen vor der ersten Auswertung fest. Auf CONF25 ist `tours16` noch nicht gelaufen.

## 2. Ergebnis der Fairness-Prüfung auf Hindernissen und Stress-126 (Regel 06:28)

Die beiden stärksten geprüften Aussagen (`F-OBS` auf den vier Hindernis-Layouts und `F-OOD` auf den 126 Stressformen) nutzten bislang 16 Kopien einer Tour (`tsp_fill`). `tour_pool_regimes.py` hat alle `100` Hinderniszellen und `126` Stresszellen auf der CPU gegen `tours16` nachgerechnet (numerischer Abgleich von gespeicherten `tsp_fill`-Pools CPU vs. GPU über `30` Prüfzellen: `|log E|`-Median `5,7·10⁻⁸` bis `7,7·10⁻⁷`, max. `1,5·10⁻⁵`; Tabellen: [regimes_obstacles.csv](prior_advantages/tour_pool/regimes_obstacles.csv), [regimes_stress.csv](prior_advantages/tour_pool/regimes_stress.csv), [regimes_stress_families.csv](prior_advantages/tour_pool/regimes_stress_families.csv), explorativ, Prüfung durch einen Nichtautor offen).

Die vor Sicht auf die Daten in [decisions.md](decisions.md) (`02.01. 06:28`) festgelegte Regel entscheidet eindeutig:

> Ein Regime geht als Stärke in die Bestätigung, wenn `dit630` bei Adam 25 oder 100 auch `tours16` schlägt: bei den Stressformen mit 95-%-Intervall des Fehlerfaktors ganz unter 1, bei Hindernissen mit 95-%-Intervall des Win-Scores ganz über 0.

| Regime (Adam, N = 16, `dit630` gegen `tours16`) | Schritte | Hauptkennwert (`E_arclen`) | 95-%-Intervall | p (unkorr.) | Nebenwerte | Urteil nach Regel 06:28 |
|---|---:|---|---|---:|---|---|
| **Hindernisse (`obstacles4`, 4 Layouts, 24 Dichten)** | 0 | Win −0,500 | [−0,500; 0,000] | 0,029 | zulässig 92 % vs. 95 %, Faktor 1,38 | — |
| **Hindernisse (`obstacles4`)** | 25 | Win **0,000** (Mittel −0,078) | **[−0,500; 0,000]** | 0,583 | zulässig **84 % vs. 92 %**, Faktor 1,04 | **nicht bestanden** |
| **Hindernisse (`obstacles4`)** | 100 | Win **0,000** (Mittel −0,068) | **[−0,500; +0,250]** | 0,617 | zulässig **90 % vs. 96 %**, Faktor 1,17 | **nicht bestanden** |
| **Stress-126 (42 Einheiten, 7 Familien)** | 0 | Faktor 0,931 | [0,720; 1,064] | 0,442 | `E_param` 0,904, Länge 1,27× | — |
| **Stress-126 (42 Einheiten)** | 25 | Faktor **0,804** (`33/42`) | **[0,683; 0,879]** | **0,0040** | 7-Familien-KI `[0,506; 0,997]`, `E_param` 0,713, Länge 1,21×, Ruck 1,42× | **bestanden** |
| **Stress-126 (42 Einheiten)** | 100 | Faktor **0,827** (`31/42`) | **[0,748; 0,907]** | **0,00027** | 7-Familien-KI `[0,664; 0,982]`, `E_param` 0,728, Länge 1,15×, Ruck 1,15× | **bestanden** |

**Was die beiden Ergebnisse zeigen:**

1. **Der bisherige Hindernis-Vorteil (`F-OBS`) war ein Pool-Vielfalts-Artefakt.** Sobald der einfache Gegner 16 verschiedene Touren statt 16 Kopien nutzt, steigt seine Zulässigkeit von `56 % / 79 %` (`tsp_fill` @25/@100) auf **`92 % / 96 %`** (`tours16`) und übertrifft `dit630` (`84 % / 90 %`; in `u_trap` sogar `80 % / 84 %` gegen `60 % / 64 %`). Auch `unet630` verliert bei 100 Schritten knapp gegen `tours16` (Win `−0,5 [−0,5; 0,0]`, `p = 0,047`). Hindernisse werden deshalb **aus der Rangliste der Prior-Stärken gestrichen** und nicht als Hauptaussage auf CONF25 bestätigt.
2. **Auf den 126 Stressformen hält der Vorteil von `dit630` auch gegen `tours16` stand — und zeigt klar, woher er kommt.** Aufgeschlüsselt nach den sieben Stressfamilien (`regimes_stress_families.csv`, `dit630 / tours16`, `E_arclen`, `n = 6` Einheiten je Familie):
   - **`far` (weit getrennte Moden):** `@25` **`0,376 [0,303; 0,577]`** (`6/6`, `q90 = 0,63`), `@100` **`0,590 [0,396; 0,790]`** (`6/6`, `q90 = 0,84`).
   - **`imbalance` (stark ungleiche Modengewichte):** `@25` **`0,484 [0,442; 0,670]`** (`6/6`, `q90 = 0,85`), `@100` **`0,689 [0,602; 0,805]`** (`6/6`, `q90 = 1,00`).
   - **`thin` (dünne/anisotrope Grate):** `@25` `0,656 [0,346; 1,045]` (`5/6`), `@100` **`0,554 [0,393; 0,865]`** (`5/6`).
   - **`strokes` / `multiscale` / `islands`:** kleiner Vorteil oder neutral (`0,83–0,93` bei 25–100 Schritten).
   - **`rings` (hohle Ringe — scharfe Gegenprobe):** `@25` **`3,352 [1,534; 4,610]`** (`0/6`, `q90 = 18,4`), `@100` `1,147 [0,870; 1,865]` (`1/6`, `q90 = 7,5`).
   - **Zielkonflikt ehrlich benennen:** Auf Stress-126 sind die `dit630`-Bahnen im Median `1,21×` (`@25`) bzw. `1,15×` (`@100`) länger und haben `1,42×` bzw. `1,15×` höheren Ruck (`jerk_constant`) als `tours16`. Auf `rings` ist `dit630` trotz `1,70–1,82×` längerer Bahn deutlich schlechter — Länge allein erklärt den Gewinn also nicht; entscheidend ist, dass kurze 12-Punkt-Touren bei weit getrennten, stark unbalancierten oder dünnen Zielen zu wenig masseproportionale Schleifen legen.

## 3. Aktualisierte Rangliste (nach dem `tours16`-Tor)

Rang nach erwartetem Nutzen, Bedeutung für die Thesis und Kosten (aktualisiert nach dem CPU-Ergebnis aus Abschnitt 2):

| Rang | Test | Warum er etwas bringen kann | Was dagegen spricht | GPU-h |
|---:|---|---|---|---:|
| 1 | **T1 (vormals T3) Neue Formen nach Schichten (`HOLD60`) inkl. `mix1` (T4)** | Einziges Adam-Regime, das das `tours16`-Tor klar bestanden hat (`far` 0,38–0,59, `imbalance` 0,48–0,69, `thin` 0,55–0,66). Prüft zugleich Standardformen, schwierige Ziele (`far`/`imbalance`/`thin`/Plateaus) und hohle Ringe samt gemischtem Pool `mix1` (1 Tour + 15 Netzbahnen) gegen Ausreißer | Auf Standardformen mit Adam kaum Zeitgewinn; Längen-/Ruck-Zielkonflikt | 1–1,5 |
| 2 | **T2 Teurer Löser (Sun) auf `HOLD60`** | Bei 36 ms je Schritt zählt die Startzeit kaum. Bisher 0,57–0,65 gegen `tsp_fill`; auch bei gleicher Wanduhrzeit realer Hebel | Gegen `tours16` noch ungetestet; Pool-Vielfalt kann Abstand verkleinern | 1 |
| 3 | **T3 (vormals T5) Viele Dichten gleichzeitig (Batch-Durchsatz)** | Zahl fehlt bisher, sehr billig, direkter Bezug zu Aghazadeh et al. (Training je Dichte) | 2-opt schafft rund 80 Dichten/s auf einem CPU-Kern (mit Multi-Core noch mehr); Vorteil unwahrscheinlich | 0,3 |
| *entfällt* | *Hindernisse auf CONF25 (vormals T1)* | — | **Durch das vorab registrierte `tours16`-Tor gefallen** (`0,0 [−0,5; +0,25]`, Zulässigkeit `90 %` vs. `96 %`). Wird stattdessen ehrlich als Pool-Vielfalts-Artefakt dokumentiert | 0 |

**Nicht geplant:**

- **Hindernisse auf CONF25:** gemäß Regel 06:28 gestrichen (spart ~1 GPU-h).
- **Längere Bahnen:** Alle Modelle haben 25 Kontrollpunkte und müssten neu trainiert werden.
- **Weitere Active-Sensing-Varianten:** `tsp_ucb` und `gpmi1` liegen dort stabil vorn.
- **Zeitlich veränderliche Felder:** Laut Literatur ein gutes Gebiet für Ergodik, bis zum 09.01. aber zu groß.

## 4. Entwurf der Präregistrierung (für #175)

Gemeinsam für alle Tests:

- **Arme:** `dit630_c1` (Hauptarm), `tours16`, `tsp_fill` mit 2-opt, Strahlen, dazu `mix1` (1 2-opt-Tour + 15 Netzbahnen). N = 16, gleiche Starts.
- **Hauptgröße:** `E_arclen`. Immer mitberichtet: `E_param`, Länge, Ruck (`jerk_constant`), 90-%-Quantil (`q90`), Zahl verschiedener guter Lösungen (GLENS).
- **Zeit:** Zuerst werden die Startzeiten aller Arme direkt gemessen (auf freier GPU, 2-opt auch Multi-Core für T3), ohne Blick auf die Fehler. Daraus folgt für jeden Arm die Schrittzahl zum gleichen Zeitlimit. Der Lauf speichert alle 5 Schritte, damit das Raster keinen Arm benachteiligt.
- **Statistik:** Mittel über Starts je Dichte, zweiseitiger Wilcoxon-Test, 95-%-Bootstrap-Intervall, Holm je Familie.
- **Urteil:** „Der Prior hilft“ nur bei p_Holm < 0,05 **und** einem Intervall, das keinen Gleichstand enthält. Jeder Test wird berichtet, auch wenn das Netz verliert.

| Test | Formen | Lauf | Haupttests |
|---|---|---|---|
| **T1** | `HOLD60`, 2 Starts | Adam bis 200 Schritte, direkt gemessenes Zeitlimit (≈ 0,46 s) plus gleiche Schrittzahlen (25, 100) | `dit630_c1` gegen `tours16` und gegen `tsp_fill` (2-opt) in jeder der drei Schichten (Holm über 6); sekundär `mix1` gegen `dit630_c1` und `tours16` auf `q90` der Ring-Schicht |
| **T2** | `HOLD60`, 1 Start | Sun 25 und 100 Schritte. Die Touren bekommen die Schritte dazu, die der gemessenen Differenz der Startzeit entsprechen | `dit630_c1` gegen `tours16` bei beiden Budgets über alle 60 Formen (Holm über 2) |
| **T3** | `HOLD60` (`B ∈ {1, 4, 16, 64}`) | Reiner Durchsatz-Benchmark: `dit630_c1` gebatcht auf GPU vs. 2-opt-Tour (1 Kern und Multi-Core) | Beschreibende Durchsatzkurve (Dichten/s) |

- **`HOLD60`** sind 60 neue Formen mit Seeds ab 950 000:
  - **Schicht 1 (Standard, 20):** Familienmix wie VAL.
  - **Schicht 2 (Tour-schwach / Stress-Analog, 20):** gezielt aus den im `tours16`-Tor erfolgreichen Typen — weit getrennte Moden (`far`), stark unbalancierte Moden (`imbalance`), dünne anisotrope Grate (`thin`) sowie flache Plateaus / viele diffuse Moden ohne klare Spitzen.
  - **Schicht 3 (Gegenprobe Ringe, 20):** hohle Ringe (bekannte Schwäche des Netzes; prüft zugleich, ob `mix1` die Ausreißer abschneidet).
  - Abstand zu Training, VAL und CONF25 wie bei CONF25 (Hellinger über 0,1).
- **Warum 60 Formen statt mehr Starts:** Die Unterschiede hängen vor allem an der Form (ICC 0,79). Mehr Starts bringen kaum Genauigkeit.
- **Vorhandenes nutzen:** `tour_pool.py`, `tour_pool_regimes.py`, `run_w6.generate`, `analyze_e2_ext.py`. Gesperrte Läufer bleiben unverändert.

## 5. GPU-Budget bis 09.01., 12:00 Uhr

| Arbeit | GPU-h |
|---|---:|
| Teil B: T1 bis T3 mit Zeitmessung und Smoke-Läufen (ohne Hindernisse) | **bis 4,5** (statt bis 45) |
| W8-Kern `BB0` und `CE4`, je 3 Seeds, mit Auswertung | 81 |
| W8-Zusatz `BB2` | 31 |
| Summe | **116,5** |
| verfügbar ab 02.01., 07:00 Uhr | 173, bei nächtlichen Pausen etwa 110 |

- Die W8-Kürzung ist [freigegeben](reviews/w8_amendment_review_r1.md), umgesetzt und [unabhängig geprüft](reviews/w8_amendment_impl_review_r1.md).
- Teil B läuft zwischen zwei W8-Abschnitten. Zeitmessungen brauchen eine freie GPU.
- Der frei gewordene Platz geht zuerst an `BB2`, danach an S7.

## 6. Folgen für die Aussagen der Thesis

- **Nicht mehr verwenden:** „Mit schneller Inferenz schlägt das Netz `tsp_fill` bei gleicher Zeit“ (mit Adam im freien Raum) und „Der gelernte Prior erzielt bei Hindernissen höhere Zulässigkeit als Touren-Heuristiken“ (war ein Pool-Vielfalts-Artefakt; `tours16` erreicht 96 % gegenüber 90 % bei `dit630`).
- **Nur mit Hinweis auf den Pool:** alle N = 16-Vorteile gegen `tsp_fill`, auch die geprüften (`F-OBS` auf VAL verliert gegen `tours16`, `F-OOD` auf Stress-126 hält dagegen auch gegen `tours16` stand).
- **Bleibt stark und belastbar:** (1) der deutliche Vorteil gegen Strahlen und andere blinde Starts bei gleicher Schrittzahl, (2) der Vorteil auf OOD-Stressformen mit weit getrennten, stark unbalancierten oder dünnen Moden (`far`, `imbalance`, `thin`) auch gegen `tours16` (zu bestätigen in T1), und (3) der Vorteil bei teuren Lösern wie Sun (zu bestätigen gegen `tours16` in T2).
- Der Befund passt zu WARP (Abschnitt 5.1 in [13](13_literature_deep_dive.md)): Gewinne gelernter Startwerte schrumpfen oder verschwinden, sobald der einfache Startwert gut gewählt ist — und bleiben genau dort bestehen, wo die Heuristik strukturell schwächelt.

## 7. Reproduktion

```powershell
$o = "Kontext/2026-12-19_autonome_forschung/prior_advantages/tour_pool"; $c = "thesis_architecture/research_2026_12"
.venv\Scripts\python.exe $c/tour_pool.py clock --out $o
.venv\Scripts\python.exe $c/tour_pool.py probe --out $o --max_minutes 30
.venv\Scripts\python.exe $c/analyze_tour_pool.py --probe $o
.venv\Scripts\python.exe $c/tour_pool_regimes.py run --regime u_trap,dice6,narrow_gate,diagonal_barrier,stress --out $o --max_minutes 120
.venv\Scripts\python.exe $c/tour_pool_regimes.py analyze --out $o
.venv\Scripts\python.exe -m pytest $c/tests/test_tour_pool.py
```
