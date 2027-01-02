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

## 2. Was gerade noch geprüft wird

Die beiden stärksten geprüften Aussagen nutzen ebenfalls 16 Tourkopien: Hindernisse (F-OBS) und die 126 Stressformen (F-OOD). `tours16` läuft dafür auf der CPU. Die Regel steht seit 06:28 Uhr in [decisions.md](decisions.md), vor Sicht auf die Werte:

> Ein Regime geht als Stärke in die Bestätigung, wenn `dit630` bei Adam 25 oder 100 auch `tours16` schlägt. Bei den Stressformen muss das 95-%-Intervall des Fehlerfaktors unter 1 liegen, bei Hindernissen das des Win-Scores über 0.

## 3. Rangliste

Rang nach erwartetem Nutzen, Bedeutung für die Thesis und Kosten. T1 und T3 hängen am Ergebnis aus Abschnitt 2.

| Rang | Test | Warum er etwas bringen kann | Was dagegen spricht | GPU-h |
|---:|---|---|---|---:|
| 1 | **T1 Hindernisse auf CONF25** | Stärkster registrierter Vorteil (90–96 % gegen 79 % zulässig), bisher nur VAL mit einem Start | 16 Tourkopien scheitern gemeinsam. Mit `tours16` kann der Abstand schrumpfen | 0,5–1 |
| 2 | **T2 Teurer Löser (Sun)** | Bei 36 ms je Schritt zählt die Startzeit kaum. Bisher 0,57–0,65 gegen `tsp_fill` | Gleiche Frage nach der Vielfalt | 1 |
| 3 | **T3 Neue Formen nach Schichten** | Zeigt, für welche Ziele der Prior hilft: Standardformen, schwierige Ziele ohne klare Spitzen, hohle Ringe als Gegenprobe | Auf Standardformen ist mit Adam wenig zu erwarten | 1 |
| 4 | **T4 Gemischter Pool** | Kann Ausreißer bei Ringen verhindern (MISO, ProxPI). Läuft in T1 und T3 als Zusatzarm mit | Auf VAL kein Gewinn im Median | in T1/T3 |
| 5 | **T5 Viele Dichten gleichzeitig** | Zahl fehlt bisher, sehr billig | 2-opt schafft rund 80 Dichten je Sekunde auf einem Kern. Ein Vorteil ist unwahrscheinlich | 0,3 |

**Nicht geplant:**

- **Längere Bahnen:** Alle Modelle haben 25 Kontrollpunkte und müssten neu trainiert werden.
- **Weitere Active-Sensing-Varianten:** `tsp_ucb` und `gpmi1` liegen dort stabil vorn.
- **Zeitlich veränderliche Felder:** Laut Literatur ein gutes Gebiet für Ergodik, bis zum 09.01. aber zu groß.

## 4. Entwurf der Präregistrierung (für #175)

Gemeinsam für alle Tests:

- **Arme:** `dit630_c1` (Hauptarm), `tours16`, `tsp_fill` mit 2-opt, Strahlen, dazu `mix1` (1 Tour + 15 Netzbahnen). N = 16, gleiche Starts.
- **Hauptgröße:** `E_arclen`. Immer mitberichtet: `E_param`, Länge, Ruck, Zulässigkeit, 90-%-Quantil.
- **Zeit:** Zuerst werden die Startzeiten aller Arme direkt gemessen, ohne Blick auf die Fehler. Daraus folgt für jeden Arm die Schrittzahl zum gleichen Zeitlimit. Der Lauf speichert alle 5 Schritte, damit das Raster keinen Arm benachteiligt.
- **Statistik:** Mittel über Starts je Dichte, zweiseitiger Wilcoxon-Test, 95-%-Bootstrap-Intervall, Holm je Familie.
- **Urteil:** „Der Prior hilft“ nur bei p_Holm < 0,05 **und** einem Intervall, das keinen Gleichstand enthält. Jeder Test wird berichtet, auch wenn das Netz verliert.

| Test | Formen | Lauf | Haupttests |
|---|---|---|---|
| **T1** | CONF25, 4 Layouts, 3 Starts | Reparatur, dann Adam 25 und 100 | Win-Score `dit630_c1` gegen `tours16` bei 25 und 100 Schritten (Holm über 2) |
| **T2** | HOLD60, 1 Start | Sun 25 und 100 Schritte. Die Touren bekommen die Schritte dazu, die der gemessenen Differenz der Startzeit entsprechen | `dit630_c1` gegen `tours16` bei beiden Budgets über alle 60 Formen (Holm über 2) |
| **T3** | HOLD60, 2 Starts | Adam bis 200 Schritte, Zeitlimit 0,46 s | `dit630_c1` gegen `tours16` und gegen `tsp_fill` in jeder der drei Schichten (Holm über 6) |

- **HOLD60** sind 60 neue Formen mit Seeds ab 950 000: 20 Standardformen (Familien wie VAL), 20 ohne klare Spitzen (Plateaus, gebogene Bänder, 20 Moden, diffuse Ziele) und 20 hohle Ringe. Abstand zu Training, VAL und CONF25 wie bei CONF25 (Hellinger über 0,1).
- **Warum 60 Formen statt mehr Starts:** Die Unterschiede hängen vor allem an der Form (ICC 0,79). Mehr Starts bringen kaum Genauigkeit.
- **Verworfen für T1:** neue Referenzwerte R*. Der Win-Score braucht sie nicht, und sie wären der teuerste Teil.
- **Vorhandenes nutzen:** `tour_pool.py`, `tour_pool_regimes.py`, `run_w6.generate`, `analyze_e2_ext.obs_contrast`. Gesperrte Läufer bleiben unverändert.

## 5. GPU-Budget bis 09.01., 12:00 Uhr

| Arbeit | GPU-h |
|---|---:|
| Teil B: T1 bis T5 mit Zeitmessung und Smoke-Läufen | **bis 6** (statt bis 45) |
| W8-Kern `BB0` und `CE4`, je 3 Seeds, mit Auswertung | 81 |
| W8-Zusatz `BB2` | 31 |
| Summe | 118 |
| verfügbar ab 02.01., 07:00 Uhr | 173, bei nächtlichen Pausen etwa 110 |

- Die Zeiten für Teil B sind aus gemessenen Läufen hochgerechnet (E2.3: 300 Hinderniszellen mit 1 000 Schritten und zwei Lösern in 46 Minuten).
- Die W8-Kürzung ist mit zwei Auflagen [freigegeben](reviews/w8_amendment_review_r1.md) und wird in #178 umgesetzt.
- Teil B läuft zwischen zwei W8-Abschnitten. Zeitmessungen brauchen eine freie GPU.
- Der frei gewordene Platz geht zuerst an `BB2`, danach an S7.

## 6. Folgen für die Aussagen der Thesis

- **Nicht mehr verwenden:** „Mit schneller Inferenz schlägt das Netz `tsp_fill` bei gleicher Zeit.“
- **Nur mit Hinweis auf den Pool:** alle N = 16-Vorteile gegen `tsp_fill`, auch die geprüften.
- **Unverändert:** der deutliche Vorteil gegen Strahlen und andere blinde Starts bei gleicher Schrittzahl.
- Der Befund passt zu WARP (Abschnitt 5.1 in [13](13_literature_deep_dive.md)): Gewinne gelernter Startwerte schrumpfen, sobald der einfache Startwert gut gewählt ist.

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
