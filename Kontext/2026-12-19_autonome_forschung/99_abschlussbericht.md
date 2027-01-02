# Abschlussbericht: Active Sensing und gelernter ergodischer Prior

**Zwischenstand vom 01.01.2027.** Die Hauptversuche beantworten RQ1 bis RQ3. Die Architekturentscheidung und drei von zwölf Zusatzstufen sind offen. Neu und nach Kleinpräzisierungen [unabhängig geprüft](reviews/e1_s8_result_review_r1.md) ist die Auswertung zum κ-Zeitplan (S8, Abschnitte 3.8 und 9.2, [08 §25](08_rq1_e1_1.md)). Ebenfalls vom 01.01. und nach Kleinpräzisierungen [unabhängig geprüft](reviews/e1_s6_result_review_r1.md) ist die Auswertung zum Startpunkt (S6, Abschnitte 3.8 und 9.2, [08 §24](08_rq1_e1_1.md)). Seit dem 31.12. enthalten und nach Kleinpräzisierungen [unabhängig geprüft](reviews/e1_s4_result_review_r1.md) ist die Auswertung der ODE-Schritte in RQ1 (S4, Abschnitt 3.6, [08 §23](08_rq1_e1_1.md)). Der Stand vom 30.12. enthielt die Prüfung der Strecke je Runde (S1, Abschnitte 3.4 und 3.8, [08 §22](08_rq1_e1_1.md)), die samt dem damaligen Zwischenstand nach kleinen Korrekturen [unabhängig geprüft](reviews/e1_s1_and_interim_report_review_r1.md) ist. Bei E2.8 ist eine Zeitmessgruppe auffällig. Abschnitt 9 grenzt deshalb die Belastbarkeit der Ergebnisse ein. Der [Prüfstand](#10-prüfstatus) gilt jeweils für die dort genannte Fassung. Nach W8 und den Zusatzläufen steht die unabhängige Prüfung der Endfassung an. Die ausführliche Vorgängerfassung steht in Git (Commit `385829e86`).

- **geprüft:** Ein anderer Agent hat Zahlen und Deutung freigegeben.
- **explorativ:** nicht vorab registriert oder nicht für Mehrfachtests korrigiert. Als Hinweis lesen, nicht als Beleg.

## 1 Die Antworten in Kürze

### RQ1 · Active Sensing

**Wann ist die Wahrheit rekonstruiert?** Das hängt vor allem vom Kernel ab. Mit dem Attentive Kernel (AK) brauchen die besten vier Verfahren im Mittel 6,6 bis 6,7 Runden oder 31 bis 32 Streckeneinheiten. Mit festem RBF-Kernel schafft das nur `gpmi1` ähnlich schnell (7,0 Runden, 32,4 Einheiten), danach folgt `tsp_ucb` (8,3 Runden, 38,4). Die übrigen brauchen länger oder erholen sich bis Strecke 60 oft gar nicht. Auf neuen Formen (CONF25) hat bei AK `tsp_ucb` mit 31 Einheiten die kürzeste mittlere Erholungsstrecke (6,7 Runden), bei RBF `gpmi1` mit 35 Einheiten (7,5 Runden).

**Welches Verfahren ist am besten?**
- **RBF:** `gpmi1`, eine gierige Planung nach Informationsgewinn, gewinnt klar. Es erholt sich in 75 von 75 Läufen auf VAL und 74 von 75 auf CONF25. `igreedy` und beide `dit630`-Varianten schlägt es in allen sechs registrierten Tests. (auf CONF25 bestätigt, geprüft)
- **AK:** Vier Verfahren liegen bei der Erholung dicht beieinander: `igreedy`, `gpmi1`, `tsp_ucb` und `dit630` mit 60 Schritten Sun FM-Stein. (VAL, explorativ) Auf CONF25 erholt sich `tsp_ucb` früher als `igreedy` (−4,7) und `gpmi1` (−3,0). Auf VAL war das nicht signifikant, es ist also nicht über beide Formsätze gesichert ([geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md)). Zwischen `gpmi1` und `igreedy` oder `dit630@0` ist auf CONF25 kein Unterschied gesichert. `igreedy` liegt dort vor `dit630@0`.

**Wie gut ist die gelernte Variante?**
- **Eine einfache Tour rekonstruiert früher als das rohe Netz.** `tsp_ucb` optimiert die Reihenfolge der Maxima der Planungsdichte ohne Netz und ohne SVGD. Im Median der gepaarten Differenzen auf neuen Formen rekonstruiert es 12,7 (RBF) und 7,3 (AK) Einheiten früher als `dit630@0`, auf VAL waren es 14,6 und 6,3. (VAL explorativ, für CONF25 vorab registriert und bestätigt, [geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md))
- **Gegen das Netz mit Sun** ist auf neuen Formen bei der Erholungsstrecke kein Unterschied nachweisbar (−0,3 [−5,0; +2,7] und −2,0 [−3,7; +0,7]). Die Tour plant aber in 0,35 s statt rund 3 s je Runde. Ein Vorteil des gelernten Planers gegenüber einfachen Verfahren ist damit nicht belegt. ([geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md))
- **Ohne Verfeinerung** schlagen die Netze den Lawnmower auf beiden Kerneln und meist auch 16 Strahlen mit 100 Adam-Schritten. Mit AK liegen sie hinter `igreedy`. (auf CONF25 bestätigt)
- **25 Adam-Schritte machen die Rekonstruktion schlechter**, obwohl sie das Planungsziel verbessern. (auf CONF25 bestätigt)
- **Sun FM-Stein ist der einzige getestete Löser, der den gelernten Start weiter verbessert.** Auf neuen Formen spart er gegenüber `dit630@0` 10,3 Einheiten bei RBF und 4,7 bei AK. Das registrierte Gesamturteil ist wegen einer zu früh beendeten Mission trotzdem formal nicht erreicht. Bei RBF bleibt `gpmi1` besser. Die Planung dauert rund 3 s je Runde, mit 20 statt 60 Schritten 1,3 s. (CONF25, [geprüft](reviews/e1_6_sun_result_review_r1.md), [08 §21](08_rq1_e1_1.md))

**Hilft Ergodizität?** Die Netze decken die wahre Verteilung viel besser ab als `igreedy` (Fehler `E_truth` beim 0,34- bis 0,43-Fachen von `igreedy` in den drei auf CONF25 bestätigten Vergleichen). `tsp_ucb` und der klassische ergodische Regler `smc` schlagen `igreedy` dabei aber ähnlich deutlich. Eine gute Abdeckung führt nicht automatisch zu einer besseren Rekonstruktion. Über acht Verfahren hängen beide Größen kaum zusammen (Rangkorrelation 0,02 bis 0,15). (geprüft, auf CONF25 bestätigt)

### RQ2 · Wert des gelernten Priors

- **Ohne Optimierung** hat eine Netzbahn nur 7 bis 18 % des Fehlers einer Strahlenbahn. Gegen `tsp_fill`, eine einfache Tour durch die Zieldichte, ist kein Vorteil nachgewiesen. (geprüft)
- **Frühe Verfeinerung.** Bei 25 und 100 Adam-Schritten liegt der mediane E_arclen-Faktor von `dit630` gegenüber `tsp_fill` auf CONF25 bei 0,71 und 0,76. Die explorativen Rangtests bleiben knapp über 5 %. Eine Ersparnis an Schritten bis zur registrierten Schwelle ist nicht belegt.
- **Glattheit.** Nach 25 Adam-Schritten bleibt der Ruck einer einzelnen `dit630`-Bahn bei gleicher Geschwindigkeit fast unverändert. Nach 1 000 Schritten wächst er um 20 bis 37 %. Bei gleicher Fahrdauer verdoppelt er sich ungefähr, weil dann die längere Strecke schneller durchfahren wird. (Abschnitt 4.4)
- **Auf den 126 Stressformen** hat `dit630` mit 16 Kandidaten nach 100 Adam-Schritten weniger Fehler als `tsp_fill`. Ob das auf neue Formfamilien übertragbar ist, bleibt offen. **Mit Hindernissen** gewinnen `dit630` und `unet630` nach Reparatur und 100 Adam-Schritten im kombinierten Vergleich von Zulässigkeit und Fehler gegen `tsp_fill`. (registriert, geprüft) Gegen 16 verschiedene Touren ist dieser Hindernisvorteil nicht belegt. ([geprüft](reviews/test_plan_14b_review_r1.md), explorativ)
- **Neu, bei gleicher Rechenzeit auf 60 neuen Formen** ([Bericht 14](14_prior_advantages.md), [geprüft](reviews/part_b_result_review_r1.md)): Auf schwierigen Zielen schlägt der Prior 16 verschiedene Touren (Faktor 0,76, p_Holm = 0,022), eine einzelne schnelle Tour aber nicht nachweisbar (0,88). Auf Standardformen ist kein Vorteil belegt. Mit Adam liegen Touren bis etwa 0,25 s vorn. (Abschnitt 4.8)
- **Schnellere Inferenz** (CFG 1, zwischengespeicherte Konditionierung) senkt die Erzeugungszeit auf 29 bis 56 % und ist angenommen. (registriert, geprüft)

### RQ3 · Frühere Aussagen

Die meisten der 30 geprüften Aussagen gelten nur unter bestimmten Bedingungen, eine ist widerlegt (Abschnitt 5). Der oft genannte Faktor 15 stammt aus dem Vergleich mit `lintsvec` ohne Optimierung über fünf Runden mit Kandidatenauswahl. Daraus lässt sich die Qualität einer einzelnen Netzprobe nicht ableiten.

### Was folgt für die Thesis?

1. Der Prior lohnt sich vor allem bei schwierigen Zielen, wenn genug Zeit zum Verfeinern bleibt. Auf einfachen Zielen oder bei sehr kurzer Zeit genügt eine schnelle Tour (Abschnitt 4.8, Prüfung offen).
2. Für Active Sensing darf die Arbeit keine allgemeine Überlegenheit des gelernten Planers behaupten. `gpmi1` und `tsp_ucb` gehören als Baselines hinein, sonst wirkt das Netz stärker, als es ist.
3. Für eine frühe Rekonstruktion würde ich bei den getesteten Netzen die 25 Adam-Schritte weglassen. Bei mehr Rechenzeit lohnt sich für `dit630` Sun FM-Stein. Diese Empfehlung bezieht sich auf die Rekonstruktion im hindernisfreien Versuch.

## 2 Grundlagen

| Begriff | Bedeutung |
|---|---|
| VAL | 25 Validierungsformen. Zwei sind identisch, also 24 unabhängige Dichten. Sie dienten auch der Modellwahl. |
| CONF25 | 25 neu erzeugte Formen zur Bestätigung, disjunkt zum Training ([Prüfung](reviews/conf25_review_r1.md)) |
| r(D) | (H₀ − H(D)) / (H₀ − H_ref). H ist der Hellinger-Abstand zwischen Belief und Wahrheit, H_ref der Wert einer sehr dichten Vermessung. |
| erholt | r ≥ 0,90 ab einer Strecke und dann durchgehend bis D = 60 |
| RMDT90, RMRT90 | mittlere Strecke bzw. Rundenzahl bis zur Erholung. Nicht erholte Läufe zählen mit 60 bzw. 12. |
| E_param, E_arclen | ergodischer Fehler nach Spline-Parameter bzw. nach Bogenlänge. Kleiner ist besser. |
| E_truth | ergodischer Fehler der gefahrenen Bahn gegen die wahre Verteilung, nach Bogenlänge |
| R* | bester bekannter Fehler je Ziel und Start, aus 16 Neustarts mit je 3 000 Adam-Schritten. Kein bewiesenes Optimum. |
| `X@0`, `X+A25`, `X+S60` | Start vom Netz X (oder von Strahlen, `lin`), ohne Verfeinerung, mit 25 Schritten Adam-SVGD bzw. mit 60 Schritten Sun FM-Stein |
| `igreedy`, `cgreedy` | fahren lokal dorthin, wo die GP-Varianz bzw. die Planungsdichte am größten ist |
| `gpmi1` | wählt schrittweise die Richtung mit dem größten gemeinsamen Informationsgewinn des Gauß-Prozesses |
| `tsp_ucb` | plant eine offene Tour durch zunächst bis zu zwölf Maxima der Planungsdichte und ergänzt bei freiem Streckenbudget weitere Punkte |
| `smc` | klassischer ergodischer Regler (Mathew und Mezić 2011), senkt den ergodischen Fehler Schritt für Schritt |

**Statistik.** In den neuen Hauptversuchen vergleichen wir dieselben Formen und Starts. Beim Active Sensing ist das Messrauschen nach Messindex gepaart. Vor dem Wilcoxon-Test mitteln wir die gepaarten Differenzen je Dichte und korrigieren die p-Werte nach Holm innerhalb der registrierten Familie. Die 95-%-Bootstrap-Intervalle für die Mediane sind einzeln berechnet. Sie und die Tests auf vorzeichenbehaftete Ränge können daher zu unterschiedlichen Aussagen führen. Faktoren unter 1 bedeuten einen kleineren Fehler. Abweichungen für Archive und Stressformen stehen bei den jeweiligen Ergebnissen und im [Forschungsplan](02_research_plan.md).

## 3 RQ1 · Active Sensing

Im Hauptvergleich starten die Verfahren blind am selben zufälligen Punkt und messen in festen Abständen. Verglichen wird bei gleicher gefahrener Strecke. Eine Runde umfasst höchstens fünf Einheiten, der Lawnmower fährt 5,1 bis 6,1. Auf VAL liegen 4 350 Missionen aus E1.1, E1.4, E1.8 und E1.9 vor. Zusätzlich gibt es 100 Missionen mit den Seeds 3 und 4, 1 200 mit Hindernissen (E1.5), 1 500 zur RBF-Längenskala (S2, explorativ), 3 600 zur Strecke je Runde (S1, explorativ), 1 500 zu den ODE-Schritten (S4, explorativ), 1 200 mit Starts aus der wahren Dichte (S6, nicht blind, explorativ) und 900 mit festem κ = 1 (S8, explorativ). CONF25 umfasst 2 100 Missionen aus E1.6, `gpmi1`, E1.6-Sun und E1.9-CONF. Alle Einzelheiten stehen in [Bericht 08](08_rq1_e1_1.md).

### 3.1 Wann ist die Wahrheit rekonstruiert?

![Fehler und Erholung über der Strecke, alle Hauptverfahren](rq1_combined_e19/fig_rq1_combined.png)

VAL, 24 Dichten, drei Seeds, sortiert nach AK (`tsp_ucb` und `smc` [geprüft](reviews/e1_9_result_review_r1.md)):

| Verfahren | AK: erholt | AK: RMDT90 | AK: Runden | RBF: erholt | RBF: RMDT90 | RBF: Runden |
|---|---:|---:|---:|---:|---:|---:|
| `igreedy` | 1,00 | **30,5** | **6,6** | 0,57 | 50,3 | 10,4 |
| `gpmi1` | 0,94 | 31,0 | **6,6** | **1,00** | **32,4** | **7,0** |
| `tsp_ucb` | 0,92 | 31,1 | 6,7 | 0,88 | 38,4 | 8,3 |
| `dit630+S60` | 0,93 | 31,8 | **6,6** | 0,82 | 41,5 | 8,6 |
| `lin+S60` | 0,89 | 36,3 | 7,5 | 0,67 | 48,8 | 9,9 |
| `dit630@0` | 0,86 | 37,4 | 7,8 | 0,67 | 51,6 | 10,5 |
| `old500@0` | 0,85 | 39,9 | 8,2 | 0,73 | 49,9 | 10,3 |
| `smc` | 0,86 | 41,3 | 8,5 | 0,50 | 54,2 | 11,0 |
| `lin+A100` | 0,69 | 45,3 | 9,3 | 0,22 | 57,4 | 11,6 |
| `dit630+A25` | 0,74 | 45,3 | 9,3 | 0,14 | 58,4 | 11,7 |
| Lawnmower | 0,62 | 48,0 | 9,5 | 0,04 | 59,5 | 11,9 |
| Random Walk | 0,44 | 55,7 | 11,4 | 0,08 | 59,7 | 12,0 |

Die Mittelwerte unterschätzen den Abstand schwacher Verfahren, weil nicht erholte Läufe mit dem Grenzwert zählen. `erholt` und `RMDT90` gelten am Streckenhorizont `D = 60`, `Runden` (`RMRT90`) an den beobachteten Rundenenden bis `K = 12` (bei `dit630+S60` mit AK führt eine bei `D = 59,54` endende Mission zu `0,93` bei `D = 60` gegenüber `0,94` bei `K = 12`). AK und RBF haben eigene Referenzen und sind untereinander nicht direkt vergleichbar.

**Auf CONF25** (14 Verfahren) wiederholt sich das Bild. `tsp_ucb` erholt sich bei AK in 97 % der Läufe (RMDT90 31,1, 6,7 Runden), bei RBF in 88 % (39,9 und 8,5). `smc` liegt bei 40,3 und 52,8 ([geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md)). `gpmi1` erholt sich bei RBF in 99 % der Läufe (RMDT90 34,7, 7,5 Runden), bei AK in 92 % (35,7 und 7,5). `dit630+S60` erreicht bei AK RMDT90 32,5 und 6,7 Runden (93 % erholt) sowie bei RBF 41,0 und 8,4 Runden (85 %; `dit630+S20` 33,3 bzw. 41,8). `igreedy` erreicht mit AK RMDT90 34,1 [30,1; 38,3] und 7,2 Runden, `dit630@0` 37,4 und 7,9. Mit RBF liegen `igreedy` (50,2), `old500@0` (50,7) und `dit630@0` (51,5) dicht beisammen. (geprüft)

![Fehler und Erholung auf neuen Formen](e1_9_conf/fig_e1_9_conf.png)

### 3.2 Welches Verfahren ist in welcher Phase am besten?

Die Tabelle nennt das Verfahren mit dem kleinsten medianen Fehler unter 28 Verfahren aus E1.1, E1.4, E1.8 und E1.9. **Fett:** Das Intervall des Abstands zum Zweitplatzierten schließt null aus. (explorativ, [geprüft](reviews/e1_9_result_review_r1.md), Vorgängerstand mit 26 Verfahren [geprüft](reviews/final_report_144_review_r1.md))

| Strecke (etwa Runde) | RBF | AK |
|---|---|---|
| 5 (1) | `dit630+U40`, `dit630+T40` | vor dem ersten AK-Fit nur eingeschränkt auswertbar |
| 10 (2) | **Lawnmower** | **Lawnmower** |
| 15 (3) | **`igreedy`** | `tsp_ucb`, `dit630+S60` |
| 20 (4) | **`gpmi1`** | `dit630+S60`, `tsp_ucb` |
| 30 (6) | **`gpmi1`** | `dit630+S60`, `tsp_ucb` |
| 45 (9) | `tsp_ucb`, `gpmi1` | `tsp_ucb`, `dit630+S60` |
| 60 (12) | `tsp_ucb`, `gpmi1` | `tsp_ucb`, `igreedy` |

`U40` und `T40` bezeichnen 40 TSVEC-Schritte ohne bzw. mit Kopplung. Bei zwei Namen enthält das Intervall der gepaarten Differenz die Null. Auf AK kann bei Strecke 5 noch der erste Modellfit fehlen. Deshalb wird für diesen Zeitpunkt keine Rangfolge interpretiert ([Kontrolle](reviews/ak_refit_control_review_r1.md)).

- **Zu Beginn mit RBF** belegen `igreedy` und `gpmi1` bei Strecke 5 die Plätze 25 und 27. Ein Netz mit kurzer Verfeinerung liegt hier 0,022 vor dem besten Verfahren ohne Netz. Bei Strecke 10 führt der Lawnmower auf beiden Kerneln.
- **Mit RBF ab Strecke 20** führt `gpmi1`; bei 45 und 60 hat `tsp_ucb` zwar den minimal kleineren marginalen Median, im gepaarten Dichtevergleich liegt aber `gpmi1` weiter auf 16 von 24 Dichten vorn (+0,008 [−0,0003; +0,014] bzw. +0,005 [−0,002; +0,017], beide Intervalle enthalten die Null, ein Unterschied ist also nicht gesichert). Das beste gelernte Verfahren (`dit630+S60`) liegt um 0,012 bis 0,016 im Hellinger-Abstand hinter `gpmi1` und gewinnt höchstens auf 4 von 24 Dichten. Auf CONF25 führt `gpmi1` bei RBF unter 14 Verfahren schon ab Strecke 15. Bei 60 enthält das 95-%-Intervall der gepaarten Differenz zu `tsp_ucb` die Null (unkorrigiertes p = 0,048).
- **Mit AK auf VAL** liegen die gepaarten Medianunterschiede zwischen `dit630+S60` und `tsp_ucb` bei Strecke 15, 20, 30 und 45 jeweils unter 0,005 im Betrag. Alle vier Intervalle enthalten die Null. Bei Strecke 60 ist der Hellinger-Fehler von `tsp_ucb` um 0,010 [0,002 bis 0,018] kleiner (74 von 75 Paaren, 24 Dichten). Eine `dit630+S60`-Mission endete bei D = 59,54.
- **Auf CONF25 mit AK** hat `tsp_ucb` bei Strecke 30, 45 und 60 den kleinsten Fehler, bei 45 ohne gesicherten Abstand zu `dit630+S60`. Früh, bei Strecke 10, liegt `dit630+S60` vor der Tour (0,020 bei RBF, 0,021 bei AK, dort Intervall mit null). (explorativ, [geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md))

Die Intervalle berücksichtigen nicht, dass die Besten auf denselben Daten ausgewählt wurden. Bei AK darf die Zeile `D = 5` wegen fehlender bzw. sehr früher Erst-Fits (insbesondere `lawn`, Abweichung im Median 8,6 %) nicht als Rangfolge interpretiert werden (Abschnitt 8, Punkt 11).

### 3.3 Registrierte Vergleiche

| Vergleich | VAL | CONF25 |
|---|---|---|
| `dit630+A25` gegen `igreedy`, RMDT90 | +6,83 (RBF), +10,17 (AK), beide signifikant | **bestätigt**: +3,67 und +10,33 (p_Holm ≤ 0,00021) |
| `dit630+A25` gegen `lin+A100` | kein Unterschied nachweisbar | kein Unterschied nachweisbar |
| `dit630+A25` gegen Lawnmower, AK | nicht signifikant, auch nicht mit fünf Seeds (−1,2 [−3,2; +0,3]) | −4,67, signifikant. Damit nicht über beide Formsätze gesichert |
| `dit630@0` und `old500@0` gegen `+A25` | zuerst hier gefunden | **bestätigt**, 4 von 4 Tests, −3,33 bis −10,67 (p_Holm ≤ 0,00035) |
| rohe Netze gegen `lin+A100`, Lawnmower, `igreedy` | explorativ | **9 von 12 bestätigt**, kein Widerspruch |
| `gpmi1` gegen `igreedy`, `dit630@0`, `dit630+A25` | RBF: RMDT90 −19,0, −19,3, −26,3 (alle p_Holm = 0,00011). AK: vor beiden `dit630`-Armen, gegen `igreedy` +0,17 (p_Holm = 0,78) | RBF **bestätigt**: −18,3, −18,3, −24,0 (alle p_Holm = 0,00004). AK: nur gegen `dit630+A25` bestätigt (−10,7), gegen `dit630@0` nicht (−2,7, p_Holm = 0,34) |
| `smc` gegen `dit630@0`, `lin+A100`, `igreedy` ([geprüft](reviews/e1_9_result_review_r1.md)) | 11 von 12 Tests signifikant: schlechter als `dit630@0` und `igreedy`, besser als `lin+A100` (bei AK nur in RMDT90) | **10 von 12 bestätigt**, gleiche Rangfolge. Gegen `dit630@0` bei RBF ist RMDT90 nicht prüfbar (VAL-Median null) ([geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md)) |
| `tsp_ucb` gegen `dit630@0`, `igreedy`, `gpmi1`, RMDT90 | explorativ: RBF −14,6, −10,8, +3,8. AK −6,3, −1,2, −3,0 | RBF **alle drei bestätigt**: −12,7, −11,3, +5,3 (p_Holm ≤ 0,0021). AK gegen `dit630@0` **bestätigt**: −7,3 (p_Holm = 0,0021). Gegen `igreedy` (−4,7) und `gpmi1` (−3,0) nur auf CONF25 signifikant (p_Holm = 0,021) ([geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md)) |
| `tsp_ucb` gegen `dit630+S60`, RMDT90 | explorativ: −2,8 (RBF), −1,0 (AK) | nicht bestätigt: −0,3 und −2,0 (p_Holm = 0,31) ([geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md)) |

Zu den neun bestätigten Vergleichen gehören beide Netze gegen den Lawnmower auf beiden Kerneln, beide gegen `lin+A100` bei RBF, `dit630@0` gegen `lin+A100` bei AK und der Vorsprung von `igreedy` vor beiden Netzen bei AK (+3,67). Bei RBF ist gegen `igreedy` kein Unterschied nachweisbar. (alles geprüft)

Beim mittleren Fehler über die ganze Strecke (H_mean) ist der Vorsprung von `gpmi1` bei RBF ebenfalls in allen drei Vergleichen bestätigt. Bei AK liegt dort auf CONF25 `igreedy` vor `gpmi1` (+0,006, p_Holm = 0,028), auf VAL war das nicht signifikant. (geprüft, [08 §18.5](08_rq1_e1_1.md))

### 3.4 Kommt der Nutzen vom Netz oder von der Verfeinerung?

Vom Netz, solange nicht verfeinert wird. (E1.4, 3 000 VAL-Missionen: 1 650 neue und 1 350 aus E1.1, geprüft)

- **Ohne Verfeinerung** spart der gelernte Start gegenüber Strahlen im Median 4,4 bis 16,5 Einheiten bis zur Erholung. **Nach 100 Adam-Schritten** ist davon nichts mehr nachweisbar. Alle sechs registrierten Tests dieser Wechselwirkung sind signifikant (p_Holm < 0,0003).
- **Adam und TSVEC verschlechtern** die Rekonstruktion der rohen Netzpfade.
- **Sun FM-Stein verbessert sie.** `dit630+S60` liegt vor `dit630@0` (−10,33 RBF, −4,67 AK) und vor Strahlen mit demselben Löser (−6,67 und −3,42). Bei RBF schlägt es auch `igreedy` (−8,83), bei AK ist kein Unterschied nachweisbar. (VAL, explorativ)
- **Auf CONF25 wiederholt sich das.** Alle sieben registrierten Vergleiche der Erholungsstrecke sind signifikant (p_Holm ≤ 0,006), darunter gegen `dit630@0` (−10,3 und −4,7) und gegen Strahlen mit Sun (−7,7 und −4,3). Auch 20 Schritte schlagen `dit630@0` und sparen gegenüber 60 Schritten 56 bis 59 % der Planungszeit. Bei `E_truth` sind nur die beiden RBF-Tests bestätigt: Bei AK endete eine Mission bei Strecke 58,9, dafür setzt die Regel p = 1. Das Gesamturteil „Durchbruch bestätigt“ gilt deshalb formal nicht. (registriert, [geprüft](reviews/e1_6_sun_result_review_r1.md), [08 §21](08_rq1_e1_1.md))
- **Gegen `gpmi1` auf CONF25** erholt sich `dit630+S60` bei RBF später (+5,3 [3,0; 9,0]), bei AK ist kein Unterschied gesichert (−2,7 [−6,0; +1,0]). (nachträglich, explorativ)
- **Mögliche Erklärung:** Nach Adam misst die Bahn seltener in unsicheren Gebieten und fährt öfter über bereits vermessene (1,9 bis 4,7 Prozentpunkte mehr). Das passt in allen zehn untersuchten Kombinationen, ist aber nicht durch einen Eingriff bewiesen.
- **Nach zwölf Runden** ist der Hellinger-Fehler auf CONF25 bei beiden rohen Netzen und beiden Kerneln kleiner als mit A25 (p_Holm < 0,0021). Bei AK fahren sie dabei 2,08 bzw. 2,81 Einheiten weniger. Gleiche Rundenzahl bedeutet also weiterhin unterschiedlich viele Neuplanungen je Strecke.
- **Häufigeres Neuplanen erklärt den Vorsprung bei RBF nicht.** Bis Strecke 45 haben dort auf CONF25 alle 75 Paare je Netz gleich oft geplant. Der Hellinger-Fehler der rohen Netze ist bei gleicher Strecke trotzdem um 0,028 (`dit630`) und 0,031 (`old500`) kleiner. Bei AK sind nur 60 bzw. 48 von 75 Paaren so vergleichbar, dort beträgt der Vorsprung 0,012 und 0,021. Ein Teilbeitrag der Planungsfrequenz bleibt bei AK möglich. (explorativ, [08 §9.3](08_rq1_e1_1.md))
- **Mit kürzeren Runden gilt das für `dit630` auch bei AK.** Bei 3,0 statt 5,0 Einheiten je Runde planen auf VAL alle 75 Paare bis Strecke 45 gleich oft. Das rohe Netz hat dort trotzdem den kleineren Fehler H(45) (−0,010 [−0,015; −0,008]) und erholt sich über alle Paare 5,1 Einheiten früher (RMDT90; bis D = 60 planen 73 von 75 Paaren gleich oft). Für das Hauptbudget von 5,0 folgt daraus nur, dass häufigeres Planen nicht nötig ist, um den Vorsprung zu erhalten. (S1, explorativ, [geprüft](reviews/e1_s1_and_interim_report_review_r1.md), [08 §22.4](08_rq1_e1_1.md))

### 3.5 Informationsgewinn

![Informationsgewinn je Runde](runs/e1_1_main_val/analysis/stats/info_gain.png)

Getrennt gemessen wurden der gemeinsame Informationsgewinn des Gauß-Prozesses, die verbleibende Varianz, die Änderung des Beliefs von Runde zu Runde (KL) und der Fehler zur Wahrheit. (geprüft, explorativ)

| Rangkorrelation über 14 Verfahren mit kleinem Fehler nach Runde 12 | RBF | AK |
|---|---|---|
| kleine Restvarianz | 0,91 [0,88; 0,92] | 0,82 [0,75; 0,86] |
| großer Informationsgewinn | 0,92 [0,90; 0,94] | 0,57 [0,37; 0,66] |
| große Belief-Änderung (KL) | −0,37 [−0,49; −0,08] | −0,10 [−0,18; 0,10] |

- **Die KL-Änderung des Beliefs taugt nicht als Gütemaß.** Sie ist beim Random Walk am größten, und der gehört zu den schlechtesten Verfahren. Das gilt auch auf CONF25.
- **Varianz und Informationsgewinn** ordnen die Verfahren bei RBF fast wie der Fehler. Bei AK ist der Zusammenhang schwächer, weil jede Mission ihren Kernel selbst anpasst (ohne `selfsup` und Random Walk fällt der Gesamt-Informationsgewinn dort auf `0,21 [−0,06; 0,36]`, kein klarer Zusammenhang).
- **Je Meter:** In Runde 1 liegen fast alle gleichauf (AK um 22, RBF um 33 Nats). In Runde 3 führt unter den Verfahren aus E1.1 `igreedy`. In Runde 10 gewinnen die rohen Netze bei AK mehr als `igreedy` (`old500@0` 5,5 gegen 3,9). Im Median über einzelne Runden erreicht `gpmi1` bei RBF auf VAL 5,20 Nats je Meter (`igreedy` 4,17); über die ganze Mission (Gesamtgewinn durch Gesamtstrecke) sind es 10,58 gegen 9,42 Nats je Meter (CONF25: 10,58 gegen 9,38).
- **Planungszeit je Runde** (ohne CPU-Konkurrenz; in E1.1 entfallen dadurch 35–37/75 RBF- bzw. 6–10/75 AK-Missionen, auf CONF25 keine in E1.6/E1.8/E1.6-Sun, aber 124/300 in E1.9-CONF). Auf VAL liegen die Zeiten für `gpmi1` bei 0,16 s (RBF) und 0,31 s (AK), `smc` unter 0,1 s, `igreedy` 0,25 s, `tsp_ucb` 0,29 s, `dit630@0` 0,40 und 0,52 s, U-Nets rund 1 s, `dit630+S60` 2,5 und 2,4 s. Auf CONF25 braucht `tsp_ucb` 0,35 s, `dit630+S60` rund 3 s (Median der Missionsmediane, deskriptiv).

### 3.6 Ergodik und Rekonstruktion sind verschiedene Ziele

Median von E_truth bei Strecke 60 (geprüft):

| Verfahren | VAL RBF | VAL AK | CONF25 RBF | CONF25 AK |
|---|---:|---:|---:|---:|
| `old500@0` | **7,5** | **3,0** | 8,9 | **2,9** |
| `dit630@0` | 10,4 | 4,2 | 10,5 | 4,7 |
| `lin+A100` | 8,2 | 4,4 | 8,2 | 4,7 |
| `dit630+A25` | 10,0 | 4,6 | 10,9 | 4,9 |
| `dit630+S60` | 7,8 | 3,65 | 8,8 | 3,2 |
| `igreedy` | 23,3 | 11,9 | 25,7 | 11,0 |
| `tsp_ucb` | 7,9 | 4,0 | **7,8**¹ | 3,0¹ |
| `smc` | 8,7 | 5,5 | 9,7¹ | 5,9¹ |
| Lawnmower | 14,1 | 14,1 | 15,5 | 15,5 |

¹ Über Seeds geometrisch gemittelt ([geprüft](reviews/e1_9_conf_result_review_r1.md)). Mit dem arithmetischen Seed-Mittel der übrigen CONF25-Zeilen ergeben sich 7,83 und 3,06 für `tsp_ucb` sowie 9,76 und 5,94 für `smc` (RBF und AK). Der niedrigste Tabellenwert je Kernel bleibt derselbe. Bei den übrigen CONF25-Zeilen weichen die beiden Mittelungen um höchstens 2,5 % voneinander ab.

- **`tsp_ucb` schafft beides:** Seine Bahn ist im Median etwa so ergodisch wie die von `dit630@0` (Faktor 0,94 [0,72; 1,05] bei RBF, 0,99 [0,52; 1,72] bei AK), und es rekonstruiert früher. (explorativ, [geprüft](reviews/e1_9_result_review_r1.md), [08 §20](08_rq1_e1_1.md)) Auf CONF25 sind es 0,90 [0,77; 0,98] und 1,06 [0,69; 1,34]. `dit630+S60` fährt dort bei RBF etwas ergodischer als die Tour, rekonstruiert aber auf keinem Kernel nachweisbar besser. (explorativ, [geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md))
- **`gpmi1` zeigt den Unterschied am deutlichsten:** Bei RBF ist seine Bahn nur halb so ergodisch wie die von `dit630@0` (Faktor 2,10 [1,90; 2,42]), rekonstruiert aber 19 Einheiten früher — und reagiert bei festem RBF nicht einmal auf die gemessenen Dichtewerte, sondern plant rein aus Messorten und Kern (bei AK liegt es in `E_truth` dagegen auf Augenhöhe mit `dit630@0`, Faktor 0,98). Auf CONF25 sind die Faktoren fast gleich: 2,16 [1,89; 2,33] bei RBF und 1,00 bei AK.
- **Woran liegt das?** 55 bis 70 % des quadrierten Hellinger-Fehlers entstehen im leeren Hintergrund. Ergodische Bahnen meiden ihn. `dit630@0` ist bei RBF auf dem Ziel selbst besser als `igreedy`, verliert aber im Hintergrund, den es lückenhafter vermisst. (explorativ, [08 §17](08_rq1_e1_1.md))

- **Auch die ODE-Schritte trennen beide Ziele:** Mit 4 statt 16 Schritten ist der Fehler der rohen Netzbahn gegenüber dem Planungsziel in Runde 1 das 3,75-Fache (`dit630`) und 2,09-Fache (`old500`). Die Erholung wird dadurch nicht schlechter, sondern tendenziell besser (RMDT90 −1,3 bis −4,3, keine Verschiebung nach Holm signifikant). Die vier Kernaussagen aus E1.1 behalten mit 4 und 32 Schritten ihre Richtung, und `tsp_ucb` und `gpmi1` bleiben bei der Erholung vor den rohen Netzen. (S4, VAL, explorativ, [geprüft](reviews/e1_s4_result_review_r1.md), [08 §23](08_rq1_e1_1.md))

**Folge:** Soll die Verteilung abgefahren werden, sind die Netze stark, einfache Touren aber auch. Soll sie rekonstruiert werden, hilft bei RBF ein Kriterium für Unsicherheit mehr.

### 3.7 Mit Hindernissen

Bei sechs Kreishindernissen (E1.5, 1 200 VAL-Missionen, geprüft) ist keiner der zehn registrierten Vergleiche signifikant. Keine Mission kollidiert. Explorativ liegen beide rohen Netze bei RBF vor allen drei Baselines (p_Holm ≤ 0,012). Bei AK ist zwischen `dit630@0` und `igreedy` kein Unterschied nachweisbar. `igreedy` weicht Hindernissen hier nur einfach aus. Der Befund gilt für diese Umsetzung und ein Layout.

**Wie robust ist der RBF-Vorsprung?** Auf VAL erholt sich `gpmi1` auch bei halbierter und verdoppelter Längenskala vor `igreedy`, `dit630@0` und `dit630+A25`. Gegen das rohe DiT spart es bei ℓ = 0,04 im Median 11,33 und bei ℓ = 0,16 10,33 Streckeneinheiten (beide p_Holm < 0,001). Zwischen Kerneln verschiebt sich die Erholungsschwelle. Bei ℓ = 0,16 erreicht `gpmi1` diese im Mittel nach 19,1 Einheiten, die feste Vergleichsschwelle von ℓ = 0,08 erst nach 44,5. Der mediane Endfehler steigt von 0,186 auf 0,227. Die niedrigere relative Erholungsstrecke belegt daher keine bessere Rekonstruktion. Beim Endfehler H(60) liegt `gpmi1` in allen vier Einstellungen vor den drei Gegnern, bei ℓ = 0,16 aber nur noch um 0,012 bis 0,036 statt 0,027 bis 0,057. Der Vorsprung des rohen DiT vor `lin+A100` ist bei ℓ = 0,04 nicht mehr zu sehen ([08 §18.6](08_rq1_e1_1.md), explorativ, [geprüft](reviews/e1_s2_result_review_r1.md)).

### 3.8 Wie sicher ist das?

| Aussage | Sicherheit | Grund |
|---|---|---|
| `igreedy` schlägt `dit630+A25` | **hoch** | registriert, beide Kernel, auf CONF25 bestätigt |
| rohe Netze schlagen `+A25` | **hoch** | 4 von 4 Tests auf CONF25 bestätigt |
| Ergodik und Rekonstruktion fallen auseinander | **hoch** | auf beiden Formsätzen, durch `gpmi1` zusätzlich gestützt |
| rohe Netze schlagen Lawnmower, meist auch `lin+A100` | mittel bis hoch bei ℓ = 0,08 | 9 von 12 Tests auf CONF25 bestätigt. Gegen `lin+A100` hängt es an der Längenskala: bei ℓ = 0,04 kein Vorsprung von `dit630@0` (VAL, explorativ) |
| `gpmi1` gewinnt bei RBF gegen `igreedy` und DiT roh sowie mit A25 | **hoch** bei ℓ = 0,08 | 6 von 6 registrierten Tests auf VAL und auf CONF25 bestätigt und geprüft, bei RMDT90 auf 25 von 25 neuen Formen besser. Bei ℓ = 0,04 und 0,16 bleibt der Vorsprung auf VAL bestehen (explorativ, [geprüft](reviews/e1_s2_result_review_r1.md)) |
| `gpmi1` gewinnt bei AK gegen `dit630@0` | gering | auf VAL signifikant, auf CONF25 nicht bestätigt |
| `tsp_ucb` rekonstruiert früher als `dit630@0` | **hoch** | registriert auf CONF25 bestätigt und [geprüft](reviews/e1_9_conf_result_review_r1.md), beide Kernel, je 21 von 25 neuen Formen besser, ähnlich groß wie auf VAL ([geprüft](reviews/e1_9_result_review_r1.md)). Die Einstellungen der Tour wurden nicht variiert |
| `tsp_ucb` gegen `dit630+S60` bei der Erholung | mittel | auf CONF25 kein Unterschied nachweisbar, aber keine Gleichwertigkeit gezeigt |
| `tsp_ucb` schlägt bei AK auch `igreedy` und `gpmi1` | gering bis mittel | bei RMDT90 nur auf CONF25 signifikant, bei H_mean bestätigt |
| `smc` ist kein stärkerer Gegner als `dit630@0` | mittel bis hoch | registriert, 3 von 4 Vergleichen mit `dit630@0` auf CONF25 bestätigt, der vierte ist nicht prüfbar |
| kein Vorteil von `dit630+A25` gegen `lin+A100` | mittel | auf beiden Formsätzen kein Nachweis, aber keine Gleichwertigkeit gezeigt |
| `dit630+S60` erholt sich früher als `dit630@0` | **hoch** (Erholungsstrecke), Gesamturteil formal verfehlt | auf VAL und CONF25 gleich groß, auf 23 von 25 neuen Formen besser, [geprüft](reviews/e1_6_sun_result_review_r1.md) (7/7 RMDT90-Tests signifikant; Gesamturteil nur wegen 1 Kurzfenster-Mission bei AK `E_truth` verfehlt) |
| Die Aussagen zu Netzen, `igreedy`, `lin+A100` und Lawnmower hängen nicht an 5 Einheiten je Runde | mittel | vier Vergleiche, zwei Kernel, zwei Maße: bei 3,0, 4,0 und 6,1 in allen 48 Fällen dieselbe Richtung, 46 mit p < 0,05 ohne Korrektur. Nur VAL, ohne `gpmi1`, `tsp_ucb`, `smc` und Sun, explorativ [geprüft](reviews/e1_s1_and_interim_report_review_r1.md) ([08 §22](08_rq1_e1_1.md)) |
| Dieselben Aussagen hängen nicht an der Startregel | mittel | mit Starts aus der wahren Dichte in allen 16 Fällen dieselbe Richtung, p < 0,001 ohne Korrektur. Der informierte Start hilft nur auf den ersten Einheiten, am deutlichsten `igreedy`. Nur VAL, nicht blind, ohne `gpmi1`, `tsp_ucb`, `smc` und Sun, explorativ [geprüft](reviews/e1_s6_result_review_r1.md) ([08 §24](08_rq1_e1_1.md)) |
| Dieselben Aussagen hängen nicht am κ-Zeitplan | mittel | mit festem κ = 1 in allen 16 Fällen dieselbe Richtung, p ≤ 0,0021 ohne Korrektur. Bei RBF endet `+A25` von `dit630` und `old500` mit κ = 1 bei einem höheren Fehler (H(60) +0,014, nach Holm gesichert). Nur VAL, nur zwei Einstellungen, ohne Sun, `smc` und `tsp_ucb` mit κ = 1, explorativ [geprüft](reviews/e1_s8_result_review_r1.md) ([08 §25](08_rq1_e1_1.md)) |
| Rangfolge je Phase | gering bis mittel | beschreibend, nur VAL |
| Verhalten mit Hindernissen | gering bis mittel | ein Layout, registrierte Tests ohne Befund |

## 4 RQ2 · Wert des gelernten Priors

Hier ist das Ziel bekannt, es geht nur um die Bahn. Von 16 Kandidaten zählt der mit dem kleinsten E_arclen, sofern nicht anders angegeben. Einzelheiten in [Bericht 10](10_rq2_prior.md) und [Bericht 09](09_e2_7.md).

### 4.1 Wie gut ist die Bahn ohne Optimierung?

Fehlerfaktoren einer einzelnen Bahn für E_arclen, unter 1 ist das Netz besser. (geprüft)

| Netz | gegen Strahl, VAL / CONF25 | gegen `tsp_fill`, VAL | gegen `tsp_fill`, CONF25 |
|---|---|---|---|
| dit630 | 0,08 / 0,07 | 0,78 [0,61; 1,29] | 1,22 [0,77; 1,98] |
| unet630 | 0,09 / 0,07 | 1,09 [0,72; 1,32] | 1,37 [0,93; 1,83], p_Holm = 0,044 |
| old500 | 0,16 / 0,18 | **1,69** [1,02; 2,70] | **2,34** [2,13; 3,24] |

Trotz des großen Vorsprungs vor Strahlen liegt der Fehler von dit630 noch beim rund 45-Fachen von R*. Die Verfeinerung bleibt nötig, wenn die Bahn gut sein soll.

### 4.2 Konvergiert der Löser schneller?

**Eine kürzere Zeit bis zur Zielqualität ist nicht gesichert.** Bei gleicher Schrittzahl deuten die frühen Fehlerwerte auf einen Vorteil von `dit630` gegenüber `tsp_fill` hin. Die Tabelle zeigt gepaarte Faktoren für den jeweils besten von 16 Adam-Kandidaten (geprüft, explorativ, p unkorrigiert).

| Schritte | VAL, E_arclen | CONF25, E_arclen | CONF25, E_param |
|---:|---|---|---|
| 25 | 0,68 [0,52; 0,77] | 0,71 [0,58; 0,99], p = 0,055 | 0,73 [0,60; 0,86], p = 0,0115 |
| 100 | 0,73 [0,62; 0,87] | 0,76 [0,65; 1,01], p = 0,063 | 0,70 [0,56; 0,90], p = 0,001 |
| 1 000 | 0,86 [0,68; 0,96] | 1,02 [0,88; 1,13], p = 0,79 | 0,86 [0,66; 1,13], p = 0,15 |

![Fehler über Schritte und Rechenzeit](section7a_seed_rq2_figures/fig_rq2_anytime_and_time.png)

- **Schritte bis 1,5 × R\*.** Mit Adam erreichen auf CONF25 30 von 75 `dit630`-Läufen und kein Strahlenlauf diese Schwelle. Von den 30 Treffern liegen 21 erst am letzten Messpunkt bei 1 000 Schritten. Diese Treffer und ein Ausbleiben bis zum Ende zählen in der begrenzten Schrittzahl gleich. Der Median der Differenz ist in allen neun registrierten Vergleichen null. Der Endpunkt unterscheidet die Verfahren hier kaum.
- **Den besten bekannten Fehler** findet nach 3 000 Schritten am häufigsten ein Start von dit630: in rund 60 % der Fälle bei E_arclen, obwohl nur 25 % der Neustarts von dort kamen.
- **TSVEC:** Der Nutzen hängt an der Kopplung der 16 Kandidaten. Gekoppelt (β = 100) ist dit630 nach 100 Schritten schlechter als `tsp_fill` (2,31 [1,80; 2,54]), ungekoppelt besser (0,73 [0,63; 0,87]). Gegen den ungekoppelt stärksten konventionellen Start (Strahlen) bleibt bei `E_arclen` aber nur nach 25 Schritten ein Vorteil (`old500` 0,45), nach 100 Schritten ist keiner mehr gesichert. (CONF25, explorativ)
- **Verhindert der Prior Fehlschläge?** Nicht nachgewiesen (p_Holm = 1).

### 4.3 Lohnt es sich nach Rechenzeit?

Gemessen auf zehn VAL-Formen, beschreibend. (geprüft)

| Vergleich | Zeit | E_arclen-Faktor |
|---|---|---|
| dit630 gegen `tsp_fill`, je 100 Adam-Schritte | 0,69 gegen 0,68 s | 0,67 [0,44; 1,09], besser auf 7 von 10 |
| dit630 mit 100 gegen Strahlen mit 500 Adam-Schritten | 0,69 gegen 1,42 s | 0,77 [0,47; 1,20], besser auf 6 von 10 |
| dit630 mit 25 gegen `tsp_fill` mit 100 Sun-Schritten | 1,20 gegen 3,70 s | 0,56, besser auf 10 von 10 |

**Einschränkung vom 02.01.2027 ([unabhängig geprüft](reviews/test_plan_14b_review_r1.md)):** `tsp_fill` war hier unnötig langsam. Mit einem schnelleren Tourverfahren (2-opt) braucht es vor der Optimierung geschätzt 0,04 statt 0,27 s. Bei gleichem geschätztem Zeitbudget ist mit Adam dann kein Vorteil des Netzes bei E_arclen mehr gesichert. Außerdem sind die 16 Kandidaten von `tsp_fill` fast gleiche Kopien. Gegen 16 verschiedene Touren (`tours16`) schrumpft der Vorteil auf VAL auf rund 10 % und ist nicht gesichert, und der Hindernis-Vorteil (`F-OBS`) ist bei gleicher Schrittzahl gegen `tours16` nicht mehr belegt (Zulässigkeit `96 %` bei `tours16` vs. `90 %` bei `dit630`, Win `0,0 [−0,5; +0,25]`). Auf den 126 Stressformen hält der Vorteil von `dit630` dagegen auch gegen `tours16` stand (`0,804 [0,683; 0,879]` nach 25 und `0,827 [0,748; 0,907]` nach 100 Schritten, getragen von weit getrennten, unbalancierten und dünnen Zielen; Ringe verlieren weiter; [14b](14b_test_plan.md)).

Sechzehn Bahnen kosten bei dit630 0,36 s, bei den U-Nets 0,83 bis 0,84 s. **Je langsamer der Löser, desto eher rechnet sich das Netz.** Bei Adam ist eine Zeitersparnis bei gleicher Qualität nicht belegt, bei Sun ist der Vorsprung deutlich.

### 4.4 Bleibt die Bahn glatt?

| dit630, eine Bahn, nach der Verfeinerung | Ruck bei gleicher Fahrdauer | Ruck bei gleicher Geschwindigkeit |
|---|---|---|
| 25 Schritte Adam | rund +7 % | 0,97, kein Verlust erkennbar |
| 1 000 Schritte Adam | 2,0- bis 2,2-fach | 1,20- bis 1,37-fach |
| 1 000 Schritte TSVEC | 2,2- bis 2,3-fach | 1,26- bis 1,34-fach |
| 600 Schritte Sun | 1,8- bis 1,9-fach | 1,39- bis 1,40-fach |

Die registrierten Tests für die mittlere Spalte bei voller Verfeinerung sind auf beiden Formsätzen signifikant (alle p_Holm < 10⁻⁶). Der Unterschied zwischen den Spalten kommt von der längeren Bahn. (geprüft, rechte Spalte explorativ)

### 4.5 Wo hilft der Prior, wo nicht?

| Situation | Befund |
|---|---|
| **fremde Formen** (126 Stressformen, E2.3) | Mit 16 Kandidaten und 100 Adam-Schritten liegt `dit630` in 31 von 42 Einheiten vor `tsp_fill` (0,887 [0,752 bis 0,967], p_Holm = 0,033). Über die sieben Formfamilien gerechnet reicht das Intervall von 0,737 bis 1,017. |
| **große hohle Ringe** | klarer Ausfall: 7,6-facher Fehler gegen `tsp_fill`. Die Netze schneiden quer durch die leere Mitte. |
| **weit entfernte Teile, ungleiche Gewichte** | klare Siege auf je 6 von 6 Formen (Faktor 0,59 und 0,73) |
| **kleine entfernte Nebenspitze** | dit630 verfehlt sie bei 10 % Masse in 0 von 36 Fällen, `tsp_fill` in 35 von 36. `tsp_fill` hat trotzdem den kleineren mittleren Fehler. |
| **Hindernisse** (vier Layouts, E2.3) | Roh sind 98 bis 100 % der Netzbahnen unzulässig, und nach bloßer S2-Reparatur ohne Adam schlägt kein Netz `tsp_fill` (`old500` signifikant schlechter, p_Holm = 0,013). Nach Reparatur und 100 Adam-Schritten schlagen unet630 (96 % zulässig, p_Holm = 0,017) und dit630 (90 %, p_Holm = 0,021) `tsp_fill` (79 %) im kombinierten Score aus Zulässigkeit und Energie (die bedingten Energiefaktor-KIs schließen 1 ein). Gegen 16 verschiedene Touren (96 % zulässig) ist für dit630 kein Vorteil belegt ([14b §2](14b_test_plan.md)). |
| **Hindernisse mit gekoppeltem TSVEC** | zerstört die Zulässigkeit (50 bis 63 %). Nicht verwenden. |
| **viele Schritte (1 000)** | Auf neuen Formen ist gegen `tsp_fill` kein Unterschied nachweisbar. |

### 4.6 Einstellungen und neue Varianten

- **ODE-Schritte (E2.6, geprüft):** Erlaubt waren 10 % mehr Fehler als mit 100 Schritten. Dass 16 Schritte das einhalten, ist nur für unet630 gezeigt (1,03 [1,00; 1,09]), für dit630 (1,08 [1,02; 1,11]) und old500 (1,16 [1,05; 1,21]) nicht. 32 Schritte liegen bei allen nahe an 100, 4 bis 8 sind für die Bahnqualität klar zu wenig. Für die Rekonstruktion in RQ1 gilt das nicht (Abschnitt 3.6).
- **Zeit dazu (geprüft, explorativ, zehn Formen):** Für 16 Bahnen mit 25 Adam-Schritten braucht dit630 0,41 s mit 16, 0,74 s mit 32 und 2,17 s mit 100 Schritten. Die U-Nets brauchen schon mit 16 Schritten 0,84 bis 0,85 s und sind dabei schlechter (dit630 gegen unet630: 0,83 [0,73; 0,89]).
- **Kandidatenzahl:** Mehr hilft bis 64 weiter. 16 Kandidaten haben noch 7 bis 19 % mehr Fehler als 64.
- **Partikelzahl (E2.8, nur VAL, ein Seed, explorativ, geprüft):** Unter 128 Partikeln werden alle vier Netze deutlich schlechter (mit 64 um 20 bis 54 %). Mehr als 256 bringen nur den U-Nets einen gesicherten Gewinn, nach 25 Adam-Schritten 5 bis 9 % bei 1,6- bis 2,6-facher Erzeugungszeit. 256 ist ein vertretbarer Kompromiss, kein nachgewiesenes Optimum.
- **V1, bester von 16 statt länger verfeinern, nicht angenommen.** Der Rohfehler sinkt auf das 0,49- bis 0,56-Fache. Am aufgerundeten Messpunkt gewinnt die längere Verfeinerung einer Bahn nach E_arclen, verbraucht dabei aber 3,5 bis 36 % mehr Zeit. Beim Abrunden bleibt die Richtung für beide U-Nets mit dem ursprünglichen Sampler bestehen. Für `dit630` ist der Vergleich bei exakt gleicher Zeit offen. E_param fällt bei denselben Bahnen eher zugunsten des Pools aus ([Bericht 11](11_w6_varianten.md)).
- **V2, schnellere Inferenz: angenommen.** Die Erzeugungszeit sinkt auf 0,29 (U-Nets) bzw. 0,56 (dit630). In zusätzliche Adam-Schritte gesteckt (CONF25-Schrittbudgets `K = 200`/`75` aus VAL-Zeitinterpolation abgeleitet, keine direkte Zeitmessung auf CONF25), halbiert das den Fehler annähernd oder besser (0,19 bis 0,58, auf 25 von 25 CONF25-Formen). Äquivalenz bei festem `K = 25` (`V2a`) ist auf CONF25 nicht belegt (`CFG = 2` hilft auf GMMs, wird unter `V2b` überkompensiert); bei unet630 wird E_param unter `V2b` schlechter (1,15).
- **V3, Lenkung durch den Belief:** nicht angenommen, 0 von 8 Fällen. Die Verbesserung bleibt unter 6 %, gefordert waren 10 %.
- **Adaptiver Abbruch:** spart bei Adam zu wenig. Alle Varianten in [Bericht 11](11_w6_varianten.md).

### 4.7 Wie sicher ist das?

| Aussage | Sicherheit | Grund |
|---|---|---|
| Netzbahnen sind roh viel besser als Strahlen | **hoch** | im Median mehr als fünfmal kleinerer Fehler auf beiden Formsätzen, dit630 auch auf allen 42 Stress-Einheiten besser |
| roh kein Vorteil gegen `tsp_fill` | mittel bis hoch | registriert, zwei Formsätze. Für old500 ist der Nachteil gesichert |
| Vorteil bei 25 bis 100 Adam-Schritten | mittel | drei Formsätze in gleicher Richtung, die CONF25-Tests sind explorativ und bei E_arclen knapp nicht signifikant |
| lange Verfeinerung erhöht den Ruck | **hoch** | registriert, drei Löser, beide Formsätze |
| Vorteil auf fremden Formen und mit Hindernissen (E2.3) | mittel | Das Intervall über die sieben Stressfamilien enthält 1. Hohlringe sind ein Ausfallmuster. Bei Hindernissen gilt der Vorteil für den kombinierten Score nach Reparatur und Adam auf VAL. |
| Vorteil nach Rechenzeit | gering (Adam), mittel (Sun) | zehn VAL-Formen, ein Rechner (bei Sun großer Effekt auf 10 von 10 Formen) |

### 4.8 Gleiche Rechenzeit auf neuen Formen (Teil B)

60 neue Formen, `dit630` mit schneller Inferenz, jeweils der beste von 16 Kandidaten nach `E_arclen`. Die Zeit ist auf zwölf Formen kontrolliert. Registriert, nach Korrektur [unabhängig geprüft](reviews/part_b_result_review_r1.md) (`#185`). Alle Tests, Abbildungen und Befehle stehen in [Bericht 14](14_prior_advantages.md).

| Gruppe (je 20 Formen), Adam, rund 0,41 s | gegen 16 verschiedene Touren | gegen eine schnelle Tour |
|---|---|---|
| Standardformen | 1,10 [0,80; 1,34] | 0,92 [0,75; 1,03] |
| schwierige Ziele | **0,76 [0,71; 0,87]**, p_Holm = 0,022 | 0,88 [0,72; 1,10] |
| hohle Ringe | 0,62 [0,54; 0,99], p_Holm = 0,49 | 0,85 [0,73; 1,46] |

- **Sun FM-Stein:** Der registrierte Test über alle Formen ist nicht bestanden (0,82 und 0,88). Auf schwierigen Zielen liegt der Faktor bei 0,35 bis 0,62. (explorativ)
- **Gemischter Pool:** Eine Tour und 15 Netzbahnen schlagen 16 Touren auf Ringen (0,63, p_Holm = 0,00002), das Netz allein aber nicht.
- **Kosten:** Die Netzbahnen sind im Median 15 bis 18 % länger. Beim Durchsatz für viele Ziele gibt es keinen Vorteil.
- **Zu Abschnitt 4.5:** Alle dortigen Vorteile gegen `tsp_fill` gelten gegenüber 16 Kopien einer Tour. Für die Stressformen hält der Vorteil auch gegen 16 verschiedene Touren, für Hindernisse nicht ([14b §2](14b_test_plan.md)).

## 5 RQ3 · Frühere Aussagen im Test

Quellen in der [Evidenzkarte](01_evidence_map.md), Rechnungen in [Bericht 05](05_rq3_reanalysis.md). Die Urteile C1–C30 sind geprüft. **Wie sicher ist das?** Hoch ist die Sicherheit für die nachgerechneten Archivwerte unter den damaligen Bedingungen. Weniger sicher ist die Übertragung auf neue Starts und Formen. So bleibt bei C1 der Vorteil von `unet630` nach Kürzung auf gleiche Strecke auf 22 von 25 Formen bestehen. Betrachtet man nur die fünf Formfamilien als unabhängig, kann der zweiseitige Vorzeichentest selbst bei fünf gleichgerichteten Ergebnissen nur p = 0,0625 erreichen.

| Nr. | Aussage | Urteil | Warum |
|---|---|---|---|
| C1 | unet630 und dit630 mit 25 Schritten schlagen lintsvec mit 500 auf 30 % kürzeren Bahnen | **abgeschwächt** | Die Bahnen sind 30,5 % bzw. 21,0 % kürzer. Bei gleicher Länge hält der Vorteil nur für unet630 sicher. |
| C2 | unet630 ist das beste Verfahren auf 126 Stressformen | **abgeschwächt** | Im Mittel bestes Netz. Gegen `smc` und `linadam_full` ist kein Vorteil gesichert. |
| C3 | ohne Optimierung 15-mal besser | **abgeschwächt** | Fünf Runden mit Kandidatenauswahl im Archiv s7. Mittlerer Fehler 7,944 bei `lintsvec` ohne Optimierung, 0,517 bei `unet630`, 0,545 bei `dit630` und 1,000 bei `tsp_fill`. |
| C4, C5 | Der Vorsprung von lintsvec ist ein Budget-Artefakt | **abgeschwächt** | Die Strecke spielt mit. Bei gleicher Strecke widersprechen sich zwei Archive. |
| C6 | Netze schlagen bei L = 4 alle Baselines in allen Maßen | **widerlegt** | hält im gepaarten Vergleich nicht |
| C7 | unet630 schlägt old500 klar | **abgeschwächt** | In E1.1 ist kein Unterschied nachweisbar. |
| C8 | old500 ist das beste U-Net | **nicht prüfbar** | Die Auswahl ist nicht mehr nachvollziehbar. old500 bleibt deine gesetzte Referenz. |
| C9 | 16 ODE-Schritte reichen | **bestätigt nur für unet630** | siehe 4.6 |
| C10 | selfsup ist am schnellsten, hat die beste Rohenergie, ignoriert den Start | **teilweise gestützt** | Alle rohen Einzelbahnen von `selfsup` verfehlen den Start. Die nötige Anpassung verändert den Vergleich. |
| C11 | nur dit630 verbessert die Flächenabdeckung durchgehend | **im Archiv bestätigt, allgemein abgeschwächt** | In E1.4 bleibt der Vorsprung nur mit Sun erhalten. |
| C12 | old500 hat schlechteres E_truth als Strahlen | **teilweise gestützt** | je nach Löser und Kernel umgekehrt |
| C13 | selfsup hat das beste E_truth, aber schlechtere Beliefs | **abgeschwächt** | schlechtere Beliefs ja, bestes E_truth nur in 4 von 6 Fällen und nicht gesichert |
| C14 | E_param und E_arclen ordnen Bahnen verschieden | **bestätigt** | Rangkorrelation im Median nur 0,25 |
| C15, C16 | Faktor sechs bei Adam, Gewichtungseffekt bei TSVEC | **bestätigt im jeweiligen Archiv** | Faktor 5,76 gegen Random Walk nach 300 Schritten |
| C17 | unet2 holt dit630 früh ein | **abgeschwächt** | kleiner Nachteil bleibt, nur ein Trainingslauf |
| C18 | Bei gleicher Rechenzeit gewinnt kein Netz gegen lintsvec | **abgeschwächt** | lintsvec fährt 7,6 bis 11,5 m weiter. Bei gleicher Länge gewinnen unet630 und dit630 im E_truth. |
| C19, C20 | Der gelernte Start hilft nur früh und nicht bei diffusen Zielen | **abgeschwächt** | In eigenen Missionen schlagen rohe Netzbahnen die verfeinerten gerade in diffusen Runden. In späten AK-Runden liegt dit630 vor `lin+A100` (unkorrigiert). |
| C21 | Löser hängen stark vom Start ab | **bestätigt** | exakt reproduziert, aber nur acht Ziele |
| C22 | Informierte Starts senken die Schrittzahl | **abgeschwächt** | Die alte Rechnung ließ gescheiterte Läufe weg. Mit ihnen bleibt die Richtung, nach Holm ist sie nicht signifikant. |
| C23, C24 | Sun profitiert von gelernten Starts, Verfeinerung kostet Glattheit | **präzisiert** | Fehler auf 0,44 gesenkt. Der Glattheitsverlust kommt großteils von der Bahnlänge. |
| C25 | iSVGD bringt keinen Gewinn | **kein Vorteil nachweisbar** | p = 0,79 und 0,91, keine Gleichwertigkeit gezeigt |
| C26 | TSVEC driftet, 1 000 Adam-Schritte sind eine gute Referenz | **abgeschwächt** | Drift nur bei gekoppeltem TSVEC mit β = 1. Mehr Schritte finden 6 bis 16 % bessere Werte. |
| C27 | Gelernte Starts helfen bei Hindernissen | **präzisiert** | nur mit Reparatur und Adam, siehe 4.5 |
| C28 | lintsvec liegt in allen Szenarien vorn | **abgeschwächt** | hängt von Strecke und Szenario ab |
| C29 | gpgoal hat das beste E_truth und die schlechteste Rekonstruktion | **bestätigt mit Präzisierung** | Rang 1 bzw. 13 bis 15 von 15. Über nur sieben Formfamilien nicht signifikant. |
| C30 | 3D eben: kein Netz signifikant besser | **auf freier Ebene bestätigt** | Mit Hindernissen und RBF liegen mehrere Netze beim Hellinger-Abstand vor lintsvec. |
| C31 | λ₀-Warmstart bringt nichts | **nicht geprüft** | außerhalb des Auftrags |

## 6 Architekturstudie (W8) · Vorauswahl fertig, Volltraining läuft (Stand 02.01.)

Die Vorauswahl auf VAL umfasst neun Grundarchitekturen und 14 Varianten des kleinen U-Nets BB2, jeweils mit einem Seed und einem Neuntel des vollen Trainingsbudgets. **Für Q erfolgt die Auswahl vor der Verfeinerung.** Von 16 Bahnen wird nur die mit dem kleinsten E_arclen für 200 Adam-Schritte weiteroptimiert. Je Form wird der resultierende Fehler über drei späte Trainingsstände geometrisch gemittelt. Die beiden identischen VAL-Dichten gehen gemeinsam mit ihrem geometrischen Mittel ein. Q ist der Median über 24 Dichten. (explorativ, [geprüft](reviews/w8_axis_screen_result_review_r1.md), [Bericht 07](07_architecture_study.md))

- **Acht der neun Netze lassen sich so nicht trennen.** Nur das MLP mit Attention-Pooling ist erkennbar schlechter (1,27 [1,09; 1,43]). BB2 erreicht fast den Fehler des DiT-12 (0,105 gegen 0,102) bei 142 statt 367 ms Inferenzzeit.
- **Keine Variante schlägt BB2 bei Q gesichert.** CE4 liest ein Dichtebild und braucht 88 ms. Das gepaarte Fehlerverhältnis zu BB2 liegt bei 0,97 [0,92 bis 1,13]. Das Intervall lässt auch eine Verschlechterung um 13 % zu. Bei Auswahl, Verfeinerung und Bewertung nach E_param hat CE4 einen Vorteil mit 0,80 [0,72 bis 0,88].
- **Verfahren mit einem einzigen Schritt** (GF3 bis GF5) brauchen nur 6 bis 9 ms, sind aber 35 bis 70 % schlechter.
- **Der [gekürzte Plan](reviews/w8_reduction_review_r1.md) umfasst neun Läufe.** BB0 (DiT) und CE4 (U-Net mit Bildencoder) bilden den Kern. BB2 (U-Net mit Partikeln) ermöglicht zusätzlich einen Vergleich der Backbones bei gleichem Encoder. Alle drei Modelle bekommen je drei Seeds. CE1 (51 GPU-Stunden) und GF2 (33) entfallen aus Zeitgründen. Damit bleibt auch der kleinste Screening-Median unbestätigt. CE1 erreichte Q = 0,0902 und Q_param = 0,0590, im gepaarten Q-Vergleich 0,975 gegenüber BB2 und 1,057 gegenüber BB0 ([Screening](07_architecture_study.md)).
- **Die ursprüngliche Auswahl vom 27.12. hing an zwei Setzungen.** Nach E_param käme fast eine andere Auswahl heraus (nur BB0 bliebe). Und BB2 kam nur hinein, weil es 0,34 ms schneller gemessen wurde als GF2. Umgekehrt stünde das alte U-Net (BB1) an seiner Stelle.

**Bis dahin gibt es keine Architekturempfehlung.** Die [einmalige Bestätigung](w8/README.md) testet CE4 und BB2 gegen BB0. Pro Form werden die drei Trainingsseeds gemittelt, dann folgen gepaarte Tests über 25 Formen mit Holm-Korrektur über beide Vergleiche. Sind am 09.01. um 00:00 MEZ weniger als drei BB2-Trainings abgeschlossen, erhält BB2 p = 1. Bei unvollständigem Kern bleibt es bei der beschreibenden VAL-Auswertung. Der Vergleich mit den eingefrorenen Modellen ist wegen der unterschiedlichen Trainingsrezepte beschreibend. Liegt das gesamte 95-%-Intervall des Fehlerverhältnisses gegenüber `dit630` unter 1, folgen für den betreffenden Kandidaten die Kernversuche zu RQ1 und RQ2.

## 7 Einordnung in die Forschung

[Literaturbericht](03_related_work.md), unabhängig gegengeprüft.

- **Lücke:** Wir fanden keine Arbeit, die ein ergodisches Ziel, einen über viele Dichten gelernten B-Spline-Prior, Stein-Verfeinerung und Neuplanung aus dem Belief verbindet. Die Suche war nicht erschöpfend. „Erstmals“ sollte die Thesis nicht schreiben.
- **Am nächsten:** [Aghazadeh et al. (2026)](https://arxiv.org/abs/2605.13063) lernen je Zieldichte eine eigene Abbildung. Die Konditionierung auf die Dichte nennen sie selbst als mögliche Erweiterung, sie ist also als Idee nicht neu. [DIFF-IPPO](https://arxiv.org/abs/2606.16780) und [SearchDiffusion](https://arxiv.org/abs/2611.24375) planen mit Diffusion für die Suche, ohne Ergodik. Neu seit dem 02.01.2027: [MADP](https://arxiv.org/abs/2509.17244) steuert Roboterteams mit einer Diffusions-Policy bei wechselnden Dichten. MUFM-RPL (ACC 2026) nutzt laut Titel Flow Matching für ergodische Abdeckung, der Inhalt ist noch ungelesen. [Malekzadeh et al.](https://doi.org/10.1109/lcomm.2025.3629065) erzeugen laut Abstract ergodische Bahnen analytisch direkt aus einer Dichtekarte. Ein Vergleich mit diesem Verfahren fehlt in der Thesis. Details: [13](13_literature_deep_dive.md), nur teilweise geprüft (Abschnitt 10).
- **Baselines:** `smc` (klassischer ergodischer Regler) und `tsp_ucb` sind mit E1.9 ergänzt. Weitsichtige Planer (RIG-tree, MCTS, RL) liegen außerhalb des Budgets und gehören in die Grenzen.

## 8 Grenzen, die die Thesis nennen muss

1. **Modellwahl auf VAL.** Die Hauptbefunde zu RQ1 und RQ2 sind auf CONF25 geprüft, einschließlich `tsp_ucb` und `smc`. Nur auf VAL liegen die Hindernisse und die vollständige Phasenrangliste mit 28 Verfahren. CONF25 stammt aus denselben Generatoren wie die übrigen Formen.
2. **Kernelwahl.** Bei festem RBF plant `gpmi1` unabhängig von den gemessenen Dichtewerten. Im Hauptversuch stimmen Planungs- und Bewertungskernel überein. Bleibt die Bewertung bei ℓ = 0,08 und plant `gpmi1` mit 0,16, braucht es gegenüber passender Planung 7,50 [3,67 bis 8,33] Einheiten mehr. Der Vorsprung vor `igreedy` und den beiden DiT-Armen bleibt erhalten. Diese Kontrolle betrifft nur VAL mit RBF, ohne `tsp_ucb` und Sun ([08 §18.6](08_rq1_e1_1.md)).
3. **Zensierung.** Bei RBF erholen sich viele Läufe nicht. „Kein Unterschied“ heißt dort oft „beide nicht erholt“.
4. **Registrierter Konvergenz-Endpunkt gesättigt.** Die Aussage zur Beschleunigung stützt sich auf explorative Vergleiche.
5. **R\* ist kein Optimum.** Verhältnisse zweier Verfahren sind davon nicht betroffen, Trefferquoten schon.
6. **Metrikwahl.** V1 und der frühe Adam-Vorteil fallen je nach E_param oder E_arclen verschieden aus.
7. **Planungsfrequenz.** Rohe Netze fahren mit AK kürzere Runden und planen öfter neu. Wie viel das beim Hauptbudget zum Vorteil gegenüber A25 beiträgt, ist offen. Mit 3,0 Einheiten je Runde bleibt der Vorteil von `dit630@0` auch bei gleich vielen Planungen bestehen (VAL). Bei RBF planen beide bis Strecke 45 gleich oft (Abschnitt 3.4).
8. **Einzelne Checkpoints.** old500, dit630 und unet630 sind je ein Trainingslauf. Aussagen über Architekturen folgen daraus nicht.
9. **Zeitmessung** auf einem Rechner und zehn Formen. Planungszeiten der Sensitivitätsläufe ab S1 sind wegen anderer Thread-Zahl und Speichergrenze nicht mit dem Hauptversuch vergleichbar. Die erste Zeitmessung aus E2.6 ist gesperrt und durch eine neue ersetzt. Bei E2.8 überschreitet eine von 24 Messgruppen die Streuungsgrenze. Für `selfsup` mit 128 Partikeln beträgt das Verhältnis längste zu kürzester Messung 2,40 bei einer Grenze von 2,00. Die Zeiten von `selfsup` geben nur die Größenordnung an. Die getrennten Qualitäts- und Varianzanalysen bleiben gültig ([Prüfung](reviews/e2_6_clean_e2_8_result_review_r1.md)).
10. **Modellwelt.** 2D, Punktsensor, keine Dynamik, statisches Ziel. Grenzverletzungen bleiben in den hindernisfreien RQ2-Energien enthalten. 3D wurde nur aus Archiven ausgewertet.
11. **AK zwischen Rundenenden** wird mit dem letzten Fit bewertet. Die Kontrolle ergab im Median 0,6 % Abweichung (erlaubt 5 %), vor dem ersten Fit 7,5 %. Werte aus der ersten Runde vorsichtig lesen.
12. **Drei Missionen von `old500@0` mit AK** endeten auf CONF25 vor Strecke 60. Sie werden konservativ gewertet, der E_truth-Vergleich dieses Arms gilt formal als nicht bestätigt. Dasselbe trifft den AK-Vergleich von `dit630+S60` wegen einer Mission.

## 9 Checklisten

### 9.1 Abnahmekriterien (Auftrag §7)

| Nr. | Kriterium | Stand |
|---:|---|---|
| 1 | Berichte 01 bis 04, Entscheidungen, Abschlussbericht | erfüllt |
| 2 | RQ1 und RQ2 über alle 25 Formen, beide Kernel, Statistik, Informationsmaße je Runde | erfüllt, zusätzlich auf CONF25 |
| 3 | Urteil zu jeder RQ3-Aussage | erfüllt, C31 außerhalb des Auftrags |
| 4 | Tests für neuen Code | **erfüllt.** Alle 94 Testdateien haben bestanden, vier davon erst in einer Wiederholung nach Abstürzen der Testumgebung (siehe unter der Tabelle). Der vorbestehende Fehler in `test_plots` ist [dokumentiert](04_cleanup_log.md). |
| 5 | alles auf dem Forschungszweig | erfüllt für den Zwischenstand. Berichte, Code und Tabellen sind versioniert, große Rohdaten liegen nur lokal. Ergebnisse aus W8 und den Zusatzläufen folgen. |
| 6 | W8 gemäß Auftrag §5a | [Vorauswahl und Begründung ausgelassener Alternativen](07_architecture_study.md) vorhanden. Von ursprünglich 15 sind nach der [Änderung vom 02.01.](reviews/w8_reduction_review_r1.md) neun Volltrainings geplant. Offen bleiben deren Abschluss samt Lernkurven, VAL- und CONF25-Auswertung, gegebenenfalls Folgeversuche, Empfehlung und Ergebnisprüfung. |
| 7 | Status aktuell, Sicherheit je Frage | [Status](STATUS.md) und Abschnitte 3.8, 4.7 und 5 für den Zwischenstand. Aktualisierung nach den Zusatzversuchen offen. |

**Zum Testlauf.** Er lief auf der CPU mit einem Prozess je Datei. Vier Dateien brachen mit Windows-Zugriffsfehlern an wechselnden Stellen ab (`test_w8_full_budget.py` bestand im Nachlauf mit 31/31 Tests, `test_w6.py` in der Wiederholung mit 14/14). Die letzten vier Tests bestanden am 30.12. abends: [`test_w8_cli.py`](reviews/final_tests_165_cli.csv) 15/15 und [`test_w8_backbones.py`](reviews/final_tests_165_backbones.csv) 29/29, jeweils ohne Absturz im ersten Durchgang.

Speichermangel, bisher als wahrscheinliche Ursache genannt, erklärt die Abstürze des Wiederaufnahme-Tests nicht allein. Er stürzte auch bei rund 9 GiB freier Speicherzusage in [fünf von fünf beendeten Versuchen](reviews/final_tests_165_cli_masked.csv) ab, ein sechster lief in die Zeitgrenze ([Protokoll](reviews/final_tests_165_cli_masked.failures.log)). Windows meldete für alle fünf dieselbe Stelle, die bereits entladene NVIDIA-Treiberdatei `nvdxgdmal64.dll` (auch im Mittagslauf vom 30.12. traten `8 × nvdxgdmal64.dll_unloaded` neben `5 × c10.dll` und `4 × python312.dll` auf). Die Testläufe blendeten die GPU aus (`CUDA_VISIBLE_DEVICES=-1`). Mit sichtbarer GPU bestand derselbe Test sofort, die Rechnung lief weiter auf der CPU. Der Test vergleicht ein unterbrochenes und fortgesetztes Training mit einem ununterbrochenen, die Gewichte sind bitgleich. Er lief mit BB2, vier Updates und auf der CPU. Die W8-Trainings blenden die GPU nicht aus. Eine frühere Wiederholung endete als normaler Testfehler ohne gespeicherte Meldung, ihre Ursache bleibt unbekannt. Für 60 der bestandenen Dateien liegt keine Einzelzeile vor; ihr Bestehen folgt daraus, dass `runs/logs/final_tests.log` genau die vier Fehlschläge ausgibt. Das überarbeitete [Skript](reviews/final_tests_retry.py) sichert künftig Fehlerausgaben in `--log` und prüft die 5-GiB-Grenze vor jeder Runde ([Prüfung #144](reviews/final_tests_144_review_r1.md), [Prüfung #165](reviews/final_tests_165_review_r1.md)).

### 9.2 Robustheit (Auftrag §7a)

| Punkt | Stand | Beleg oder offener Lauf |
|---|---|---|
| mindestens drei Seeds | Hauptversuche erfüllt | Bei Weglassen je eines Seeds bleibt „roh besser als +A25“ auf CONF25 bestehen. E2.3, E2.6 und E2.8 haben nur einen Start je Form bzw. Layout. W8-Vorauswahl mit einem Trainingsseed je Lauf. |
| Zahl der Runden | erledigt | Limits 6, 8, 10 und 12 |
| Strecke je Runde | ausgewertet, [geprüft](reviews/e1_s1_and_interim_report_review_r1.md) | S1 mit 3,0 / 4,0 / 6,1 gegenüber 5,0, acht Verfahren, beide Kernel ([08 §22](08_rq1_e1_1.md)). Ohne `gpmi1`, `tsp_ucb`, `smc` und Sun. |
| Kernel | RBF und AK untersucht | S2 mit ℓ = 0,04 / 0,08 / 0,16 und abweichender Planung für `gpmi1` ausgewertet und geprüft |
| Kandidatenzahl | teilweise | RQ2 erledigt, RQ1 **offen** (S3 mit 4 und 64 Kandidaten gegenüber 16) |
| Partikelzahl | RQ2 erledigt, explorativ | E2.8 ([Bericht 10](10_rq2_prior.md)), ein Seed. RQ1 nicht geprüft |
| Verfeinerungsschritte | erledigt | E1.4, E2.1, E2.5 |
| ODE-Schritte | ausgewertet, [geprüft](reviews/e1_s4_result_review_r1.md) | RQ2: E2.6. RQ1: S4 mit 4 und 32 gegenüber 16 Schritten, fünf Netzarme, beide Kernel ([08 §23](08_rq1_e1_1.md)) |
| Startregel | ausgewertet, [geprüft](reviews/e1_s6_result_review_r1.md) | S6 startet aus der wahren Dichte und ist damit keine blinde Mission. Acht Verfahren, beide Kernel ([08 §24](08_rq1_e1_1.md)) |
| κ-Zeitplan | ausgewertet, [geprüft](reviews/e1_s8_result_review_r1.md) | S8 hält κ bei 1 statt 3,0 auf 0,3. Sechs Verfahren mit UCB-Ziel, beide Kernel ([08 §25](08_rq1_e1_1.md)) |
| Messrauschen | **offen** | S7 variiert das Messrauschen bei fester GP-Annahme. |
| Metrik | erledigt | beide Maße, dazu Sinkhorn und MMD über 5 250 Bahnen |
| Formfamilien | erledigt, explorativ | [08 §13](08_rq1_e1_1.md), [Bericht 10](10_rq2_prior.md) |
| Hindernisse | erledigt | RQ1 ein Layout, RQ2 vier Layouts |
| fremde Formen | teilweise | RQ2 erledigt, RQ1 **offen** (E1.7 vor den Missionen abgebrochen, siehe unten) |
| Fehlerfälle erklärt | erledigt | RQ1 vier Muster, RQ2 vor allem hohle Ringe |
| alternative Erklärungen | teilweise, explorativ | Länge, Startposition und Auswahl geprüft. Die Neuplanungsfrequenz ist als Erklärung für H bis Strecke 45 bei RBF ausgeschlossen, bei AK für `dit630` nur bei 3,0 Einheiten je Runde (S1, [geprüft](reviews/e1_s1_and_interim_report_review_r1.md); für RMDT90 nicht getrennt bestimmt). Der Einfluss des Kerns auf Planung und Bewertung ist nur für `gpmi1` getrennt. |
| erwartete Baselines | erledigt | `gpmi1`, Sun, `smc`, `tsp_ucb` auf VAL und CONF25 ([08 §20](08_rq1_e1_1.md), [geprüft](reviews/e1_9_conf_result_review_r1.md)), TSVEC in RQ1 nur auf VAL |
| Effektgrößen, Mehrfachtests | erledigt | Holm je registrierter Familie, der Rest ist als explorativ markiert |
| Reproduzierbarkeit | Zwischenstand | Abschnitt 12. Befehle und Ausgaben der offenen Versuche folgen mit den Ergebnissen. |
| Grenzen der Übertragbarkeit | dokumentiert | Abschnitt 8. Die Sensitivitätsanalysen variieren einzelne Einstellungen, ihre Wechselwirkungen bleiben weitgehend offen. |

Von den zwölf Stufen der [Zusatzläufe](runs/logs/ext_sequence.ps1) sind E2.6-Zeit, E1.9, E1.6-Sun, S2, S1, S4, S6 und S8 mit Exit 0 abgeschlossen. E2.8 ist mit der in Abschnitt 8 genannten Einschränkung ausgewertet. Das Zeitmodul gab Exit 5 zurück, die Stufe insgesamt Exit 3. Die Wiederaufnahme prüfte dieselben 240 Messzellen erneut. Sie liefert keine neuen Wiederholungen. Ausstehend sind drei Stufen: E1.7 auf 126 Stressformen, S7 und S3. Ihre Befehle zeigt `runs/logs/e1_sens_chain.ps1 -Stage <Stufe> -DryRun`. E1.7 brach am 31.12. nach den Referenzfahrten ab, die Missionen liefen nicht: Bei 41 von 252 Zielen (AK 32, RBF 9, 33 Formen) schwankte `H_ref` zwischen den drei Seeds stärker als erlaubt, zulässig waren 12. Der [Vorschlag vom 31.12.](decisions.md) (registriertes Tor bleibt gescheitert, Missionen unverändert, Inferenz nur auf `H(60)`, `RMDT90` rein beschreibend) sowie Startdatei und Auswertung wurden [unabhängig geprüft und freigegeben](reviews/e1_7_amendment_review_r1.md); `runs/logs/e1_7_missions_chain.ps1` ist nach Ende von `ext_sequence.ps1` eingereiht. Seit dem 01.01., 13:40 Uhr, rechnet S7. Die Fünf-Seed-Kontrolle S5 war bereits Teil der E1.1-Auswertung. S3 rückt wegen des Speicherbedarfs ans Ende.

## 10 Prüfstatus

| Ergebnis | Status |
|---|---|
| Forschungsplan, Literatur, Aufräumen, CONF25 | geprüft: [Plan](reviews/plan_review_r2.md), [Literatur](reviews/related_work_crosscheck_r1.md), [Aufräumen](reviews/w2_cleanup_review_r1.md), [CONF25](reviews/conf25_review_r1.md) |
| Literatur-Tiefensuche, [Bericht 13](13_literature_deep_dive.md) | Suche, Zusammenführung und zehn Kernarbeiten [geprüft](reviews/literature_deep_dive_review_r1.md). **Nachtrag teilweise offen:** 20 von 21 Volltexten hat nur ein Agent gelesen, 13 Einträge und 91 CrossRef-Treffer sind nicht nachgeschlagen ([Runde 1](reviews/literature_addendum_review_r1.md), [Runde 2](reviews/literature_addendum_review_r2.md)) |
| E1.1 mit fünf Seeds, E_truth, Runden und Information | geprüft: [Hauptlauf](reviews/e1_1_result_review_r1.md), [Seeds](reviews/e1_1_s5_review_r1.md), [E_truth](reviews/e1_1e_review_r1.md), [Runden](reviews/e1_1f_result_review_r1.md), [AK-Kontrolle](reviews/ak_refit_control_review_r1.md) |
| E1.4, E1.5, E1.6, E1.8 | geprüft: [E1.4](reviews/e1_4_result_review_r1.md), [E1.5](reviews/e1_5_result_review_r1.md), [E1.6](reviews/e1_6_result_review_r1.md), [E1.8 und V3](reviews/v3_e18_result_review_r1.md) |
| `gpmi1` auf CONF25 (E1.8-CONF) | geprüft: [Implementierung](reviews/e1_8_conf_implementation_r1.md), [Ergebnis](reviews/e1_8_conf_result_review_r1.md) |
| E1.9 (`smc`, `tsp_ucb`) samt Folgen in 1 und 3 | geprüft: [Ergebnis](reviews/e1_9_result_review_r1.md) (VAL; `smc` registriert, `tsp_ucb` explorativ); [E1.9-CONF Implementierung](reviews/e1_9_conf_implementation_r1.md) freigegeben |
| `tsp_ucb` und `smc` auf CONF25 (E1.9-CONF) samt Folgen in 1, 3, 8 und 11 | geprüft: [Implementierung](reviews/e1_9_conf_implementation_r1.md), [Ergebnis](reviews/e1_9_conf_result_review_r1.md) |
| Sun FM-Stein auf CONF25 (E1.6-Sun) | geprüft: [Implementierung](reviews/turnkey_pipelines_review_r1.md), [Ergebnis](reviews/e1_6_sun_result_review_r1.md) |
| Tabelle in 3.1 für `gpmi1`/Sun nach Runden, Phasentabelle 3.2, Abbildung 3.1 | [beschreibend geprüft](reviews/final_report_144_review_r1.md), Ergänzung um E1.9 (28 Verfahren) [geprüft](reviews/e1_9_result_review_r1.md) |
| Mechanismus und räumliche Zerlegung zu RQ1 | [explorativ geprüft](reviews/e1_mechanism_review_r1.md) |
| RQ2-Hauptauswertung, E2.7, TSVEC | geprüft: [Haupt](reviews/e2_main_result_review_r1.md), [E2.7](reviews/e2_7_result_review_r2.md), [TSVEC](reviews/e2_1t_result_review_r1.md), [Spitzentest](reviews/e2_7p_result_review_r1.md), [R\*-Drift](reviews/e2_0b_drift_review_r1.md), [Referenzhülle](reviews/p9_reference_hull_review_r1.md) |
| E2.3, E2.6, E2.8 | geprüft: [E2.3](reviews/e2_3_obs_result_review_r1.md), [E2.6 Qualität](reviews/e2_6_result_review_r1.md), [E2.6 Zeit und E2.8](reviews/e2_6_clean_e2_8_result_review_r1.md) |
| W6: V1, V2, V3, Abbruchregel | geprüft: [V1](reviews/w6_review_r1.md), [V1 mit V2-Sampler](reviews/w6_v1_conf_c1_review_r1.md), [V2](reviews/w6_v2_result_review_r1.md), [V3](reviews/v3_e18_result_review_r1.md), [Abbruch](reviews/early_stopping_review_r1.md) |
| RQ3 | geprüft: [Archive](reviews/w5a_review_r1.md), [C2 bis C29](reviews/rq3_open_claims_review_r1.md), [C21 bis C27](reviews/rq3_c21_c27_review_r1.md), [C18 und C30](reviews/teachers_c18_c30_review_r1.md) |
| Zusatzprüfungen nach §7a | explorativ geprüft: [Familien und Fehlerfälle](reviews/section7a_families_failures_review_r1.md), [andere Metriken](reviews/section7a_nonfourier_panels_review_r1.md), [alternative Erklärungen](reviews/section7a_alt_explanations_review_r1.md), [Seeds](reviews/section7a_seed_rq2_figures_review_r1.md), [Archiv-Replay](reviews/e1_2_archive_replay_review_r1.md), [Planlücken](reviews/plan_gaps_audit_review_r1.md) |
| W8-Vorauswahl | geprüft: [Rechenweg](reviews/w8_report_analysis_review_r1.md), [Modelle](reviews/w8_backbones_review_antigravity_r1.md), [Diagnose](reviews/w8_diagnostics_review_r1.md), [Varianten und Auswahl](reviews/w8_axis_screen_result_review_r1.md). [Reduzierter Plan geprüft](reviews/w8_reduction_review_r1.md), Volltraining läuft. Zusatzprüfung vor CONF25 und Ergebnisprüfung offen |
| S2 und #151 | explorativ, nach Textkorrekturen [geprüft](reviews/e1_s2_result_review_r1.md), Nachrechnung ab den Rohmessungen ([08 §18.6](08_rq1_e1_1.md)) |
| S1, Strecke je Runde, samt Folgen in 3.4, 3.8, 8 und 9.2 | explorativ, nach Kleinbefunden [unabhängig geprüft](reviews/e1_s1_and_interim_report_review_r1.md) inkl. Roh-`.npz`-Nachrechnung ([08 §22](08_rq1_e1_1.md)) |
| S4, ODE-Schritte in RQ1, samt Folgen in 3.6, 4.6 und 9.2 | explorativ, nach Kleinpräzisierungen [unabhängig geprüft](reviews/e1_s4_result_review_r1.md) inkl. Roh-`.npz`-Nachrechnung ([08 §23](08_rq1_e1_1.md)) |
| S6, Starts aus der wahren Dichte, samt Folgen in 3.8 und 9.2 | explorativ, nach Kleinpräzisierungen [unabhängig geprüft](reviews/e1_s6_result_review_r1.md) inkl. Roh-`.npz`-Nachrechnung ([08 §24](08_rq1_e1_1.md)) |
| S8, κ-Zeitplan, samt Folgen in 3.8 und 9.2 | explorativ, nach Kleinpräzisierungen [unabhängig geprüft](reviews/e1_s8_result_review_r1.md) inkl. Roh-`.npz`-Nachrechnung ([08 §25](08_rq1_e1_1.md)) |
| Teil B auf `HOLD60`, Abschnitt 4.8 und [Bericht 14](14_prior_advantages.md) | geprüft: Plan und Code ([R2](reviews/part_b_impl_review_r2.md)), Ergebnisse und Deutung nach Korrektur [unabhängig geprüft](reviews/part_b_result_review_r1.md) (`#185`) |
| Thesis-Werkzeuge (`12_thesis_asset_map`, LaTeX-Tabellen, Präsentations-Engine, W8-Plots) und `14a` R2 | geprüft: [Runde 1](reviews/thesis_tools_review_r1.md) (`#187`), Korrekturen & Teil-B-Tabelle [Runde 2](reviews/thesis_tools_fixes_review_r2.md) (`#188`) |
| Code der Zusatzläufe und Aufräumskript `#145` | geprüft: [E2.6-Zeit, E2.8, E1.9](reviews/extension_implementation_136_r1.md), [E1.7, S1 bis S8](reviews/e1_sens_implementation_r1.md), [E1.7-Abweichung und Neustart `#167`](reviews/e1_7_amendment_review_r1.md), [E1.6-Sun](reviews/turnkey_pipelines_review_r1.md), [S2 für gpmi1](reviews/e1_s2_gpmi_implementation_r1.md), [E1.9-CONF](reviews/e1_9_conf_implementation_r1.md), [Startskripte und `#145`](reviews/ext_and_prune_review_r1.md), [Speicherschutz der Ketten](reviews/s1_w8_memory_review_r1.md), [Speicheränderung 29.12. (Auflage für `s3`)](reviews/e1_s1_and_interim_report_review_r1.md) |
| dieser Bericht | ältere Fassung vor E1.6 [geprüft](reviews/final_draft_review_r1.md), gekürzte Zwischenfassung vom 27.12. [geprüft](reviews/final_report_condensed_review_r1.md) ([Detailnachrechnung](reviews/final_report_144_review_r1.md)), Zwischenstand vom 30.12. inkl. Zusammenfassung vom 28.12. und S1 nach Kleinbefunden [geprüft](reviews/e1_s1_and_interim_report_review_r1.md), Nachtrag zum Testlauf (`§9.1`, `final_tests_retry.py`) nach Korrekturen [geprüft](reviews/final_tests_144_review_r1.md), Absturzursache und letzte vier Tests in `§9.1` (`#165`) nach Kleinpräzisierungen [unabhängig geprüft](reviews/final_tests_165_review_r1.md) (inkl. Live-Reproduktion `15/15` + `29/29`). Die Endfassung nach W8 und den drei offenen Zusatzläufen bleibt erneut zu prüfen (`#148`). |

Zwischen den Agenten gibt es keinen ungelösten Widerspruch.

## 11 Was du entscheiden oder tun musst

1. **Welches Fehlermaß führt die Thesis?** Empfehlung: **E_arclen**, wenn der Roboter mit konstanter Geschwindigkeit fährt. Es stimmt auch mit zwei unabhängigen Maßen überein (Sinkhorn, MMD: Rangkorrelation 0,97 bis 0,98; beide ebenfalls nach Bogenlänge abgetastet). Bei Ausführung nach Spline-Parameter ist E_param sinnvoll. E_param immer daneben zeigen.
2. **Welcher gelernte Planer steht im Active Sensing im Mittelpunkt?** Empfehlung: **`dit630@0`** als schneller Planer. Zusätzlich **`dit630+S60`** als genauer Planer, der Gewinn bei der Erholung wiederholt sich auf CONF25 ([geprüft](reviews/e1_6_sun_result_review_r1.md)). Ist die Rechenzeit knapp, ist `dit630+S20` der bessere Kompromiss. `dit630+A25` nur noch als registrierter Vergleich. **Neu:** `tsp_ucb` muss daneben stehen. Der Befund hat sich auf neuen Formen bestätigt ([geprüft](reviews/e1_9_conf_result_review_r1.md), [08 §20.5](08_rq1_e1_1.md)). Für die Erholungsstrecke im hindernisfreien 2D-Versuch ist ein Vorteil des Netzes gegenüber den stärksten einfachen Planern nicht belegt. Am besten gestützt ist sein Nutzen in RQ2: auf schwierigen Zielen, mit den Einschränkungen aus den Abschnitten 4.7 und 4.8.
3. **Speicher: bitte Firefox möglichst geschlossen lassen.** Die freie Speicherzusage (RAM plus Auslagerungsdatei) begrenzt die offenen Läufe. Die Zusatzläufe starten ab 5 GiB, die W8-Volltrainings ab 7 GiB und S3 mit 64 Kandidaten ab 6,5 GiB. Am 30.12. waren tagsüber nur 2 bis 3 GiB frei, deshalb stand die GPU von 10:59 bis 20:23 Uhr still. Firefox belegte dabei rund 8 GiB, der Windows-Explorer 8,3 GiB. Seit dem Abend rechnen die Zusatzläufe wieder, am 31.12. morgens waren neben S4 noch 5,8 GiB frei. Wird der Speicher wieder knapp, reicht es voraussichtlich, Firefox zu schließen. Das stört keine Rechnung. Eine neue Windows-Anmeldung hilft auch, beendet aber die laufenden Ketten, die danach neu gestartet werden müssen. Am 02.01. um 10:14 MEZ waren auf G: wieder 154 GiB und auf C: 58 GiB frei. Die Ketten stoppen unter 20 GiB auf C:.
4. **W8 auf dem Cluster (optional).** Die lokale Kette mit neun Läufen ist aktiv. Die folgende Option dokumentiert den ursprünglichen Plan. Es wurde kein Clusterauftrag abgeschickt. Nur bei vollständigem Wechsel auf den Cluster nach Abgleich der Checkpoints und bei angehaltener lokaler Kette gilt der folgende Befehl für alle 15 Läufe. Für eine Teilmenge die Indizes auf die ausstehenden Läufe der [Tabelle](w8/w8_full_table.tsv) beschränken. Die Voraussetzungen für die Übertragung stehen in [Bericht 07](07_architecture_study.md) und [w8/README.md](w8/README.md).

   ```bash
   cd ~/Master_thesis/thesis_architecture
   sbatch --array=0-14%3 research_2026_12/sbatch_w8_full.bash ../Kontext/2026-12-19_autonome_forschung/w8/w8_full_table.tsv
   ```

5. **Merge.** Alles liegt auf `research/autonomous-2026-12`. Ob es nach `main` geht, entscheidest du.
6. **Webzugriff für die Literaturprüfung.** In den Claude-Code-Sitzungen von Relay sind `WebSearch` und `WebFetch` nicht freigegeben. Deshalb ist die Gegenprüfung der Volltexte offen. Du kannst beide Werkzeuge in den Claude-Code-Berechtigungen erlauben oder Codex die Prüfung überlassen, falls es dort Webzugriff gibt. Ohne Prüfung solltest du vor der Abgabe mindestens MADP, LPAC, SplineFlow und Baeuerle et al. selbst am Original nachlesen, denn die Neuheitsaussage stützt sich auf sie.

## 12 Reproduktion

Die Skripte liegen unter `thesis_architecture/research_2026_12/`, verlinkte Prüfskripte im Unterordner `reviews/` dieses Berichts. Die Ausgabepfade beziehen sich auf `Kontext/2026-12-19_autonome_forschung/`. Die vollständigen Befehle stehen im jeweils genannten Bericht. Für eine Wiederholung immer einen neuen Ausgabeordner angeben.

| Abschnitt | Skript | Ausgabe | Befehl in |
|---|---|---|---|
| 3.1 (Abbildung, Tabelle), 3.2 | `analyze_rq1_combined.py` | `rq1_combined_e19/` | unten |
| 3.1 bis 3.6 (`smc`, `tsp_ucb`) | `analyze_e1_smc_tsp.py`, `e19_supplement.py` | `runs/e1_9_smc_tsp_val/analysis/smc_tsp/`, `e1_9_smc_tsp/supplement/` | 08 §20 |
| 1, 3.1 bis 3.6 (`smc`, `tsp_ucb` auf CONF25, zweite Abbildung) | `analyze_e1_smc_tsp_conf.py analyse`, [e1_9_conf_supplement.py](reviews/e1_9_conf_supplement.py) | `runs/e1_9_smc_tsp_conf/analysis/smc_tsp_conf/`, `e1_9_conf/` | 08 §20.5 |
| 3.1 (Runden der E1.1-Verfahren), 3.5 (Korrelation) | `analyze_e1_info.py` | `e1_1f_reviewed/` | 08 §12 |
| 3.3 (VAL), 3.5 (Abbildung, je Meter) | `analyze_e1_stats.py`, `analyze_e1_s5.py` | `runs/e1_1_main_val/analysis/stats/`, `runs/e1_1_s5_ak/analysis/` | 08 §8 |
| 3.1 bis 3.6 (CONF25) | `analyze_directional.py --family F1`, `analyze_e1_conf.py`, `analyze_e1_rounds.py`, `analyze_e1_truth_conf.py`, `analyze_e1_info_conf.py` | `runs/e1_6_conf/analysis/` | 08 §9.5, §12.7 |
| 3.8, 8, 9.2 (RBF-Längenskala) | `analyze_e1_sensitivities.py`, `analyze_e1_gpmi_s2.py`, [Ergänzung](reviews/e1_s2_supplement.py) | `e1_sens/` | 08 §18.6 |
| 3.4, 3.8, 8, 9.2 (Strecke je Runde) | `analyze_e1_sensitivities.py`, [Ergänzung](reviews/e1_s1_supplement.py) | `e1_sens/s1_budget/`, `e1_sens/fig_s1_budget.png` | 08 §22 |
| 3.6, 4.6, 9.2 (ODE-Schritte in RQ1) | `analyze_e1_sensitivities.py`, [Ergänzung](reviews/e1_s4_supplement.py) | `e1_sens/s4_steps/`, `e1_sens/fig_s4_steps.png` | 08 §23 |
| 3.8, 9.2 (Startregel) | `analyze_e1_sensitivities.py`, [Ergänzung](reviews/e1_s6_supplement.py) | `e1_sens/s6_start/`, `e1_sens/fig_s6_start.png` | 08 §24 |
| 3.8, 9.2 (κ-Zeitplan) | `analyze_e1_sensitivities.py`, [Ergänzung](reviews/e1_s8_supplement.py) | `e1_sens/s8_kappa/`, `e1_sens/fig_s8_kappa.png` | 08 §25 |
| 3.3, 3.5 (`gpmi1`) | `analyze_e1_gpmi.py`, `analyze_v3_e18_report.py e18` | `e1_8_gpmi_report/` | 08 §18 |
| 3.1 bis 3.6 (`gpmi1` auf CONF25) | `analyze_e1_gpmi_conf.py`, [e1_8_conf_supplement_150.py](reviews/e1_8_conf_supplement_150.py) | `runs/e1_8_gpmi_conf/analysis/gpmi_conf/` | 08 §18.5 |
| 3.4 | `analyze_e1_factorial.py`, `analyze_e14_e15_report.py e14`, `analyze_raw_vs_refined_mechanism.py` | `e1_4_factorial/`, `e1_raw_vs_refined_mechanism/` | 08 §10, §16 |
| 3.4, 3.6 (Sun auf CONF25) | `analyze_e16_sun.py`, [e1_6_sun_supplement.py](reviews/e1_6_sun_supplement.py) | `e1_6_sun_conf/` | 08 §21 |
| 3.6 | `analyze_e1_truth.py`, `analyze_e1_spatial_mechanism.py` | `runs/e1_1_main_val/analysis/stats_truth/`, `e1_spatial_mechanism/` | 08 §8, §17 |
| 3.7 | `analyze_e1_obstacles.py`, `analyze_e14_e15_report.py e15` | `runs/e1_5_dice6_val/analysis/` | 08 §11 |
| 4.1 bis 4.4 | `analyze_e2.py`, `analyze_directional.py --family F2` | `e2_main/{val,conf,directional}/` | 10 |
| 4.2 | `e27_residual.py`, `analyze_e27.py`, `analyze_e21t.py`, `analyze_reference_hull.py` | `e2_7/`, `e2_reference_hull/` | 09, 10 |
| 4.2 (Abbildung) | `analyze_seed_stability_and_rq2_figures.py all` | `section7a_seed_rq2_figures/` | 10 |
| 4.3 (Sun), 4.4 (rechte Spalte) | `analyze_plan_gaps.py all` | `plan_gaps_audit/` | 10 |
| 4.5 | `analyze_e2_ext.py ood` und `obs`, `analyze_e23_ood_report.py`, `analyze_e23_obs_report.py`, `analyze_peaks.py` | `e2_main/{ood_stress,obstacles_val}/`, `e2_7/peaks/` | 10, 09 |
| 4.6 | `analyze_e2_ext.py steps`, `run_particle_sensitivity.py analyze`, `plot_e26_e28_clean.py`, `analyze_w6.py`, `analyze_early_stopping.py` | `e2_main/steps_val/`, `e2_main/steps_val_clean/`, `e2_8_particles/`, `w6/`, `e2_early_stopping/` | 10, 11 |
| 5 | `rq3/audit.py`, `rq3/audit_open_claims.py`, `rq3/audit_c21_c27.py`, `analyze_teachers_c18_c30.py`, `reference_drift.py` | `rq3/`, `rq3_open_claims/`, `rq3_c21_c27/`, `teachers_c18_c30/` | 05 |
| 6 | `w8_screen_summary.py`, `w8_intervals.py`, `w8_screen_sensitivity.py`, `w8_axis.py`, `analyze_w8_axis_report.py`, `analyze_w8_diagnostics.py` | `w8/screen/`, `w8/axis_report/`, `w8_diagnostics/` | 07 |
| 9.1 (Testlauf) | [final_tests.ps1](runs/logs/final_tests.ps1), [final_tests_retry.py](reviews/final_tests_retry.py) | `reviews/final_tests_retry.csv`, `reviews/final_tests_165_*.csv` | unten |
| 9.2 | `analyze_families_and_failures.py`, `analyze_nonfourier_and_panels.py`, `analyze_alternative_explanations.py`, `replay_archive_beliefs.py` | `section7a_*/`, `e1_2_archive_replay/` | 08 §13, §14, 10 |

```powershell
# Sections 3.1 and 3.2, from the repo root, CPU, about 8 minutes
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_rq1_combined.py --out <new directory>

# Section 9.1, last four tests: needs 5 GiB of free commit memory; do not hide the GPU (driver crash)
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/final_tests_retry.py --visible_gpu --out <new csv> --max_minutes 25 test_w8_cli.py test_w8_backbones.py
```

Die 5×5-Übersichten über alle 25 Formen mit Mittelwert, Median und Maximum liegen in `section7a_nonfourier_panels/`. Alle Entscheidungen mit Begründung stehen in [decisions.md](decisions.md).
