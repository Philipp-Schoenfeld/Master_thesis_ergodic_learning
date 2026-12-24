# Abschlussbericht: Active Sensing und gelernter ergodischer Prior

**Entwurf vom 24.12.2026 nach E1.6 (CONF25) · [Zwischenstand vor E1.6 nach unabhängiger Prüfung #101 freigegeben](reviews/final_draft_review_r1.md); Ergänzungen aus E1.6 (#69, #100, #110) sind ungeprüft.** Der Prüfstatus der einzelnen Ergebnisse steht in Abschnitt 10. Offene Versuche und ungeprüfte Befunde bleiben als solche gekennzeichnet. Die Endfassung benötigt nach den Ergänzungen eine eigene Prüfung. Die ergänzende VAL-Auswertung nach Runden und der Vergleich der Informationsmaße sind [separat geprüft](reviews/e1_1f_result_review_r1.md).

- **geprüft:** Ein anderer Agent hat Zahlen und Deutung freigegeben.
- **ungeprüft:** ausgewertet, aber noch nicht unabhängig freigegeben. Nicht als gesichert zitieren.

Die [unabhängige Planprüfung](reviews/plan_review_r2.md) erfolgte nach E1.1 und E2.5. Die Kontrolle des AK-Replays durch Neuanpassung ist [unabhängig geprüft](reviews/ak_refit_control_review_r1.md) und bestanden (Median 0,6 %, Grenze 5 %). Die gerichteten Holm-Tests für RQ2 sind [geprüft](reviews/e2_main_result_review_r1.md). Die Behandlung richtungsloser VAL-Vergleiche wurde nach Sichtung von CONF25 präzisiert. Bei einzelnen startprojizierten Bahnen schneiden old500 und unet630 auf CONF25 schlechter ab als `tsp_fill`. Nur bei old500 war der Unterschied schon auf VAL signifikant. Für dit630 dreht das Vorzeichen. Der Anstieg des Rucks nach langer Verfeinerung bestätigt sich bei dit630 mit allen drei Lösern. Für RQ1 liegt der gerichtete Bestätigungslauf auf CONF25 nun vor (E1.6, ungeprüft).

## 1 Die Antworten in Kürze

**RQ1 · Active Sensing.** Die Wahl des Planers hängt vom Kernel, der verfügbaren Strecke und dem Ziel ab. Die Hauptmuster auf VAL bestätigen sich weitgehend auf den 25 neuen CONF25-Dichten (E1.6, ungeprüft).
- **Wann ist die Wahrheit rekonstruiert?** Beim Attentive Kernel (AK) erreicht `igreedy` die anhaltende Erholung auf VAL in 75/75 (RMDT90 30,5) und auf CONF25 in 74/75 Missionen (RMDT90 34,1). Bei RBF liegen `old500@0`, `dit630@0` und `igreedy` bei 49,9–51,7 (VAL) bzw. 50,2–51,5 (CONF25), mit Erholungsanteilen von 52–73 %. Diese Mittelwerte sind bei 60 begrenzt. (VAL geprüft; CONF25 ungeprüft)
- **Nach wie vielen Runden?** Mit AK braucht `igreedy` im Mittel 6,6 (VAL) bzw. 7,2 Runden (CONF25), die rohen überwachten Netze 7,8–8,3 (VAL) bzw. 7,9–8,2 (CONF25), mit 25 Adam-Schritten 9,3–9,6 bzw. 9,5–10,1 und der Lawnmower 9,5 bzw. 10,2. Mit RBF schaffen bis Runde 12 mindestens die Hälfte der Läufe nur die rohen überwachten Netze (VAL 11, CONF25 12) und `igreedy` (VAL 12; CONF25 37/75). Nicht erholte Läufe zählen mit 12. (VAL geprüft, explorativ; CONF25 ungeprüft)
- **Registrierter Vergleich (F1)** · dit630 mit 25 Adam-Schritten benötigt bei beiden Kerneln mehr Strecke als `igreedy` (auf VAL und CONF25 bestätigt: CONF25 +3,67 RBF, +10,33 AK, gerichtete p_Holm ≤ 0,00021). Gegen `lin+A100` bleibt kein Unterschied nachweisbar; gegen `lawn` sind `dit630+A25` und `lin+A100` bei AK nur auf CONF25 signifikant (−4,67 bzw. −6,33), nicht auf VAL. (VAL geprüft; CONF25 ungeprüft)
- **Ohne Adam-Verfeinerung** schlagen die rohen Netze `dit630@0` und `old500@0` ihre `+A25`-Arme in allen vier vorab registrierten F1-raw-Tests auf CONF25 (−3,33 bis −10,67, alle p_Holm ≤ 0,00035), gestützt durch alle vier Planungsfrequenz-Kontrollen K1 und K2. Im Vergleich zu Baselines bestätigen sich auf CONF25 9 von 12 RMDT90-Kontrasten (und 9 von 12 bei RMRT90): beide rohen Netze schlagen `lawn` auf beiden Kerneln und `lin+A100` auf RBF, `dit630@0` auch `lin+A100` auf AK (`old500@0` dort `conf_only`); gegen `igreedy` bleibt bei RBF kein Unterschied nachweisbar, bei AK liegt `igreedy` klar vorn (+3,67, p_Holm ≤ 0,018). (VAL geprüft; CONF25 ungeprüft)
- **Ergodik und Rekonstruktion sind verschiedene Ziele.** Bei D = 60 liegt `E_truth` der unverfeinerten Netze auf CONF25 wie auf VAL weit unter `igreedy` (Faktor 0,34–0,43 bei RBF, 0,36 für `dit630@0` bei AK, p_Holm = 3,6·10⁻⁷; `ak old500@0` wegen drei vorzeitiger Enden auf einer Form mit 24/25 Dichten unter konservativer `p1`-Regel formal `not_confirmed`, 24-Dichten-Faktor 0,25). Dessen Rekonstruktionsfehler ist mit AK geringer. Die Rangkorrelation zwischen `E_truth(60)` und `H(60)` über acht gemeinsame Verfahren bleibt auf beiden Panels schwach (0,02–0,15). (VAL geprüft; CONF25 ungeprüft)

**RQ2 · Wert des gelernten Priors.** Bei bekanntem Ziel ist der Vorteil gegenüber reflektierten Strahlen deutlich. Gegen eine zielinformierte Tour hängt er von Budget und Metrik ab.
- **Ohne Verfeinerung** liegt der Fehler einer einzelnen startprojizierten Bahn bei 7–18 % des Strahlfehlers. Gegen `tsp_fill`, eine offene Tour durch Punkte hoher Zieldichte, ist kein Vorteil nachgewiesen. (geprüft)
- **Nach 25–100 Adam-Schritten** liegt der geschätzte Fehler von dit630 bei Auswahl aus 16 Kandidaten rund ein Viertel unter dem von `tsp_fill`. Auf neuen Formen sind nur die unbereinigten Tests für E_param signifikant. Nach 1 000 Schritten ist dort kein Vorteil nachweisbar. (geprüft, explorativ)
- **Glattheit** · Bei einem dit630-Kandidaten steigt der Ruck nach Bogenlängen-Resampling um rund 7 % nach 25 Adam-Schritten. Nach 1 000 Schritten liegt er etwa doppelt so hoch. (geprüft, Zwischenwert explorativ)

**RQ3 · Frühere Aussagen.** Der Faktor 15 gilt im ursprünglichen Fünf-Runden-Vergleich gegen unoptimierte Strahlen. Die Fahrstrecke beeinflusst den Vergleich mit lintsvec. Selbst bei ähnlicher Strecke ergeben zwei Archive unterschiedliche Resultate. Wie viel davon das Budget erklärt, bleibt offen (Abschnitt 5).

**Folge für die Thesis** · Der Prior liefert bei wenigen Adam-Schritten niedrigere Fehler als einfache Strahlenstarts. Gegen eine zielinformierte Tour bleibt die Größe des Vorteils unsicher. Für eine allgemeine Zeitersparnis und für eine Überlegenheit beim Active Sensing fehlt der Nachweis.

## 2 Grundlagen

| Begriff | Bedeutung |
|---|---|
| VAL | 25 Validierungsformen. Zwei sind identisch, also 24 unabhängige Dichten. Sie dienten auch der Modellwahl. |
| CONF25 | 25 neu erzeugte Formen zur Bestätigung, disjunkt zum Training ([Prüfung](reviews/conf25_review_r1.md)) |
| r(D) | (H₀ − H(D)) / (H₀ − H_ref), jeweils für dieselbe Form und denselben Kernel. H ist der Hellinger-Abstand zur Wahrheit. Anhaltende Erholung verlangt r ≥ 0,90 an jedem ganzzahligen Horizont ab dem Ereignis bis D = 60. Werte über 1 sind möglich. |
| RMDT90 | mittlere Strecke bis zur Erholung. Nicht erholte Läufe zählen mit 60. |
| E_param, E_arclen | ergodischer Fehler nach Spline-Parameter bzw. nach Bogenlänge. Kleiner ist besser. |
| E_truth | Fourierfehler der gefahrenen Bahn gegen die wahre Verteilung. Leitmaß ist die Bogenlängengewichtung, zusätzlich wird das Punktmittel berichtet. |
| R* | Bester bekannter Wert für das jeweilige Maß, Ziel und den Start im Hauptversuch ohne Hindernisse. 16 Neustarts mit je 3 000 Adam-Schritten, ohne Optimalitätsgarantie. |
| `X@0`, `X+A25` | Im Active Sensing stehen beide für an den Start angepasste Kandidaten mit Auswahl. `@0` hat keine Adam-Verfeinerung, `+A25` hat 25 Schritte. |
| `lin+A100`, `lin+A500` | 16 am Rand reflektierte Strahlen mit 100 bzw. 500 Adam-Schritten |
| `igreedy`, `cgreedy` | Beide wählen lokal die Richtung mit der größten bisher unbesuchten Masse im Kreis mit Radius 0,06. `igreedy` verwendet die GP-Varianz, `cgreedy` die aktuelle Planungsdichte. Die Messung selbst erfolgt punktweise. |

**Statistik** · Für die gepaarten Haupttests werden Differenzen je Dichte über Starts gemittelt. Berichtet werden Mediane und 95-%-Bootstrap-Intervalle sowie Wilcoxon-Tests mit Holm-Korrektur je registrierter Familie. Fehlerfaktoren beruhen auf rücktransformierten Logdifferenzen. Die Rangtests und Medianintervalle prüfen verschiedene Eigenschaften. Archivdaten und deskriptive Tabellen sind separat gekennzeichnet. [Forschungsplan](02_research_plan.md).

## 3 RQ1 · Active Sensing

[Bericht 08](08_rq1_e1_1.md) umfasst 2 100 blinde Missionen mit 14 Verfahren, zwei Kerneln, 25 Formen und drei Seeds. Start, Rauschen und Messabstand sind gepaart. Das Rundenbudget von fünf Einheiten ist eine Obergrenze für die Netz- und Strahlenplaner. Der Lawnmower fährt vollständige Bahnen samt Anfahrt und Verbindungen (5,112–6,130). Verglichen wird bei gleicher kumulierter Strecke. Zwei AK-Läufe von `old500@0` endeten vorzeitig bei 56,11 und 59,94. Sie zählen konservativ mit 60. Für H und E_truth bei D = 60 verbleiben dort 73 Paare.

### 3.1 Wann ist die Wahrheit rekonstruiert? (geprüft, VAL)

![Anteil erholter Läufe über der Strecke](runs/e1_1_main_val/analysis/stats/survival_r90.png)

| Verfahren | AK: Anteil erholt | AK: RMDT90 | RBF: Anteil erholt | RBF: RMDT90 | RBF: RMDT75 |
|---|---:|---:|---:|---:|---:|
| `igreedy` | 1,00 | **30,5** | 0,57 | 50,2 | **20,4** |
| `cgreedy` | 0,88 | 36,6 | 0,41 | 53,7 | 25,5 |
| dit630@0 | 0,87 | 37,3 | 0,68 | 51,7 | 25,1 |
| unet630@0 | 0,91 | 39,6 | 0,59 | 52,6 | 25,2 |
| old500@0 | 0,85 | 39,8 | 0,73 | **49,9** | 25,8 |
| lin+A500 | 0,83 | 42,0 | 0,25 | 57,8 | 29,7 |
| lin+A100 | 0,71 | 45,0 | 0,23 | 57,3 | 34,1 |
| dit630+A25 | 0,75 | 45,4 | 0,13 | 58,5 | 34,8 |
| Lawnmower | 0,64 | 47,9 | 0,04 | 59,5 | 44,2 |
| Random Walk | 0,45 | 55,4 | 0,08 | 59,6 | 53,1 |

Die Tabelle gewichtet alle 75 Läufe gleich, die doppelte Form zählt also zweimal (`summary.csv`). Mit 24 gleich gewichteten Dichten wie in den Tests (`stats/recovery_by_method.csv`) ändern sich die Anteile um höchstens 0,02 und die Strecken um höchstens 0,5. Bei AK liegen lin+A100 und dit630+A25 dann gleichauf (beide RMDT90 45,3).

Die kernelabhängige Referenz erlaubt keinen direkten Vergleich von RMDT90 zwischen AK und RBF. Bei gleicher Gewichtung der 24 Dichten liegt die RMDT90 für `igreedy` mit AK bei 30,53 [27,08 bis 34,22], für `old500@0` mit RBF bei 49,90 [46,86 bis 52,85]. selfsup@0 gehört mit AK zu den schwächsten Planern (55,2 je Mission). Das Netz ignoriert den gewünschten Start, der Runner passt die Bahn anschließend an.

**Nach Runden gezählt (geprüft, explorativ).** Hier zählt die erste Runde, ab der r ≥ 0,90 bis Runde 12 hält. So viele Runden hat jede Mission abgeschlossen. RMRT90 ist die mittlere, bei 12 begrenzte Rundenzahl über 24 Dichten. „Hälfte erholt“ zählt mindestens 38 der 75 Läufe.

| Verfahren | AK: RMRT90 | AK: Hälfte erholt nach Runde | RBF: RMRT90 | RBF: Hälfte erholt nach Runde |
|---|---:|---:|---:|---:|
| `igreedy` | **6,6** [5,9; 7,4] | 6 | 10,4 [9,7; 11,1] | 12 |
| dit630@0 | 7,8 [6,9; 8,7] | 7 | 10,5 [9,9; 11,1] | 11 |
| old500@0 | 8,2 [7,4; 9,1] | 8 | **10,3** [9,8; 10,9] | 11 |
| lin+A100 | 9,3 [8,6; 10,1] | 10 | 11,6 [11,2; 11,8] | – |
| dit630+A25 | 9,3 [8,4; 10,2] | 10 | 11,7 [11,4; 11,9] | – |
| Lawnmower | 9,5 [8,7; 10,4] | 10 | 11,9 [11,8; 12,0] | – |

Die niedrigsten Mittelwerte haben dieselben Verfahren wie beim Streckenvergleich. Mit einem Limit von 8 oder 10 Runden führt `igreedy` auch bei RBF. Nach zwölf Runden mit AK hat der Lawnmower im Median 62,4 Einheiten und 798 Messungen erreicht, old500@0 dagegen 53,8 und 688. Alle 14 Verfahren und die Sensitivitäten stehen in [Bericht 08, Abschnitt 12](08_rq1_e1_1.md).

**Bestätigung auf CONF25 (E1.6, ungeprüft, 8 Verfahren, 1 200 Missionen ohne CPU-Konkurrenz, [Bericht 08 §9 und §12.7](08_rq1_e1_1.md)):**
Die Rangfolge nach Strecke und Runden repliziert sich eng. Bei AK erreicht `igreedy` P90 = 0,99 (RMDT90 **34,1** [30,1; 38,3], RMRT90 **7,19** [6,39; 8,04]), vor `dit630@0` (0,96 / 37,4 / 7,91), `old500@0` (0,85 / 39,6 / 8,16; 3 vorzeitige Enden auf `conf_ana_poly_complex_900011` bei 55,9–58,8), `lin+A100` (0,79 / 45,3 / 9,40), `dit630+A25` (0,77 / 46,1 / 9,48), `unet630+A25` (0,75 / 46,4 / 9,57), `old500+A25` (0,65 / 48,7 / 10,09) und `lawn` (0,48 / 51,4 / 10,24). Bei RBF liegen `igreedy` (0,52 / **50,2** / **10,29**), `old500@0` (0,67 / 50,7 / 10,47) und `dit630@0` (0,60 / 51,5 / 10,47) eng beisammen, klar vor `lin+A100` (0,28 / 56,4), den `+A25`-Armen (0,21–0,23 / 57,4–57,9) und `lawn` (0,03 / 59,9).

### 3.2 Registrierte Vergleiche (VAL geprüft; CONF25 ungeprüft)

- **dit630+A25 gegen `igreedy` (auf beiden Panels bestätigt)** · Die gepaarte Differenz der begrenzten Strecke beträgt auf VAL +6,83 [1,67 bis 9,08] (RBF) und +10,17 [7,00 bis 18,33] (AK), auf CONF25 +3,67 [0,67 bis 10,67] (RBF, gerichtet p_Holm = 0,00021) und +10,33 [8,33 bis 17,33] (AK, p_Holm = 0,00013). Beide CONF25-Mediane liegen im VAL-Intervall. Auch nach Runden (E1f_R1) sind genau diese beiden Vergleiche bestätigt (+0,67 RBF, p_Holm = 0,0045; +2,00 AK, p_Holm = 0,00020).
- **Übrige registrierte Vergleiche:** Auf VAL keiner signifikant; fünf Positionen haben dort Median 0 und sind gerichtet nicht prüfbar (`p = 1`). Auf CONF25 schlagen bei AK sowohl `lin+A100` (−6,33, gerichtet p_Holm = 0,014) als auch `dit630+A25` (−4,67, p_Holm = 0,014) den Lawnmower, sowie zweiseitig bei RBF `lin+A100` gegen `lawn` (−0,33, p_Holm = 0,012). Da diese Kontraste auf VAL nicht signifikant waren (inkl. S5-Eskalation mit fünf Seeds für `dit630+A25` gegen `lawn` bei AK: −1,2 [−3,2 bis +0,3], p_Holm = 0,77), sind sie nicht über beide Panels repliziert. Zwischen `dit630+A25` und `lin+A100` bleibt auf beiden Kerneln und beiden Panels kein Unterschied nachweisbar (kein Äquivalenzbeleg).

### 3.3 Hilft das Netz oder die Verfeinerung? (VAL explorativ geprüft; CONF25 ungeprüft)

- **Roh gegen verfeinert (auf CONF25 bestätigt, ungeprüft)** · Auf VAL fällt RMDT90 bei allen drei überwachten Netzen ohne Verfeinerung um 4,4–8,0 Einheiten niedriger aus. Auf CONF25 werden alle vier vorab registrierten F1-raw-Tests (`dit630@0` und `old500@0` gegen `+A25`, beide Kernel) bestätigt: −3,33 und −6,67 (RBF) sowie −7,33 und −10,67 (AK), alle p_Holm ≤ 0,00035. Alle vier Planungsfrequenz-Kontrollen K1 (nach Runde 12, AK trotz 2,1–2,8 Einheiten kürzerer Strecke) und K2 (Achsenabschnitt bei D = 45) liegen ebenfalls klar unter null (p_Holm ≤ 0,0020). Den kausalen Beitrag der Neuplanung zu RMDT90 isolieren sie nicht.
- **Roh gegen die Baselines (E1.1e, CONF25-Bestätigung ungeprüft)** · Von zwölf gerichteten RMDT90-Tests (`dit630@0`, `old500@0` gegen `lin+A100`, `lawn`, `igreedy`, beide Kernel) sind **9 bestätigt**: auf RBF schlagen beide rohen Netze `lin+A100` (−2,67 / −6,33) und `lawn` (−5,33 / −7,00, alle p_Holm ≤ 0,0011); auf AK schlägt `dit630@0` `lin+A100` (−6,33) und `lawn` (−17,00), `old500@0` schlägt `lawn` (−12,67), und `igreedy` bleibt vor beiden rohen Netzen (+3,67, p_Holm ≤ 0,018). `ak old500@0 vs lin+A100` ist nur auf CONF25 signifikant (−3,67, `conf_only`), bei RBF gegen `igreedy` bleiben beide Vergleiche `not_confirmed` (0,00 bzw. +0,33). Kein Widerspruch (`contradicted = 0`).
- **Gleiches Rundenlimit (E1.1f, CONF25-Bestätigung ungeprüft)** · Von zwölf gerichteten RMRT90-Tests (E1f_R2) bestätigen sich **9** (beide Netze gegen `lawn` auf beiden Kerneln, beide gegen `lin+A100` auf RBF, `dit630@0` gegen `lin+A100` auf AK, `igreedy` vor beiden Netzen auf AK), 1 ist `conf_only` (`ak old500@0 vs lin+A100`, −1,00, p_Holm = 0,0080), 2 sind richtungslos (RBF gegen `igreedy`). Der Vergleich lässt offen, wie stark die Neuplanung je Strecke beiträgt.
- **Warum schadet die Verfeinerung? (Goodhart-Mechanismus über alle 2 550 Missionen isoliert, explorativ, ungeprüft, [08 §16](08_rq1_e1_1.md), `e1_raw_vs_refined_mechanism/`):** Die naive Erklärung „Selbstfaltung innerhalb einer Runde“ ist widerlegt (`@0` hat sogar `+0,2` bis `+3,2` Pp. mehr Selbstüberlappung innerhalb einer Runde). Stattdessen liegt klassische **Goodhart-Überoptimierung** vor: `+A25` senkt die Ergodizität auf dem unvollkommenen Runden-Ziel `φ_t` zwar um `49–61 %`, zieht die Bahn dadurch aber aus hochunsicheren (`σ`) Regionen heraus zurück in rundenübergreifend bereits besuchte Gebiete. Auf allen `10/10` `(Panel, Kernel, Netz)`-Paaren (`p ≤ 1,2·10⁻⁷`) tastet `@0` deutlich höhere relative Unsicherheit `sd_rel` ab (RBF `dit630`: `0,89` vs. `0,67–0,68`, `+31–34 %`; AK `dit630`: **`1,07–1,10`** über Zufall vs. `0,95–0,98`, `+15–17 %`), senkt rundenübergreifende Wiederbesuche um `−1,9` bis `−4,7` Pp., erhöht Neuabdeckung/m um `+2,9–5,7 %` und liefert `+0,25` bis `+0,85` Nats/m (`+3,3–9,0 %`) mehr gemeinsamen GP-Informationsgewinn (`p ≤ 3,2·10⁻⁴`). Ein Offline-Vergleich sechs alternativer Akquisitionsfunktionen (`acquisition.py`) auf denselben Beliefs zeigt zudem, dass `debt_ucb` bereits der explorationsbreiteste Zielterm ist (`eff_area 43–66 %` vs. `0,5 %` bei `phi_ei` und `28–35 %` bei `phi_lse`/`phi_mi`). E1.4 prüft zusätzlich das volle Init×K-Faktoriell.

### 3.4 Welches Verfahren in welcher Phase?

Rang 1 nach medianem Hellinger-Fehler. **Fett:** Das Intervall des Abstands zum Zweitplatzierten schließt null aus.

| Strecke | AK | RBF |
|---|---|---|
| 5 | Lawnmower | dit630+A25 |
| 10 | **Lawnmower** | **Lawnmower** |
| 15 und 20 | Lawnmower | **`igreedy`** |
| 30 | **`igreedy`** | **`igreedy`** |
| 45 | dit630@0 | old500@0 |
| 60 | **`igreedy`** | dit630@0 |

Kein Netz auf Rang 1 hat an diesen Horizonten ein Abstandsintervall, das null ausschließt. Die Rangfolge ist explorativ und die Intervalle berücksichtigen die nachträgliche Auswahl der beiden Erstplatzierten nicht.

### 3.5 Informationsgewinn

![Informationsgewinn je Runde](runs/e1_1_main_val/analysis/stats/info_gain.png)

- **Maß** · Gemeinsamer Informationsgewinn des Gauß-Prozesses je Längeneinheit in Nats. Bei AK werden alte und neue Beobachtungsorte mit demselben Kernel bewertet, der am Ende der jeweiligen Runde angepasst wurde. Die Rate beschreibt den Gewinn rückblickend unter diesem Modell. Sie kann von der vor der Fahrt erwarteten Information abweichen.
- **Erste Runde:** Alle Verfahren außer dem Random Walk liegen nahe beieinander, bei AK um 22, bei RBF um 33.
- **In der dritten Runde** liegt der Lawnmower mit 9,7 (AK) und 10,8 (RBF) hinter `igreedy` mit 12,9 und 18,6.
- **In Runde 10** liegen die rohen überwachten Netze vor `igreedy` (AK, old500 5,5 gegen 3,9). Die medianen Rundenlängen unterscheiden sich dabei (4,06 gegen 4,88). Bei RBF führt in dieser Runde der Random Walk mit 5,4. Die Raten hängen von der Vorgeschichte ab und liefern keine Rangfolge der Rekonstruktionsqualität.
- **Planungszeit je Runde** · `igreedy` und `cgreedy` rund 0,2–0,3 s, dit630@0 0,39–0,51 s, die U-Nets rund 1 s. Wegen gleichzeitiger CPU-Last entfallen je Verfahren bei RBF 35–37 und bei AK 6–10 von 75 Missionen aus der Zeitbetrachtung.

**Vergleich der Maße (geprüft, explorativ).** Rangkorrelation über die 14 Verfahren mit dem Hellinger-Fehler nach Runde 12, Median über 24 Dichten. Positive Werte stehen für kleineren Fehler bei kleinerer Varianz, größerem Gewinn bzw. größerer Belief-Änderung. Der Gesamtgewinn bewertet alle Messorte mit dem Kernel am Ende von Runde 12. Bei AK kann er von der Summe der Rundengewinne abweichen.

| Maß | RBF | AK |
|---|---|---|
| summierte marginale Varianz | 0,91 [0,88; 0,92] | 0,82 [0,75; 0,86] |
| gemeinsamer Informationsgewinn, gesamt | 0,92 [0,90; 0,94] | 0,57 [0,37; 0,66] |
| summierte Belief-Änderung KL(p_k ‖ p_{k−1}) | −0,37 [−0,49; −0,08] | −0,10 [−0,18; 0,10] |

- **Die KL-Änderung des Beliefs ist kein Gütemaß.** Beim Random Walk ist sie am größten, sein Endfehler gehört zu den höchsten.
- **Varianz und Informationsgewinn** ordnen die Verfahren bei festem RBF-Kernel fast wie der Fehler. Mit AK passt jede Mission ihren eigenen Kernel an. Ohne selfsup und Random Walk bleibt dort beim Informationsgewinn kein klarer Zusammenhang (0,21 [−0,06; 0,36]).
- **Information senkt den Fehler nicht sofort.** Nach Runde 1 steigt KL(Wahrheit ‖ Belief) mit RBF bei `igreedy` im Median von 1,14 auf 1,70, obwohl die Varianz auf 46 % fällt.
- **Hellinger-Rückgang pro Sekunde Planung** · Unter den adaptiven Verfahren ohne selfsup führt `igreedy`, insgesamt der Lawnmower. Mit AK liegen die Raten bei rund 0,008–0,012 je Sekunde, wenn auch Pfadaufbereitung, simulierte Messung und Belief-Update einschließlich Kernel-Fit zählen. Die Zeitstichprobe deckt bei AK alle 24 Dichten ab, bei RBF je Verfahren nur 14–15. Der Vergleich ist deskriptiv.
- **CONF25 (E1.6, ungeprüft, 8 gemeinsame Verfahren, 0 konkurrierende Missionen, alle 25 Dichten):** Alle 12 auf VAL zutreffenden beschreibenden Aussagen aus `statements.csv` treffen auch auf CONF25 zu; zusätzlich ist bei AK die Korrelation des Gesamt-Informationsgewinns mit geringerem Endfehler auf CONF25 positiv (`+0,36 [+0,12; +0,57]` vs VAL `+0,13 [−0,21; +0,38]`). Varianz (`rbf +0,81`, `ak +0,60`) und RBF-Gesamtgewinn (`+0,86`) replizieren sich eng; bei der Belief-Änderung schließt die untere KI-Grenze weiter keinen positiven Zusammenhang ab (`rbf +0,02 [−0,17; +0,17]`, `ak −0,05 [−0,17; +0,12]`, kein Unabhängigkeitsbeweis). Der Hellinger-Rückgang je Planungssekunde (ohne Konkurrenz auf allen 25 Dichten) bestätigt die Reihenfolge (`lawn` 1,79 / 1,21, `igreedy` 0,142 / 0,153, `lin+A100` 0,095 / 0,107, `dit630@0` 0,086 / 0,097, U-Nets 0,035–0,044); mit AK-Update liegen wieder alle acht Verfahren eng zusammen (0,0108–0,0140 je Sekunde).

- **Archiv-Replay E1.2 (`127 550` Runden über 9 kanonische Archiv-DBs, deskriptiv, ungeprüft, [Bericht 08 §14](08_rq1_e1_1.md)):** Alle drei qualitativen Befunde gelten durchgängig über alle 11 Datensätze (E1.1, E1.6, 2D-Budgets `L = 4/5/6,1`, `stress_active` mit 126 OOD-Formen, 2D-`dice6`-Hindernisse sowie 3D-Ebene mit/ohne `dice6`; `max |ΔRMSE| = 1,91·10⁻⁵`): summierte Varianz korreliert überall positiv mit Hellinger (`+0,20` bis `+0,92`), `KL(p_t ‖ p_{t−1})` nirgends positiv (`−0,67` bis `0,00`), und `E_truth` entkoppelt von `H` (`−0,11` bis `+0,53`). Die quantitativen Abweichungen zum blinden E1.1 bei `D = 20` (`+0,018` bis `+0,076` bei `L = 6,1`) erklären sich aus dem Runden-Nachlauf (`lag_D ≈ 2–5`) und der `thin(64)`-Messdichte-Verzerrung (`8,4` bis `30,5 obs/m` im Archiv vs. exakt `12,80 obs/m` unter P5).

### 3.6 Wie ergodisch sind die gefahrenen Bahnen? (VAL geprüft, explorativ; CONF25 ungeprüft)

Median von E_truth nach Bogenlänge bei D = 60 über 24 VAL- bzw. 25 CONF25-Dichten (AK `old500@0` auf CONF25: 24 Dichten wegen drei vorzeitiger Enden). Punktmittel weichen in den Medianen um höchstens 2 % ab.

| Verfahren | VAL RBF | VAL AK | CONF25 RBF | CONF25 AK |
|---|---:|---:|---:|---:|
| old500@0 | **7,5** | **3,0** | 8,9 | **2,9** |
| unet630@0 | 8,8 | 3,9 | – | – |
| dit630@0 | 10,4 | 4,2 | 10,5 | 4,7 |
| lin+A100 | 8,2 | 4,4 | **8,2** | 4,7 |
| dit630+A25 | 10,0 | 4,6 | 10,9 | 4,9 |
| `igreedy` | 23,3 | 11,9 | 25,7 | 11,0 |
| Lawnmower | 14,1 | 14,1 | 15,5 | 15,5 |

Je Dichte wurde die Rangkorrelation zwischen E_truth und H bei D = 60 berechnet. Über alle 14 VAL-Verfahren beträgt der Median 0,32 [0,27 bis 0,36] (RBF) und 0,16 [−0,02 bis 0,32] (AK; ohne selfsup unter den ergodischen Planern 0,24 und 0,27). Über die **acht gemeinsamen Verfahren** beider Panels (`rank_agreement_shared.csv`, ungeprüft) bleibt sie schwach: VAL RBF 0,15 [0,04; 0,24] / AK 0,02 [−0,43; 0,17] gegenüber CONF25 RBF 0,14 [0,07; 0,33] (n = 25) / AK 0,14 [0,07; 0,26] (n = 24). In den gerichteten CONF25-Tests zu `log E_truth(60)` (mit konservativer `p1`-Regel wegen `ak old500@0`, [Bericht 08 §9.4](08_rq1_e1_1.md)) werden alle 7 vollständigen VAL-signifikanten Unterschiede bestätigt (`dit630@0` und `old500@0` bei RBF Faktor 0,43 bzw. 0,34 gegen `igreedy` und 0,68 bzw. 0,53 gegen `lawn`; `dit630@0` bei AK 0,36 gegen `igreedy` und 0,28 gegen `lawn`; alle p_Holm ≤ 1,3·10⁻⁶). Für AK bleibt `igreedy` ein starker Ausgangspunkt für die Rekonstruktion; die überwachten Netze decken die wahre Verteilung nach E_truth deutlich besser ab.

### 3.7 Wie sicher ist das?

| Aussage | Sicherheit | Grund |
|---|---|---|
| `igreedy` schlägt dit630+A25 | hoch (CONF25 ungeprüft) | registriert, beide Kernel, auf VAL geprüft und auf CONF25 gerichtet und nach Runden bestätigt (Ergebnisprüfung E1.6 offen) |
| kein nachgewiesener Vorteil von dit630+A25 gegen lin+Adam; gegen Lawnmower inkonsistent | mittel | auf beiden Panels kein Unterschied gegen `lin+A100` (RBF stark zensiert); gegen `lawn` bei AK auf CONF25 signifikant, auf VAL (3 und 5 Seeds) nicht |
| rohe Netze besser als `+A25` (F1-raw) | hoch (CONF25 ungeprüft) | alle 4 vorab registrierten Tests auf CONF25 bestätigt (p_Holm ≤ 0,00035), alle 4 K1/K2-Kontrollen stützen H (Ergebnisprüfung E1.6 offen) |
| rohe Netze besser als Lawnmower und meist besser als lin+A100, bei AK hinter `igreedy` | mittel bis hoch (CONF25 ungeprüft) | 9/12 RMDT90- und 9/12 RMRT90-Tests auf CONF25 bestätigt (0 Widersprüche; Ergebnisprüfung E1.6 offen) |
| Ergodik und Rekonstruktion fallen auseinander | hoch (CONF25 ungeprüft) | 7/9 vollständige `log E_truth(60)`-Kontraste bestätigt, 8-Verfahren-Rangkorrelation auf beiden Panels ≤ 0,15 (`ak old500@0` 24/25 Dichten) |

**Offen** bleiben die unabhängige Ergebnisprüfung von E1.6 (#69/#100/#110) sowie die Läufe E1.4 (Prior und Verfeinerung), E1.5 (Hindernisse), E1.7 (Stressformen), E1.8 (GP-Informationsplanung) und die Sensitivitäten S1–S4 und S6–S8. Die [Implementierung von E1.8](reviews/e1_8_implementation_r1.md) ist freigegeben. Der Lauf folgt nach V3.

## 4 RQ2 · Wert des gelernten Priors

[Hauptauswertung](10_rq2_prior.md) und [Fehleranalyse](09_e2_7.md) sind geprüft. Das Ziel ist hier bekannt. Es gibt keine Hindernisse. Die Auswahl minimiert E_arclen ohne Ausschluss von Grenzverletzungen. Bei Vergleichen nach E_param wird derselbe Gewinner ausgewertet.

### 4.1 Qualität nach Startprojektion ohne Optimierung (geprüft)

| Netz, eine Bahn | gegen reflektierten Strahl, VAL / CONF25 | gegen `tsp_fill`, VAL | gegen `tsp_fill`, CONF25 |
|---|---|---|---|
| dit630 | 0,08 / 0,07 | 0,78 [0,61; 1,29] | 1,22 [0,77; 1,98] |
| unet630 | 0,09 / 0,07 | 1,09 [0,72; 1,32] | 1,37 [0,93; 1,83], p_Holm = 0,044 |
| old500 | 0,16 / 0,18 | **1,69** [1,02; 2,70] | **2,34** [2,13; 3,24] |

Die Tabelle zeigt Fehlerfaktoren für E_arclen. Unter 1 ist das Netz besser. Der Strahlvergleich ist explorativ. Gegen `tsp_fill` gilt F2a mit drei zweiseitigen Tests pro Panel. Bei unet630 enthält das Medianintervall trotz p_Holm = 0,044 die 1. Bei old500 beträgt p_Holm auf VAL 0,006 und auf CONF25 0,000066. dit630 liegt auf beiden Formsätzen im Median bei etwa 45 × R*. Die Startprojektion ist Teil des Vergleichs. Bei old500 sind danach je 69 von 75 Einzelbahnen zulässig, bei `tsp_fill` 74 bzw. 72, bei dit630 und unet630 je 75. Die Werte vor der Projektion sind in Bericht 10 separat gekennzeichnet.

### 4.2 Schnellere Konvergenz

- **Der registrierte Endpunkt trennt die Verfahren kaum.** Bei N = 16 erreichen auf CONF25 mit Adam 30/75 dit630-Läufe und 0/75 Strahlenfächer 1,5 × R*. Von den 30 Treffern fallen 21 auf Schritt 1 000 und erhalten denselben Iterationswert wie ein Ausfall. Der Median der Iterationsdifferenz beträgt in allen neun F2b-Vergleichen auf beiden Panels null. Damit fehlt die Richtung für einen einseitigen Bestätigungstest. (geprüft) **Plan-P9-Referenzhülle (`e2_reference_hull/`, ungeprüft, [Bericht 10](10_rq2_prior.md)):** Die globale Synthese aller vergleichbaren Läufe zeigt, dass `dit630` selbst nach **3 000 Adam-Schritten** (`R_frozen`, 4/16 Neustarts = 25 %) die meisten Referenzminima stellt (`60–61 %` bei `E_arclen`, `75–85 %` bei `E_param`). Bei `E_param` unterbietet kein Standardlauf `R_frozen` (`0/150`), bei `E_arclen` `16/75` Zellen je Panel (6 der 7 tiefsten Unterbietungen auf `organic` durch `tsp_fill`/`old500`, bis `0,255×`). Unter dem ursprünglichen `8×1000`-Budget (`R_1000`) wäre F2b (`1,5×R*`) klar signifikant gewesen (`−333,3` Schritte, `p_Holm = 0,00050`); das strengere `16×3000`-Upgrade sättigt `1,5×R*`, während der `2,0×R*`-Vorsprung von `dit630` gegen `ray` unter jeder Referenzdefinition (`R_1000`, `R_frozen`, `R_hull`) stabil bleibt (`p_Holm ≤ 0,0043`) und gepaarte Kreuzverhältnisse strikt referenzinvariant sind (`max |Δ| = 1,78·10⁻¹⁵`).
- **Feste Schrittzahl mit Adam** · dit630 gegen `tsp_fill`, jeweils der Sieger aus 16 Kandidaten. Geprüfte explorative Fehlerverhältnisse mit 95-%-Intervallen und unbereinigten zweiseitigen p-Werten.

| Schritte | VAL, E_arclen | CONF25, E_arclen | CONF25, E_param |
|---:|---|---|---|
| 25 | 0,68 [0,52 bis 0,77] | 0,71 [0,58 bis 0,99], p = 0,055 | 0,73 [0,60 bis 0,86], p = 0,0115 |
| 100 | 0,73 [0,62 bis 0,87] | 0,76 [0,65 bis 1,01], p = 0,063 | 0,70 [0,56 bis 0,90], p = 0,001 |
| 1 000 | 0,86 [0,68 bis 0,96] | 1,02 [0,88 bis 1,13], p = 0,79 | 0,86 [0,66 bis 1,13], p = 0,15 |

- **TSVEC** wurde bei N = 16 als gekoppelter Schwarm mit β = 1 im späten Verlauf schlechter. Die Neumessung E2.1-T (explorativ, [geprüft #119](reviews/e2_1t_result_review_r1.md)) zeigt: Ob der Prior hier hilft, hängt an der Kopplung. Gekoppelt mit β = 100 ist dit630 nach 100 Schritten schlechter als tsp_fill (CONF25, E_arclen: Faktor 2,31 [1,80 bis 2,54]), mit 16 unabhängigen Kandidaten (β = 1) besser (0,73 [0,63 bis 0,87]). Gegen den ungekoppelt stärksten konventionellen Start (Strahlen, Netz old500) bleibt bei E_arclen nur der Vorteil nach 25 Schritten (0,45 [0,37 bis 0,49]), nach 100 Schritten ist keiner mehr gesichert (bei E_param bleibt dort 0,59 repliziert; Skript und Befehl in 09_e2_7.md).
- **Verhindert der Prior Fehlschläge?** Nicht nachgewiesen. Die registrierte Rettungsquote wurde auf CONF25 nicht bestätigt (p_Holm = 1). (geprüft)

![RQ2 Anytime-Konvergenz, Metrikkonflikt und gemessene Laufzeit](section7a_seed_rq2_figures/fig_rq2_anytime_and_time.png)

### 4.3 Rechenzeit (zehn VAL-Formen, je ein Start, beschreibend, geprüft)

- Für 16 Bahnen ohne Verfeinerung braucht dit630 im Median 0,36 s, die U-Nets 0,83–0,84 s. Die Messung nach Aufwärmen enthält Zielaufbereitung, Projektion und Auswahl.
- Mit 100 Adam-Schritten liegen die Medianzeiten von dit630 (0,69 s) und `tsp_fill` (0,68 s) nahe beieinander. Der gepaarte E_arclen-Faktor beträgt 0,67 [0,44 bis 1,09], mit niedrigerem Fehler für dit630 auf 7 von 10 Formen.
- dit630 mit 100 Schritten braucht etwa die halbe Zeit der Strahlen mit 500 Schritten (0,69 gegen 1,42 s). Der E_arclen-Faktor beträgt 0,77 [0,47 bis 1,20], mit niedrigerem Fehler auf 6 von 10 Formen. Eine Zeitersparnis bei gleicher Zielqualität ist damit nicht belegt.
- Für dieselben nach E_arclen ausgewählten Bahnen beträgt der E_param-Faktor gegenüber `tsp_fill` 0,54 [0,31 bis 1,27], gegenüber den Strahlen 0,19 [0,12 bis 0,27]. Auf allen zehn Formen ist E_param im zweiten Vergleich kleiner. Diese deskriptive Auswertung zweier fester Budgets misst keine Zeit bis zu einer vorgegebenen Fehlerschwelle.
- **Plan-P10-Validierung, Sun-Amortisation und RQ2.3-Äquivalenzanteile (explorativ, ungeprüft, [10_rq2_prior.md](10_rq2_prior.md), `plan_gaps_audit/`):** Die alte proportionale Zeitverteilung (`K/500 · t(500)`) scheitert an P10 (`30/144` Zellen ≤ 15 %, bis 88 % Fehler bei `K = 25`), und selbst lineare `0→500`-Interpolation verfehlt `15 %` auf `7/96` Zellen (u. a. `adam tsp_fill K=100` `−20,3 %`, `sun N=1 K=25` bis `−19,9 %`), sodass gemäß P10 gemessene Stützpunkte maßgeblich bleiben. Bei langsamem Löser (**Sun FM-Stein**, `17,1–17,5 s` für 500 Schritte) amortisiert sich die `0,36 s`-Inferenz von `dit630` voll: `dit630@25` (`1,20 s`) schlägt `ray@100` (`3,38 s`, 0,36× Zeit, `E_arclen 0,28`, 10/10) und `tsp_fill@100` (`3,70 s`, 0,33× Zeit, `E_arclen 0,56`, 10/10), `dit630@100` (`3,95 s`) schlägt `tsp_fill@500` (`17,14 s`, 0,23× Zeit, `E_arclen 0,55`, 8/10). Beim RQ2.3-Äquivalenzanteil (`|log(E_Netz/E_Basis)| < log 1,1`, CONF25 `N = 16`, `E_arclen`) gewinnt `dit630` gegen `ray` bei Adam 25–100 auf **100 %** (`25/25`, `0 %` äquivalent; bei Adam 1 000 `92 %` besser / `8 %` äquivalent), gegen `tsp_fill` bei Adam 25–100 auf **60–64 %** (`16–20 %` äquivalent, `20 %` schlechter) und bei Adam 1 000 auf `36 %` (`24 %` äquivalent, `40 %` schlechter).

### 4.4 Glattheit (geprüft; P12-Nachprüfung physikalische Geschwindigkeit & Randkontakte ungeprüft)

- Für denselben dit630-Kandidaten vor und nach Verfeinerung (N = 1) steigt der Ruck nach Bogenlängen-Resampling auf das 2,0- bis 2,2-Fache bei Adam, 2,2- bis 2,3-Fache bei TSVEC (je 1 000 Schritte) und 1,8- bis 1,9-Fache bei Sun (600 Schritte). Alle drei F2c-Tests pro Panel haben p_Holm < 10⁻⁶.
- Nach 25 Adam-Schritten sind es rund 7 % mehr, nach 100 bereits 35–40 % (explorativ). In Parameterzeit ist nach 1 000 Adam-Schritten kein Anstieg nachweisbar. Die normierte Fahrzeit bleibt konstant, die Pfadlänge ändert sich.
- **Physikalische Skalierung bei konstanter Geschwindigkeit `v = 1` (`acc_phys = acc_const/L²`, `jerk_phys = jerk_const/L³`) und Randkontakte (explorativ, ungeprüft, `plan_gaps_audit/`):** Die Pfadverlängerung (`L³ ≈ 1,41–1,64×`) erklärt über die Hälfte des `2,0–2,3×`-Anstiegs bei fester Dauer `T = 1`, aber ein echter physikalischer Rauheitsanstieg bleibt bei voller Verfeinerung bestehen: bei **Adam 25** ist `jerk_phys = 0,97` (`acc_phys 0,98–0,99`, kein physikalischer Verlust), bei **Adam 1 000** `1,20–1,37×` (`acc_phys 1,10–1,15×`, `curvature_p95 1,64–1,88×`), bei **TSVEC 1 000** `1,26–1,34×`, bei **Sun 600** `1,39–1,40×` (und nur bei Sun zusätzlich `jerk_param = 1,81–1,95×`, da Wegpunkte statt Kontrollpunkte optimiert werden). Adam und TSVEC erreichen bei `K ≥ 100` `100 %` Zulässigkeit (`0,00` Randpunkte `< 0,01` zum Rand vs. `94,7–98,7 %` roh S1 und `96,0–98,7 %` bei Sun 600); gekoppeltes `TSVEC β = 100` (`N = 16, K = 1 000`) treibt `curvature_p95` der überwachten Netze auf `101–118` (≈ 3× Adam).

### 4.5 Wann ergibt der Prior Sinn?

| Situation | Empfehlung |
|---|---|
| wenige Adam-Schritte (25–100), Ziel bekannt | dit630 neben `tsp_fill` prüfen. Der Vorteil gegenüber Strahlen ist deutlich, gegenüber `tsp_fill` bei E_arclen auf CONF25 unsicher. |
| 1 000 Adam-Schritte | `tsp_fill` als netzfreie Vergleichsmethode beibehalten. Gegen dit630 ist auf CONF25 weder Überlegenheit noch Gleichwertigkeit belegt. |
| kleine entfernte Nebenspitze | Bei Nebenmasse 0,10 und Adam 100 verfehlt dit630 den Modus in 0/36 Fällen, `tsp_fill` in 35/36. Beide mittleren Energien sind bei `tsp_fill` niedriger. Das sind Rotationen einer künstlichen Form. |
| U-Nets statt dit630 | Bei N = 16 kostet die Erzeugung einschließlich Projektion und Auswahl gut doppelt so viel Zeit. Aus einzelnen Checkpoints folgt keine Architekturentscheidung. |

**E2.6 ODE-Schritte und Poolgröße (VAL, ungeprüft, [10_rq2_prior.md](10_rq2_prior.md), `e2_main/steps_val/`):** In der präregistrierten Familie `F-STEP` (`16` vs. `100` Euler-Schritte, `N = 16`, Adam `K = 25`, Marge `1,10`) ist `unet630` bestätigt (`1,031× [1,001; 1,091]`, `p_Holm = 0,00722`), `dit630` knapp verfehlt (`1,080× [1,019; 1,114]`, `p_Holm = 0,101`) und `old500` klar verfehlt (`1,155×`, `p_Holm = 0,911`). 4 und 8 Schritte brechen stark ein (`2,32–3,47×` bzw. `1,51–1,76×`), während **32 Schritte** die Lücke zu 100 Schritten vollständig schließen (`0,980–1,019×`). Bei der Poolgröße (`N ∈ {1, 4, 16, 64}`) tritt weder roh noch bei `K = 25` eine Sättigung unterhalb von `N = 64` auf (`N = 16` noch `1,07–1,19×` über `N = 64` bei `E_arclen`, bei `E_param` nur `1,024–1,029×` für `dit630`/`unet630`). **Timing-Audit:** Alle Qualitätskurven von E2.6 sind bitidentisch zu E2.1 (`max |Δ| = 0,0`), aber `e2_6_time_val` war durch Windows-WDDM-VRAM-Paging im 4-Slot-Cache von `run_prior_quality.planner` verzerrt (`max/min` bis `28×`); alle vier übrigen kanonischen Zeitläufe (`e2_2t_time_val`, `e6_2_time_val`, `e2_7_time_conf_*`) sind sauber (`≤ 1,38×`), und eine saubere ~5-min-Neumessung (`time_e26_steps_clean.py`) ist vorbereitet. **Offen** bleiben fremde Formen und Hindernisse (**E2.3**, `e2_3_ood` läuft aktuell in `gpu_sequence.ps1`).

### 4.6 Neue Varianten (W6, [Bericht](11_w6_varianten.md), [Review](reviews/w6_review_r1.md))

- **V1, bester von 16 Kandidaten**, senkt E_arclen nach Startprojektion auf CONF25 auf das 0,49- bis 0,56-Fache. Die registrierte Nichtunterlegenheit bei zeitbasiertem Schrittbudget scheitert für alle drei Netze (auch mit dem schnelleren V2-Sampler `v1_conf_c1`, ungeprüft: 1,48–1,68× bei den U-Nets trotz nur 2,6–4,8 % Aufrundung; `dit630_c1` 1,12 bei K = 50 gegen 0,68 bei K = 25 für K′ = 34,4). E_param spricht explorativ für 16 Kandidaten. V1 ist nach der vorab festgelegten Regel nicht angenommen.
- **V2, billigere Inferenz (CFG 1 + gecachte Konditionierung, ungeprüft):** **Für alle drei Netze auf CONF25 und VAL angenommen (`accept_v2 = True`).** Bei N = 16 sinkt die Rohzeit auf 0,291× (`old500`, `unet630`: 0,229 vs. 0,786–0,787 s) bzw. 0,562× (`dit630`: 0,189 vs. 0,337 s; alle ≤ 0,60). Fließt die gesparte Zeit abgerundet in zusätzliche Adam-Schritte (K = 200 bzw. 75 statt 25; 4,6–12,8 % kürzer als Original), fällt E_arclen auf **25/25** CONF25-Dichten auf Faktor **0,187 [0,159; 0,215]** (`old500_c1`), **0,582 [0,508; 0,627]** (`dit630_c1`) und **0,325 [0,266; 0,335]** (`unet630_c1`, alle p_Holm = 8,9·10⁻⁸; auch gegen gecachtes CFG 2 auf 25/25 Dichten 0,297–0,582). Äquivalenz bei festem K = 25 (V2a, ±5 % / ±10 %) ist auf CONF25 nicht belegt: `old500_c1` ist konsistent besser als CFG 2 (0,836), während CFG 2 bei multimodalen GMMs hilft (`dit630` 1,700, `unet630` 1,397; unter V2b auf allen 6 GMMs überkompensiert, max. 0,738). **Metrikvorbehalt:** Bei E_param verschlechtert sich `unet630_c1` durch 200 E_arclen-Adam-Schritte (CONF25 1,147 [1,053; 1,339], VAL 1,261).
- **V3, Lenkung durch den Belief:** **offen**, freigegeben, wartet in `gpu_sequence.ps1` nach E1.5.
- **Reserve #4, adaptive Abbruchregel (`< 1 %` Abfall je 5 Schritte, ungeprüft, [10_rq2_prior.md](10_rq2_prior.md), `e2_early_stopping/`):** Für **Adam-SVGD widerlegt** (`0/14` Zellen bei `K = 100/500`, `0/20` im `τ`-Sweep): Adam nutzt `76–87 %` der Iterationen (`93–97 %` Wanduhrzeit), frühe Aufwärm-Plateaus verursachen bei naiven Starts `3,3–3,9×` Fehlabbrüche (exakte 5-Schritt-CPU-Kontrolle: `9/10` identisch zum Checkpoint-Raster), und gelernte Priors stoppen nicht früher als naive Starts. **Positiver Kontrast:** Eine kostenlose Monotonie-/Best-so-far-Wache rettet gekoppeltes `TSVEC β = 1` vor der Spätdrift (`0,18–0,38×` Endfehler auf `92–100 %` der Zellen bei `7–11 %` der Iterationen).

## 5 RQ3 · Frühere Aussagen im Test

Die [Evidenzkarte](01_evidence_map.md) enthält Quellen und Einschränkungen zu C1–C31. [Bericht 05](05_rq3_reanalysis.md) dokumentiert die geprüften explorativen Archivanalysen. Ergebnisse aus anderen Protokollen sind als indirekte Evidenz markiert. Offene Aussagen zählen nicht als bestätigt.

| Nr. | Aussage | Urteil | Begründung |
|---|---|---|---|
| C1 | unet630 und dit630 mit 25 Schritten schlagen lintsvec mit 500 auf 30 % kürzeren Bahnen | **abgeschwächt** | Im Archiv sind die Bahnen 30,5 % bzw. 21,0 % kürzer. Nach Kürzung auf gemeinsame Strecke bleibt der Vorteil für unet630, für dit630 ist er unsicher. Keine Neuplanung. |
| C2 | unet630 ist bestes Verfahren auf 126 Stressformen | **abgeschwächt** (Nachtrag ungeprüft) | Im GT-Archiv `stress_L40_with_isvgd` stimmt das Mittel (2,096) und `unet630` schlägt `dit630`/`lintsvec_full` über alle 7 Familien (auch gleichlang gekürzt). Gepaart ist aber kein Vorteil gegen `smc` belegt (`Δ = +0,014`, 61/126 Formen, 3/7 Fam.; gleichlang `p = 0,073`), und gegen `linadam_full` kreuzt das 7-Fam.-KI null (`p_Holm = 0,081`). |
| C3 | Ohne Optimierung 15-mal besser | **abgeschwächt** | Faktor 15 im Fünf-Runden-Archiv gegenüber unoptimierten Strahlen. Dort schlägt unet630 auch `tsp_fill`. Bei einer einzelnen S1-Bahn in F2a ist kein Netzvorteil gegen `tsp_fill` nachgewiesen. |
| C4, C5 | lintsvec-Vorsprung ist ein Budget-Artefakt | **abgeschwächt** | Die Fahrstrecke beeinflusst das Ergebnis. Bei L = 5 widersprechen sich s14 und budget5, die Ursache ist nicht isoliert. |
| C6 | Netze schlagen bei L = 4 alle Baselines in allen drei Maßen | **widerlegt** als pauschale Aussage | hält im gepaarten Vergleich nicht |
| C7 | unet630 schlägt old500 klar | **abgeschwächt** | Ein Vorteil in s7 überträgt sich nicht verlässlich auf die Stressarchive. In E1.1 ist bei RMDT90 kein Unterschied nachweisbar. |
| C8 | old500 ist das beste U-Net | **nicht prüfbar** | Die ursprüngliche Modellauswahl ließ sich laut E3.5 nicht nachprüfen. old500 bleibt die gesetzte Referenz. |
| C9 | 16 ODE-Schritte reichen | **bestätigt für `unet630`, differenziert in E2.6 (ungeprüft)** | Phase 0: `+9,3 %` Fehler für `dit630` (`338` vs. `2 094 ms`). Präregistriertes E2.6 (`F-STEP`, `N = 16`, Adam 25, Marge `1,10`): `unet630` bestätigt (`1,031×`, `p_Holm = 0,0072`), `dit630` knapp verfehlt (`1,080×`, `p_Holm = 0,101`), `old500` verfehlt (`1,155×`, `p_Holm = 0,911`); 4–8 Schritte brechen ein (`1,51–3,47×`), 32 Schritte schließen die Lücke (`0,98–1,02×`). |
| C10 | selfsup ist am schnellsten, hat die beste Rohenergie und ignoriert den Start | **teilweise gestützt** | Die Phase-0-Zeit und der Rohvergleich gelten im damaligen Protokoll. In E2.1 und E2.5 verfehlen alle 75 S0-Einzelbahnen je Panel die Zulässigkeit. Die Startprojektion verändert den Vergleich. |
| C11 | Nur dit630 verbessert die Flächenabdeckung durchgehend | **im Phase-2-Archiv bestätigt, allgemein abgeschwächt** (Nachtrag ungeprüft) | Auf 24 gemergten VAL-Dichten in `phase2_pilot.csv` schlägt `dit630` `linear` bei `swept06` in 6/6 Zellen (`p_Holm ≤ 0,0047`) und bei `E_truth` in 2/2 Sun-Zellen (`p_Holm ≤ 0,0055`). Protokollmängel (wahrheitsbedingter Start, ungepaartes Rauschen, `n = 1`); im sauberen blinden E1.1/E1.6 kein Rekonstruktionsvorteil. E1.4 prüft alle drei Löser sauber. |
| C12 | old500 hat schlechteres E_truth als Strahlen | **teilweise gestützt** (Nachtrag ungeprüft) | In Phase 2 auf `ak/tsvec`, `rbf/tsvec` und `rbf/adam` bestätigt (`p_Holm ≤ 0,0025`), kehrt sich aber bei `ak/sun` um (`old500` besser, `−1,04`, `p_Holm = 0,0023`). In E1.1 bei D = 60 ist `old500+A25` auf RBF +17 % höher, unverfeinert auf AK −41 % niedriger. |
| C13 | selfsup hat das beste mittlere E_truth und schlechtere Beliefs | **abgeschwächt** (Nachtrag ungeprüft) | Auch in Phase 2 nur in 4/6 Zellen (nicht Sun) niedrigstes `E_truth`-Mittel und 0/6 Holm-sig. gegen `linear`; bei `belief_rmse` in 6/6 Zellen signifikant hinter `dit630` (`p_Holm ≤ 0,0039`). In E1.1 (D = 60) auch bei `E_truth` nicht führend. |
| C14 | E_param und E_arclen ordnen Bahnen verschieden | **bestätigt** mit Einschränkung | Rangkorrelation je Form für dit630 im Median 0,25. Die Zahl hängt vom Lauf ab |
| C15, C16 | Faktor sechs bei Adam, Gewichtungseffekt bei TSVEC | **bestätigt im jeweiligen Archivlauf** | Bei Adam β = 100 nach 300 Schritten Faktor 5,76 für dit630 gegenüber Random Walk. TSVEC β = 1 nach 150 Schritten zeigt die Gewichtungsabhängigkeit. |
| C17 | unet2 holt dit630 früh im Training ein | **abgeschwächt** | im gepaarten Vergleich bleibt ein kleiner Nachteil, nur ein Trainingslauf |
| C18 | Bei gleicher Rechenzeit gewinnt kein Netz gegen lintsvec | **abgeschwächt (Längen-, Metrik- & Zeitartefakt, ungeprüft)** | Direkte Prüfung auf allen `3 600` AK-Läufen in `sweep.db` ([05](05_rq3_reanalysis.md), `teachers_c18_c30/`): Bei gleicher historischer Planungszeit fährt `lintsvec` auf `24/24` Dichten `+7,6` bis `+11,5 m` länger (`32,9–33,4` vs. `24,3–25,5 m`). Nach Kürzung auf gleiche Länge schlagen `unet630@0` (`−1,95`, `p_Holm = 2,0·10⁻⁵`) und `dit630@0` (`−1,47`, `p_Holm = 9,7·10⁻⁴`) `lintsvec@500` im `E_truth`. Bei `belief_rmse` und decodiertem Hellinger liegt `lintsvec` zeitgleich nirgends vorn (`selfsup@0` schlägt es in allen 3 Maßen, `p_Holm ≤ 2,2·10⁻⁴` für `E`/`RMSE`; mit moderner V2-Zeit `0,95 s` liegt `dit630@0` bei `belief_rmse` vorn, `p = 0,021`, und schlägt `linadam@100`, `p_Holm = 1,7·10⁻⁴`). |
| C19, C20 | Der gelernte Start hilft nur früh, für diffuse Ziele ist er nutzlos | **abgeschwächt (saubere Netz-Missionen widersprechen pauschaler Form, ungeprüft)** | In lintsvec-Missionen liegen 52–79 % diffuse Runden vor. Der Nachtrag auf allen `3 300` sauberen E1.1/E1.6-Netzmissionen ([08 §15](08_rq1_e1_1.md)) zeigt zwar `71–77 %` diffuse `G0`-Runden, aber gerade dort schlägt `dit630@0` `dit630+A25` auf allen 4 Zellen (`p ≤ 0,0067`), und in späten AK-Runden (`r = 7–11`) schlagen `dit630@0` und `dit630+A25` `lin+A100` auf VAL und CONF25 (`p ≤ 0,016`). |
| C21 | Löser zeigen starke Initialisierungsempfindlichkeit (`η²` bis `0,95`) | **bestätigt mit `n = 8`-Vorbehalt (ungeprüft)** | Exakte Reproduktion über `7 920` Läufe (`rq3_c21_c27/`, `max |Δ| ≤ 1,1·10⁻¹⁶`): `mmd` (`0,954`), `kernel_erg` (`0,941`), `fourier_gd` (`0,904`), `svgd` (`0,832`), `sun_stein` (`0,804`) stark init-abhängig; `fourier_gn` (`0,472`), `tsvec` (`0,599`), `sun_sinkhorn` (`0,376`) stabiler (`0–0,11 %` Ausfall). Ausfälle konzentrieren sich auf `extreme`-Starts. |
| C22 | Informierte Starts reduzieren Iterationszahl bis zur Schwelle | **abgeschwächt (Zensierungsbias, ungeprüft)** | Historische Erfolgs-Mediane ignorierten gescheiterte Läufe (Bias `150–700` Schritte bei `extreme`). Korrekt bei `1 000` rechtszensiert (`RMIT1000`) beschleunigen informierte Starts alle 9 Löser (`6–8/8` Ziele besser, `p_raw ≤ 0,031` für 8/9 Löser; bei `n = 8` Zielen liegt das Holm-Minimum über 9 Löser bei `0,0703`). |
| C23, C24 | Sun profitiert von CFM, Verfeinerung kostet Glattheit | **präzisiert (Pfadlängen-Skalierung `L⁴` & `n = 3`, ungeprüft)** | Direkte Reproduktion (`rq3_c21_c27/`): Bei `Sun 600` (`r1`, 24 Dichten) senkt `cfm_svgd` die Ergodizität auf `0,44×` (`p_Holm = 7,2·10⁻⁷`), der rohe Glattheitsanstieg (`1,67×`) verschwindet aber nach `L⁴`-Normierung (`0,97×`, `p_Holm = 0,58`). Bei `Adam B-Spline` (`v6cont2`) ist `cfm_adam` auch roh glatter (`0,87×`). `W5`-Sweep basiert nur auf `n = 3` Zielen und schrumpfender Pfadlänge. |
| C25 | iSVGD bringt keinen Gewinn | **bestätigt (inkl. 126 Stressformen, ungeprüft)** | Auch auf 126 Stressformen (`stress_L40_with_isvgd.db`, `rq3_open_claims/`) kein Vorteil (`p ≥ 0,79`). |
| C26 | TSVEC driftet, Adam bei 1 000 Schritten ist eine hinreichende Referenz | **abgeschwächt** | Die späte Verschlechterung betrifft hier den gekoppelten TSVEC-Schwarm mit β = 1. Auf fünf Formen findet 8 × 6 000 gegenüber 16 × 3 000 Adam-Schritten im Median 5,6 % bzw. 16,1 % niedrigere Werte für E_param bzw. E_arclen. |
| C27 | Gelernte Starts helfen bei Hindernissen | **präzisiert (Regime-Trennung & konkave Falle, ungeprüft)** | Direkte Archivprüfung (`rq3_c21_c27/`): Auf geschlossenen Barrieren erreichen `dit630`/`old500` unter Adam `95–100 %` Zulässigkeit (`narrow_gate`/`diagonal_barrier`, `6–50×` besseres `E_arclen` als `linear_L35`), scheitern aber auf **`u_trap` zu `100 %`** (`0/20`). Im `obstacles_dice6`-Active-Sensing-Archiv (`4 550` Läufe, `0` Kollisionen) schlägt kein Netz `lintsvec`/`linadam` nach Holm im Hellinger-Abstand. E2.3/E1.5 messen dies sauber neu. |
| C28 | lintsvec liegt in allen Szenarien vorn | **abgeschwächt** | Die Archivkontraste hängen von Strecke und Szenario ab. Eine globale Rangfolge ist nicht gesichert. |
| C29 | gpgoal erreicht das niedrigste E_truth und den höchsten Rekonstruktionsfehler | **bestätigt mit Präzisierung** (Nachtrag ungeprüft) | In `stress_active.db` (7 560 Läufe, beide Kernel) erreicht `gpgoal` Rang 1/15 bei `E_truth` (p_Holm ≤ 0,0026 gegen alle 9 Gegner), fällt aber bei `belief_rmse` auf Rang 15/15 (RBF) bzw. 14/15 (AK, nur vor `rw`) und im decodierten 64×64-Hellinger-Abstand auf Rang 13/15 (beide Kernel, sig. schlechter als alle 8 adaptiven Gegner). |
| C30 | 3D eben: kein Netz signifikant besser | **bestätigt mit Präzisierung (ungeprüft)** | Direkte gepaarte Prüfung auf allen `8 400` 3D-Läufen (`flat3d` & `flat3d_dice6`, 24 Dichten × 7 Var. × 2 Kernel, [05](05_rq3_reanalysis.md)): Bei `E_truth` und decodiertem Hellinger schlägt kein 3D-Netz `lintsvec` oder `tsp_fill` nach Holm (`tsp_fill` Rang 1 im AK-Hellinger). Präzisierung bei rohem `belief_rmse`: `dit630`/`dits_old` schlagen `lintsvec` auf `flat3d` AK/RBF (`p_Holm ≤ 0,044`, aber auf `+0,7` bis `+2,1 m` längerer Bahn) und auf `flat3d_dice6` AK (`p_Holm = 0,0067` auf `−0,82 m` kürzerer Bahn). |
| C31 | λ₀-Warmstart bringt nichts | **außerhalb des Auftrags** | nicht geprüft |

## 6 Architekturstudie (W8) · Backbone-Screening fertig, Achsen- und Volltrainings offen

[Bericht 07](07_architecture_study.md) dokumentiert das vollständige Backbone-Screening (9 von 9 Backbones BB0–BB8 sowie den ausgelösten Lernratenversuch BB7 mit 3e-5, Stand 23.12.). **Ein Trainingsseed, explorativ.** Rechenweg und 7-Backbone-Tabellen wurden [unabhängig geprüft](reviews/w8_report_analysis_review_r1.md), die 9-Backbone-Ergänzung (BB1, BB5, Einfrieren von `R = BB2`) gegen die Rohläufe nachgerechnet, und BB4–BB8, TR1 sowie TR3b sind [unabhängig durch Antigravity freigegeben](reviews/w8_backbones_review_antigravity_r1.md). Das abschließende Ergebnisreview folgt nach den Volltrainings. Für alle sieben Alternativen außer dem Residual-MLP mit Attention-Pooling (BB7: 1,27 [1,09 bis 1,43]) enthält das Intervall des gepaarten Q-Verhältnisses gegen den neu trainierten DiT-12 (BB0) die 1. Der zweite BB7-Lauf verbessert Q nicht. Q misst E_arclen nach 200 Adam-Schritten für die vorab aus 16 Pfaden gewählte Einzelbahn, geometrisch gemittelt über drei späte Trainingsstände und anschließend per Median über 24 Dichten zusammengefasst. Bei Q liegen BB0 (0,102), BB1 (0,102; 87,5 Mio. Parameter, doppelte Laufzeit) und BB2 (0,105) innerhalb der 5-%-Toleranz; die Inferenzzeit entscheidet regelgemäß für **R = BB2 (eingefroren, 142 ms gegenüber 367 ms bei BB0 und 771 ms bei BB1)**. Bei Q_param gewänne BB6 (171 ms), während beide 1D-U-Nets (BB1 1,11 [1,06 bis 1,22], BB2 1,16 [1,07 bis 1,30]) und BB5 (1,09 [1,02 bis 1,19]) im gepaarten Verhältnis hinter BB0 liegen. Zwei Trainings derselben Architektur (Pilot und W8, Seed 42) unterscheiden sich im Median eines einzelnen Stands um bis zu 43 %, gepaart aber nicht erkennbar (BB2 1,02 [0,92 bis 1,27]). Eine vertiefte Read-only-Diagnose über alle `133 200` Trainingsupdates (`w8_diagnostics/`, explorativ, ungeprüft) klärt die Ursachen: (1) Der `Q_param`-Nachteil beider 1D-U-Nets entsteht über den höchsten späten `erg`-Trainingsverlust (`0,000738` vs. `0,000661–0,000715`) sowie starke späte Gradientenspikes in `BB2` (`1 155` Spikes `> 10`, `31 > 25`), während höhere Pool-Diversität (`1,07–1,10× BB0`) und stärkerer Adam-Abfall (`0,80–0,84×`) diesen Rückstand bei `Q` (`E_arclen`) ausgleichen; (2) `BB7` scheitert an reiner Architektur-Unteranpassung (`grad_norm` Median `2,13`, `0` Spikes, Kollaps der Diversität auf `0,71× BB0`), nicht an Optimierungsinstabilität; (3) Trainings-`erg` sagt rohes `E_param`/`E_arclen` (`ρ = 0,85–0,90`) und `Q_param` (`0,82`) voraus, aber kein Trainingsverlust trennt die acht Spitzennetze bei verfeinertem `Q` (`ρ = 0,00–0,10`, `p ≥ 0,82`); (4) die 3-Snapshot-Mittelung dämpft die Intra-Dichte-Snapshot-SD exakt um `42,3 %` (`×1,365 → ×1,197`), doch bleibt die Rangkonkordanz bei `Q` schwach (Kendall `W = 0,341` vs. `0,781` bei `Q_param`); (5) auf `(Inferenzzeit, Q)` bilden allein `BB7 → BB2 → BB0` die Pareto-Front (`BB1` wird von `BB0` streng dominiert), und 200 Adam-Schritte sind bei konstanter physikalischer Geschwindigkeit (`v = 1`, P12) über alle neun Backbones glattheitsneutral (`jerk_phys 0,90–1,06×`). Das Screening trennt die acht vorderen Netze daher nicht. 14 Achsenläufe auf BB2 (einschließlich TR1 unter den Auflagen `AG-M3`/`AG-m4`) sind nach der laufenden GPU-Folge eingereiht; danach folgen Auswahl, Volltrainings (3 Seeds) und CONF25-Bestätigung. Die Architekturwahl bleibt bis dahin offen.

## 7 Einordnung in die Forschung

[Literaturbericht](03_related_work.md) (unabhängig gegengeprüft durch Antigravity am 24.12.2026, [reviews/related_work_crosscheck_r1.md](reviews/related_work_crosscheck_r1.md): `approve`).
- **Kein Anspruch auf „erstmals“.** Die Suche war nicht erschöpfend; auch der unabhängige 2025/2026-Gegencheck findet aber keine Arbeit, die gleichzeitig ein ergodisches Ziel, einen über Dichten amortisierten B-Spline-Flow-Prior, Stein-Verfeinerung und belief-getriebene Neuplanung verbindet.
- **Nahe Arbeiten** · [Aghazadeh et al. (2026)](https://arxiv.org/abs/2605.13063) trainieren eine Abbildung je Zieldichte (weiche Strafterme für No-Fly-Zonen/Beschleunigung). [DIFF-IPPO](https://arxiv.org/abs/2606.16780) und [SearchDiffusion](https://arxiv.org/abs/2611.24375) (neu ergänzt) adressieren gelernte bzw. informationsgeführte Diffusionsplanung für Objektsuche ohne Ergodik und ohne B-Spline-Garantie. Für Flow-Matching-Hindernisguidance ohne Neutraining sind [SafeFlowMatcher (ICLR 2026)](https://arxiv.org/abs/2509.24243) und [AegisFlow](https://arxiv.org/abs/2610.39825) relevant, für zeitliche Priors über Planungsrunden [WarmPrior](https://arxiv.org/abs/2605.13959); [Ergodic Generative Flows (ICML 2025)](https://arxiv.org/abs/2505.03561) nutzt „ergodisch“ rein im Sinne dynamischer Systeme und ist begrifflich abzugrenzen. Die Quellenprüfung ist in Bericht 03 (§6.4, §6.7) dokumentiert.
- **Fehlende Vergleiche:** GP-konsistente gierige Informationsmaximierung, `smc`, TSVEC und Sun im Active Sensing (die beiden letzten folgen in E1.4), RIG-tree/MCTS und gelernte Informationsplaner. Die gierige Variante wurde vorab empfohlen, falls `igreedy` unter die besten drei kommt. Das ist eingetreten. Sie ist als `gpmi1` umgesetzt und registriert (E1.8), der Lauf steht aus.

## 8 Gefahren für die Gültigkeit

1. **Modellwahl auf VAL.** E1.6 prüft RQ1 nun auf disjunkten CONF25-Dichten (ungeprüft) und bestätigt die Hauptmuster (F1 `igreedy`, F1-raw, 9/12 rohe Netze gegen Baselines); die noch ausstehenden RQ1-Erweiterungen (E1.4, E1.5, E1.8) laufen auf VAL.
2. **Nachträgliche Befunde und fehlende Dichte bei `ak old500@0`.** Der Vorteil roher Netzpfade wurde auf VAL nach Sicht auf die Daten gefunden, ist nun aber auf CONF25 vorab registriert bestätigt (F1-raw, ungeprüft). Bei `ak old500@0` endeten alle drei Seeds von `conf_ana_poly_complex_900011` nach 20 Runden vor D = 60, sodass `E1e_logE60` für diesen Arm nur 24/25 Dichten hat (strenger Stopp dokumentiert, Auswertung mit konservativer `p1`-Regel und Worst-Rank-Sensitivität).
3. **Zensierung.** Bei RBF erholen sich viele Läufe nicht bis D = 60. „Kein Unterschied“ heißt dort oft „beide nicht erholt“.
4. **Gesättigte Endpunkte.** Die registrierten Schwellen in RQ2 trennen die Verfahren kaum. Die Aussagen stützen sich deshalb auf explorative Fehlerverhältnisse.
5. **Referenz nicht konvergiert.** In Fehlerverhältnissen zweier Starts kürzt sich dieselbe Referenz je Paar heraus. Trefferquoten und Iterationen bis zur Schwelle hängen auch bei gepaarten Vergleichen vom Referenzwert ab.
6. **Metrikwahl.** Das Urteil zu V1 und die Signifikanz des frühen Adam-Vorteils hängen davon ab, ob E_param oder E_arclen zählt.
7. **Planungsfrequenz.** Rohe Netze fahren mit AK kürzere Runden und planen je Strecke öfter neu. Bei gleichem Rundenlimit bleibt der Vorteil gegen Lawnmower und meist gegen lin+A100 bestehen. Strecke, Messzahl und Häufigkeit der Neuplanung je Strecke variieren weiter. Ihr jeweiliger kausaler Beitrag bleibt offen.
8. **Zeitmessung** · E2.2T beruht auf zehn VAL-Formen und einem Rechner. In E1.1 fallen bei Zeitvergleichen Missionen mit CPU-Konkurrenz heraus.
9. **Einzelne Checkpoints** · old500, dit630 und unet630 stehen für einzelne Trainingsläufe. Aussagen über die Architekturfamilien bleiben offen.
10. **Geltungsbereich** · 2D, Punktsensor, keine Dynamik. Pfadproben nach Bogenlänge approximieren eine Fahrt mit konstanter Geschwindigkeit. Grenzverletzungen bleiben in den RQ2-Energien ohne Hindernisse enthalten.
11. **AK-Replay** · Zwischen Rundenenden gelten die Parameter des letzten abgeschlossenen Fits. In der Kontrolle durch kausale Neuanpassung (45 Missionen, 2 700 Werte) weicht der Fehler im Median um 0,6 % von H_0 − H_ref ab, erlaubt waren 5 % (`08` §6.1, geprüft). Vor dem ersten Fit sind es 7,5 %. Dort verzichten wir auf eine Ranginterpretation. Bei `lawn` betrifft das auch D = 5. In 17 Missionen verschiebt sich die Erholung um bis zu fünf Einheiten, in einer weiteren wird aus D = 54 eine Zensierung bei 60.

## 9 Robustheits-Checkliste (Auftrag §7a)

| Punkt | Stand |
|---|---|
| mindestens drei Seeds | je drei in E1.1, E1.6 und den RQ2-Hauptpanels, fünf für E1.1-S5. Zusätzlich explorative Seed-/Start-Stabilität und unbalancierte Varianzzerlegung (ICC) ausgewertet ([08 §13.5](08_rq1_e1_1.md), [10](10_rq2_prior.md), `section7a_seed_rq2_figures/`, ungeprüft): `H(60)` (`ICC = 0,90–0,92`, SE-Gewinn `3 → ∞` Seeds nur `1,4–1,8 %`) und gepaarte RQ2-Kontraste (`ICC = 0,57–0,79`, SE-Gewinn `4,2–10,6 %`) sind stark formspezifisch und startstabil (`3/3` Einzelstart- & LOSO-Übereinstimmung); bei gepaartem `ΔRMDT90` dominiert Seed-Varianz (S5 `ICC = 0,132`, zehn `3-aus-5`-Teilmengen spannen `−3,33` bis `+0,33`), während alle bestätigten starken RQ1-Effekte `3/3` einzel-seed-stabil bleiben (`RMDT90`-Rangkorrelation `ρ = 0,94–0,95` auf AK). Zeitmessung und geplante Stresstests mit je einem Start, W8 bisher ein Trainingsseed |
| Zahl der Runden, Strecke | auf VAL geprüft für Streckenhorizonte, H und Erholung nach Runden, Rundenlimit 6, 8, 10 und 12 sowie spätere Rundenenden (#109). CONF25 (E1.6, #69/#100/#110) ausgewertet, Ergebnisprüfung **offen** |
| Budget je Runde | **offen** (GPU-Lauf S1 vorbereitet und getestet, wartet auf Implementierungsreview); deskriptives Archiv-Replay `L ∈ {4,0; 5,0; 6,1}` unter E1.2 ausgewertet ([08 §14.2](08_rq1_e1_1.md), `thin(64)`-Messdichte-Konfundierung `16,1` vs. `12,8` vs. `10,5 obs/m` quantifiziert, ungeprüft) |
| Kernel | erledigt für RBF und AK. Längenskala **offen** (GPU-Lauf S2 vorbereitet und getestet, wartet auf Implementierungsreview) |
| Kandidaten und Partikel | RQ2 mit `N ∈ {1, 4, 16, 64}` in E2.6 ausgewertet ([10](10_rq2_prior.md), `no saturation below 64`, `N = 16` noch `1,07–1,19×` über `N = 64` bei `E_arclen`, ungeprüft). RQ1-Kandidatenzahl **offen** (GPU-Lauf S3 vorbereitet und getestet, wartet auf Implementierungsreview); Partikelzahl `M ∈ {32, 64, 128, 256, 512, 1024}` und Varianzzerlegung Flow-Rauschen vs. Partikelziehung (**E2.8**) präregistriert, implementiert und auf CPU getestet (`run_particle_sensitivity.py`, wartet auf Implementierungsreview und freien GPU-Slot) |
| Verfeinerungsschritte | erledigt für RQ2. RQ1 **offen** (E1.4) |
| ODE-Schritte | RQ2-Neumessung **E2.6** (`4/8/16/32/100` Schritte, [10](10_rq2_prior.md), `e2_main/steps_val/`, ungeprüft): `F-STEP` für `unet630` bestätigt (`1,031×`), `dit630` knapp (`1,080×`), `old500` verfehlt (`1,155×`), 32 Schritte schließen die Lücke; `e2_6_time_val` wegen WDDM-VRAM-Paging verworfen (saubere 5-min-Neumessung `time_e26_steps_clean.py` vorbereitet). RQ1-Sensitivität S4 vorbereitet und getestet (wartet auf Implementierungsreview) |
| Rauschen und übrige Sensitivitäten | Startverteilung (S6), Messrauschen (S7) und κ-Zeitplan (S8) vorbereitet und getestet (warten auf Implementierungsreview). Formfamilien-Auswertung für RQ1 und RQ2 (VAL & CONF25, explorativ, `n = 4–8`) ausgewertet ([08 §13.1](08_rq1_e1_1.md), [10](10_rq2_prior.md)), Ergebnisprüfung **offen** |
| E_param und E_arclen | beide Maße für RQ2; zusätzlich explorativ gegen zwei Nicht-Fourier-Maße (Sinkhorn W2² & RBF-MMD über `5 250` VAL/CONF25-Bahnen, [Bericht 10](10_rq2_prior.md), ungeprüft) geprüft (`E_arclen` `ρ = 0,97–0,98` gesamt bzw. `0,79–0,86` bei Adam 1 000; `E_param` fällt dort auf `0,22–0,28`; `59/59` Richtungsübereinstimmung auf allen `p < 0,05`-Kontrasten). Bei E_truth stehen Bogenlängengewichtung und Punktmittel der gefahrenen Bahn zur Verfügung. Die ursprüngliche Spline-Parameterzeit ist aus der neu abgetasteten Bahn nicht ablesbar. |
| Hindernisse | **offen** (E1.5, E2.3) |
| fremde Formen | **offen** (E1.7 vorbereitet und getestet, wartet auf Implementierungsreview; E2.3 wartet in `gpu_sequence.ps1`) |
| Fehlerfälle gezeigt und erklärt | RQ2 (E2.7, Spitzentest, geprüft) und RQ1 (3 300 Missionen VAL/CONF25, 4 Mechanismen + Panel-Abbildung, [08 §13.2](08_rq1_e1_1.md), explorativ, Ergebnisprüfung **offen**) |
| alternative Erklärungen | systematisch geprüft (explorativ, [Bericht 10](10_rq2_prior.md), [08 §13.4](08_rq1_e1_1.md), `section7a_alt_explanations/`, Ergebnisprüfung **offen**): (1) **RQ2-Pool-Selektion (`16 800` S1-Kandidaten, `max_rel_err = 0,0`):** gegen `tsp_fill` entsteht der `N = 16`-Vorsprung von `dit630` aus 15× höherer Pool-Vielfalt + Best-of-16 (`Delta 0,67–0,68`, `p ≤ 1,2·10⁻⁷`; bei `N = 1` auf CONF25 `0,98–1,02`), gegen `ray` siegt `dit630` dagegen schon bei `N = 1` auf `49/49` Dichten (`0,04–0,52×`); (2) **Pfadlänge:** gegen `ray` 15–40 % kürzer, `organic`-Schwäche trotz längerer Bahn (`1,07–1,11×`); (3) **Startposition:** nahe vs. ferne Starts unverändert (RQ1 `0/24` `p < 0,05`; RQ2 `dit630/ray` 100 % in beiden Gruppen; nur `selfsup` S1/S0-Strafe steigt fern auf `1,94–2,27×`); (4) **RQ1-Sensor & Wiederbesuch:** exakt `12,80` Messungen/m überall, `raw > +A25` gilt auch bei gleicher Rundenlänge (RBF `ΔL̄ ≈ 0`, AK längengematchte Hälfte `−6,3 bis −8,7`) mit `2,1–5,3` Pp. weniger `r = 0,04`-Wiederbesuchen. Zeitgleichheit bleibt nur auf 10 Formen gemessen. |
| erwartete Baselines | **offen**, siehe Abschnitt 7 |
| Effektgrößen, Mehrfachtests | für vorliegende Hauptfamilien ausgewiesen. Explorative Einzeltests ohne globale Korrektur |
| Reproduzierbarkeit | Abschnitt 12 und Einzelberichte; vollständige 5×5-Übersichtspanels über alle 25 VAL- und 25 CONF25-Formen sowie Mean/Median/Max-CSVs für RQ1 und RQ2 ergänzt (`section7a_nonfourier_panels/`, [08 §13.3](08_rq1_e1_1.md), [10](10_rq2_prior.md)), Ergebnisprüfung **offen** |
| 3D (optional) | kein neuer GPU-Lauf; deskriptives E1.2-Archiv-Replay (`42 000` Runden, [08 §14](08_rq1_e1_1.md)) sowie direkte gepaarte C30-Prüfung über alle `8 400` 3D-Läufe (`flat3d` & `flat3d_dice6`, [05](05_rq3_reanalysis.md), `teachers_c18_c30/`, ungeprüft) ausgewertet |

## 10 Prüfstatus

| Ergebnis | Status |
|---|---|
| Forschungsplan | [#79 unabhängig geprüft](reviews/plan_review_r2.md), P6 offen. Gerichtete Tests für RQ2 geprüft, für RQ1 synthetisch getestet |
| Literaturbericht (W1) | [W1c Quellenregister](related_work_check/W1c_verification.md) + [unabhängiger Gegencheck durch Antigravity](reviews/related_work_crosscheck_r1.md) (`approve`, 5 verifizierte 2025/2026-Quellen und 10/11 `?`-Zellen ergänzt) |
| Aufräum- und Test-Diff (W2) | [unabhängig durch Antigravity geprüft](reviews/w2_cleanup_review_r1.md) (`approve`, 0 Numerikänderungen, 13/13 historische + neue Einstiegspunkte geprüft) |
| CONF25 | geprüft |
| E1.1 (registrierte Vergleiche, Kontrollen) und fünf Seeds | geprüft für VAL |
| E1.1d (erste Runde) | [#91 geprüft](reviews/e1_4_5_implementation_r1.md), explorativ bei potenziell unterschiedlicher Strecke |
| E1.1e | [#94 geprüft](reviews/e1_1e_review_r1.md), explorativ. [#107 Bestätigungscode geprüft](reviews/e1_truth_conf_review_r1.md); CONF25-Bestätigung (#100 inkl. `--incomplete_unit_policy p1`) ausgewertet, Ergebnisprüfung **offen** (ungeprüft) |
| E1.1f, Erholung nach Runden und Informationsmaße | [#109 geprüft](reviews/e1_1f_result_review_r1.md), explorativ auf VAL; CONF25-Bestätigung (#110) ausgewertet, Ergebnisprüfung **offen** (ungeprüft) |
| E1.6 (CONF25: F1 gerichtet, F1-raw, K1/K2, E1.1e, E1.1f) | #69, #100, #110 ausgewertet (`08_rq1_e1_1.md` §9, §4, §12.7), unabhängige Ergebnisprüfung durch Nichtautor **offen** (ungeprüft) |
| E2.1, E2.2, E2.2T, E2.4, E2.5 und gerichtete Tests | [#104 geprüft](reviews/e2_main_result_review_r1.md), gerichtete Auswertung nachträglich präzisiert |
| E2.7 mit Spitzentest, TSVEC-Diagnose und E2.0b R*-Drift | geprüft ([R*-Drift #27 unabhängig durch Antigravity geprüft](reviews/e2_0b_drift_review_r1.md)) |
| E2.1-T (TSVEC mit β = 100 und ohne Kopplung) | explorativ, [#119 unabhängig geprüft](reviews/e2_1t_result_review_r1.md) |
| RQ3-Archivanalysen | [W5a geprüft](reviews/w5a_review_r1.md), Reichweite je Aussage in Abschnitt 5; Nachträge C2/C11–C13/C29/C25 (`rq3_open_claims/`), C18/C30 (`teachers_c18_c30/`) und C21–C24/C27 (`rq3_c21_c27/`) ([05_rq3_reanalysis.md](05_rq3_reanalysis.md)) **ungeprüft** |
| W6, V1–V3 | V1 und Code zu V2/V3 [#77 geprüft](reviews/w6_review_r1.md); V2 + V1_c1 ausgewertet ([11_w6_varianten.md](11_w6_varianten.md)), Ergebnisprüfung **offen** (ungeprüft); V3 wartet in GPU-Folge |
| Code zu E1.4, E1.5, E2.3, E2.6 | [#91](reviews/e1_4_5_implementation_r1.md) und [#103](reviews/e2_3_6_implementation_r1.md) geprüft; **E2.6** ausgewertet und auditiert ([10](10_rq2_prior.md), `e2_main/steps_val/`, Qualitätskurven bitidentisch zu E2.1, `e2_6_time_val` als WDDM-Paging-kontaminiert markiert, sauberer Re-Timer `time_e26_steps_clean.py` vorbereitet, Ergebnisreview **offen**); E2.3 (`e2_3_ood` läuft), E1.4 und E1.5 offen |
| W8 | BB4–BB8, TR1 und TR3b [#111 unabhängig durch Antigravity geprüft und freigegeben](reviews/w8_backbones_review_antigravity_r1.md) (mit Nutzungs-/Deutungsauflagen für BB5, BB7, BB8 und TR1). Rechenweg des Zwischenstands [#116 geprüft](reviews/w8_report_analysis_review_r1.md), 9-Backbone-Tabellen und Einfrieren von R = BB2 durch Antigravity gegen Rohläufe verifiziert; [Downstream-Adapter `w8_planner.py` (nach Korrektur für dichte Encoder `CE2/CE3/CE4`), `w8/frozen_conf25/` (75 Zeilen) und `w8_axis_after_sequence.ps1` unabhängig durch Antigravity geprüft](reviews/w8_downstream_and_frozen_review_r1.md). Achsenläufe, Volltrainings, CONF25 und abschließendes Ergebnisreview offen (Abschnitt 6) |
| E1.8 | [Implementierung #105 geprüft](reviews/e1_8_implementation_r1.md), Lauf und Ergebnisprüfung offen |
| Code zu E1.7 & S1–S4, S6–S8 | präregistriert ([decisions.md](decisions.md) 24.12. 08:45), implementiert (`run_blind_sensitivities.py`, `analyze_e1_sensitivities.py`, `e1_sens_chain.ps1`) und getestet (7/7 CPU-Tests + DryRuns); unabhängiges Implementierungsreview vor GPU-Start **offen** |
| Abschnitt 7a: Formfamilien (RQ1/RQ2) & RQ1-Fehlerfallanalyse | #121 ausgewertet ([08 §13](08_rq1_e1_1.md), [10](10_rq2_prior.md), `section7a_families_failures/`), unabhängige Ergebnisprüfung durch Nichtautor **offen** (ungeprüft) |
| Abschnitt 7a: Nicht-Fourier-Metrikprüfung (Sinkhorn/MMD) & 25-Formen-Panels | #124 ausgewertet ([10](10_rq2_prior.md), [08 §13.3](08_rq1_e1_1.md), `section7a_nonfourier_panels/`), unabhängige Ergebnisprüfung durch Nichtautor **offen** (ungeprüft) |
| Abschnitt 7a: Alternative Erklärungen (Pool-Selektion, Länge, Startposition, Wiederbesuch) | ausgewertet ([10](10_rq2_prior.md), [08 §13.4](08_rq1_e1_1.md), `section7a_alt_explanations/`), unabhängige Ergebnisprüfung durch Nichtautor **offen** (ungeprüft) |
| E1.2 Read-only Archiv-Replay der Belief-Metriken (`127 550` Runden, 9 DBs) | ausgewertet ([08 §14](08_rq1_e1_1.md), `e1_2_archive_replay/`), unabhängige Ergebnisprüfung durch Nichtautor **offen** (ungeprüft) |
| Abschnitt 7a: Seed-Stabilität, Varianzzerlegung (ICC) & RQ2/W6-Kurven-/Pareto-Abbildungen | ausgewertet ([08 §13.5](08_rq1_e1_1.md), [10](10_rq2_prior.md), [11](11_w6_varianten.md), `section7a_seed_rq2_figures/`), unabhängige Ergebnisprüfung durch Nichtautor **offen** (ungeprüft) |
| Plan-Nachprüfungen P10 (Mehr-Löser-Zeit/Interpolation), RQ2.3 (Äquivalenzanteile), P12 (physikalische Glattheit/Randkontakte), E3.11/P7 (Rundenziele & negative GP-Masse) | ausgewertet ([10](10_rq2_prior.md), [08 §15](08_rq1_e1_1.md), `plan_gaps_audit/`), unabhängige Ergebnisprüfung durch Nichtautor **offen** (ungeprüft) |
| Lehrerdaten (`lm_nxi25`, `775`), `organic`-Ursache und direkte RQ3-Prüfungen C18 (`sweep.db`) / C30 (`flat3d`, `flat3d_dice6`) | ausgewertet ([10](10_rq2_prior.md), [05](05_rq3_reanalysis.md), `teachers_c18_c30/`), unabhängige Ergebnisprüfung durch Nichtautor **offen** (ungeprüft) |
| Plan-P9-Referenzhülle (`R_extended`) & Schwellen-Sensitivität sowie Vorbereitung E2.8 (Partikelzahl & Varianzzerlegung) | P9-Hülle ausgewertet ([10](10_rq2_prior.md), `e2_reference_hull/`), E2.8 präregistriert und getestet (`run_particle_sensitivity.py`, 4/4 CPU-Tests); unabhängige Prüfung durch Nichtautor **offen** (ungeprüft) |
| W6-Reserve #4 (adaptive Abbruchregel & TSVEC-Monotoniewache) sowie RQ1-Goodhart-Mechanismus & Akquisitionsvergleich | ausgewertet ([10](10_rq2_prior.md) `e2_early_stopping/`, [08 §16](08_rq1_e1_1.md) `e1_raw_vs_refined_mechanism/`, 9/9 CPU-Tests); unabhängige Prüfung durch Nichtautor **offen** (ungeprüft) |
| W8 Backbone-Screening-Diagnose (`133 200` Updates, Snapshot-Volatilität, Surrogat-Korrelation, Metrikasymmetrie & Pareto-Front) | ausgewertet ([07](07_architecture_study.md) `w8_diagnostics/`, 7/7 CPU-Tests, `max \|ΔQ\| = 2,8·10⁻¹⁷`); unabhängige Prüfung durch Nichtautor **offen** (ungeprüft) |
| GPU-Stufenfolge (`gpu_sequence.ps1`, #117) | [Teil 1 (Skript/Selbsttest) + Teil 2a (`w6_v2`, `probe`, `e2_6_steps`, Übergang `e2_3_ref_stress → e2_3_stress`) durch Antigravity freigegeben](reviews/gpu_sequence_review_r1.md); Teil 2b nach Abschluss aller Stufen offen |
| dieser Bericht | [Entwurf vor E1.6 geprüft](reviews/final_draft_review_r1.md). Endfassung mit neuen Daten offen |

Im Entscheidungsprotokoll steht kein ungelöster Streit zwischen den Agenten. Was fehlt, sind Prüfungen.

## 11 Was du entscheiden oder tun musst

1. **Welches Maß ist in der Thesis primär?** Bei konstanter Fahrgeschwindigkeit empfehle ich E_arclen. Die neue Nicht-Fourier-Gegenprüfung (#124, ungeprüft) stützt diese Wahl zusätzlich: `E_arclen` korreliert über alle Regime sehr eng mit Sinkhorn W2² und mehrskaliger RBF-MMD (`ρ = 0,97–0,98`; auch nach 1 000 Adam-Schritten noch `0,79–0,86`), während `E_param` nach Verfeinerung stark entkoppelt (`ρ = 0,22–0,28`). Für eine Ausführung nach Spline-Parameter ist E_param sinnvoll. Beide Maße sollten nebeneinanderstehen. Die Auswahl der Metrik sollte sich nach der Ausführung richten und vor weiteren Vergleichen feststehen.
2. **Welcher gelernte Planer steht im Active Sensing im Mittelpunkt?** Registriert war dit630+A25. E1.6 bestätigt nun auch auf CONF25 (ungeprüft), dass die unverfeinerten Pfade (`dit630@0`, `old500@0`) bei beiden Kerneln klar schneller erholen als `+A25`. `dit630@0` vermeidet dabei die drei vorzeitigen Enden von `old500@0` bei AK und plant gut doppelt so schnell (0,39 gegen 0,83 s je Runde). Nach dem Ergebnisreview von E1.6 empfehle ich `dit630@0` als primären gelernten Active-Sensing-Vertreter neben dem vorab registrierten `dit630+A25`.
3. **Speicherplatz** · Am 23.12. waren nach Kompression und Archivierung rund 67 GiB auf C frei, das Ziel von 100 GB bleibt offen und G ist voll. Für die Volltrainings fehlen mit BB1 in der Auswahl rund 18 GiB, ohne BB1 reicht der Platz ohne Puffer ([Rechnung](decisions.md), Eintrag 23.12. 14:20 Uhr). Hilfreich ist eine weitere Platte oder die Freigabe, rund 20 GiB Testausgaben zu löschen ([Inventar](speicher_kandidaten.md)). Unter 20 GiB freiem Platz hält die Kette vor dem nächsten Aufruf an.
4. **Temporäre Testordner** · Für einige ältere Verzeichnisse unter `runs/` fehlen Leserechte. Inhalt und Löschbarkeit sind ungeprüft. Für die laufenden Analysen ist dort kein Eingriff erforderlich.
5. **Volle W8-Trainings auf dem Cluster (optional).** Das entlastet den lokalen Rechner und geht erst, wenn das Screening die Auswahl eingefroren hat. Der genaue Befehlsblock steht in [w8/README.md](w8/README.md). Nichts davon wurde eingereicht. Lokal begonnene Läufe nicht doppelt starten.
6. **Merge.** Alles liegt auf `research/autonomous-2026-12`. Ob und wann das nach `main` geht, entscheidest du.

## 12 Reproduktion

Die Skripte liegen unter `thesis_architecture/research_2026_12/`. Die Aufrufe und Arbeitsverzeichnisse stehen in den verlinkten Einzelberichten, für Abschnitt 3 in [Bericht 08, Abschnitt 8](08_rq1_e1_1.md) und für Abschnitt 6 in [Bericht 07](07_architecture_study.md). Für Reproduktionen getrennte Ausgabeordner verwenden. Die unabhängige Stichprobe für E_truth und die Nachrechnung der Haupttests stehen in [check_101.py](reviews/check_101.py).

| Tabelle oder Abbildung | Skript | Ausgabe |
|---|---|---|
| 3.1 (Tabelle) | `analyze_e1.py` | `runs/e1_1_main_val/analysis/summary.csv` |
| 3.1 (Gewichtung nach Dichten), 3.1 (Kurven), 3.2, 3.4, 3.5 | `analyze_e1_stats.py` | `runs/e1_1_main_val/analysis/stats/` |
| 3.2 (fünf Seeds) | `analyze_e1_s5.py` | `runs/e1_1_s5_ak/analysis/f1_adaptive_s5.csv` |
| 3.3 (roh gegen verfeinert) | `analyze_e1_stats.py`, `analyze_e1_rounds.py`, `analyze_e1_round1.py` | `runs/e1_1_main_val/analysis/stats/exploratory_contrasts.csv`, `stats_rounds/`, `stats/round1_refinement.csv` |
| 3.3 (roh gegen Baselines), 3.6 | `analyze_e1_truth.py --run e1_1_main_val --out <neu>` | `runs/e1_1_main_val/analysis/stats_truth/` |
| 3.1 (nach Runden), 3.3 (gleiches Rundenlimit), 3.5 (Vergleich der Maße) | `analyze_e1_info.py --run e1_1_main_val --out <neu>` | `e1_1f_reviewed/` |
| 3.1–3.6 (CONF25-Bestätigung E1.6: F1, F1-raw, K1/K2, E1.1e, E1.1f) | `analyze_e1_stats.py`, `analyze_e1_rounds.py`, `analyze_e1_conf.py`, `report_e16.py`, `analyze_directional.py --family F1`, `analyze_e1_truth.py`, `analyze_e1_truth_conf.py --incomplete_unit_policy p1`, `analyze_e1_info.py --run e1_6_conf --duplicates=`, `analyze_e1_info_conf.py` (Aufrufe in [08 §9.5 und §12.7](08_rq1_e1_1.md)) | `runs/e1_6_conf/analysis/{stats,stats_directional,stats_rounds,stats_truth,stats_truth_conf,stats_info,stats_info_conf}/`, `report_e16.md` |
| 4.1–4.4 (F2a–c, Zeiten, Glattheit) | `analyze_e2.py` und `analyze_directional.py --family F2`, Aufrufe in [Bericht 10](10_rq2_prior.md) | `e2_main/{val,conf,directional}/` |
| 4.2 (fester Aufwand, Rettungsquote) | `e27_residual.py`, `analyze_e27.py`, Aufrufe in [09_e2_7.md](09_e2_7.md) | `e2_7/` |
| 4.2 (TSVEC E2.1-T) | `analyze_e21t.py`, `pool_spread.py`, Aufrufe in [09_e2_7.md](09_e2_7.md) | `e2_7/e21t/` |
| 4.5 (Nebenspitze) | `analyze_peaks.py` | `e2_7/peaks/` |
| 4.5, 5 (C9), 9 (E2.6 ODE-Schritte, Pools & VRAM-Paging-Audit) | `analyze_e2_ext.py steps`, `analyze_e26_audit_and_plot.py` (Aufrufe in [Bericht 10](10_rq2_prior.md)) | `e2_main/steps_val/{primary,pool_rule,arms,exploratory,timing_audit}.csv`, `timing_audit.json`, `fig_e2_6_steps_pools_audit.png` |
| 4.6 | `analyze_w6.py`, Aufrufe in [11_w6_varianten.md](11_w6_varianten.md) | `w6/{v1_val,v1_conf,v2_plan,v2_val,v2_conf,v1_conf_c1}/` |
| 5 (Archive) | `rq3/audit.py`, `rq3/audit_open_claims.py` und `rq3/audit_c21_c27.py`, Aufrufe in [Bericht 05](05_rq3_reanalysis.md) | `rq3/`, `rq3_open_claims/`, `rq3_c21_c27/` |
| 5 (C26, Referenz) | `reference_drift.py`, Aufruf in [E2.0b](runs/logs/e2_0b_drift_chain.ps1) | `runs/e2_0b_drift6000_val/drift.csv` |
| 6 | `w8_screen_summary.py`, `w8_intervals.py`, `w8_screen_sensitivity.py`, `analyze_w8_diagnostics.py` | `w8/screen/`, `w8_diagnostics/` |
| 9 (Formfamilien & RQ1-Fehlerfälle) | `analyze_families_and_failures.py all` (Aufrufe in [08 §13](08_rq1_e1_1.md) und [10](10_rq2_prior.md)) | `section7a_families_failures/` |
| 9 (Nicht-Fourier-Metrikprüfung & 25-Formen-Panels) | `analyze_nonfourier_and_panels.py all` (Aufrufe in [10](10_rq2_prior.md)) | `section7a_nonfourier_panels/` |
| 9 (Alternative Erklärungen: Pool, Länge, Start, Wiederbesuch) | `analyze_alternative_explanations.py all` (Aufrufe in [10](10_rq2_prior.md) und [08 §13.4](08_rq1_e1_1.md)) | `section7a_alt_explanations/` |
| 3.5, 9 (E1.2 Archiv-Replay, 9 DBs / 127 550 Runden) | `replay_archive_beliefs.py` (Aufruf in [08 §14](08_rq1_e1_1.md)) | `e1_2_archive_replay/` |
| 4.2, 4.4, 4.6, 9 (Seed-Stabilität/ICC & RQ2/W6-Kurven-/Pareto-Abbildungen) | `analyze_seed_stability_and_rq2_figures.py all` (Aufruf in [10](10_rq2_prior.md) und [08 §13.5](08_rq1_e1_1.md)) | `section7a_seed_rq2_figures/` |
| 4.3, 4.4, 5 (Plan-Nachprüfungen P10, RQ2.3, P12, E3.11 & P7) | `analyze_plan_gaps.py all` (Aufruf in [10](10_rq2_prior.md) und [08 §15](08_rq1_e1_1.md)) | `plan_gaps_audit/` |
| 4.1, 5, 9 (Lehrerdaten, `organic`-Ursache, C18 `sweep.db`, C30 `3D flat`) | `analyze_teachers_c18_c30.py all` (Aufruf in [10](10_rq2_prior.md) und [05](05_rq3_reanalysis.md)) | `teachers_c18_c30/` |
| 9 (Vorbereitung E1.7 & RQ1-Sensitivitäten S1–S4, S6–S8) | `run_blind_sensitivities.py`, `analyze_e1_sensitivities.py`, `runs/logs/e1_sens_chain.ps1` | vorbereitet (`e1_sens/`, Läufe offen) |
| 4.2, 9 (Plan-P9-Referenzhülle `R_extended`, Schwellen-Sensitivität & Vorbereitung E2.8 Partikelzahl) | `analyze_reference_hull.py`, `run_particle_sensitivity.py` (Aufrufe in [10](10_rq2_prior.md)) | `e2_reference_hull/`, E2.8 vorbereitet (Lauf offen) |
| 4.6 (W6-Reserve #4 Abbruchregel & TSVEC-Wache) & 3.3 (RQ1 Goodhart-Mechanismus & Akquisitionsvergleich) | `analyze_early_stopping.py all`, `analyze_raw_vs_refined_mechanism.py all` (Aufrufe in [10](10_rq2_prior.md) und [08 §16](08_rq1_e1_1.md)) | `e2_early_stopping/`, `e1_raw_vs_refined_mechanism/` |

Alle Entscheidungen mit Begründung: [decisions.md](decisions.md).
