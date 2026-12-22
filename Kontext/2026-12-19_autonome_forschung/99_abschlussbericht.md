# Abschlussbericht: Active Sensing und gelernter ergodischer Prior

**Entwurf, Stand 22.12.2026, 18:45 Uhr · Claude Code (#83, ergänzt durch #90, #36, #94 und Korrekturen aus dem Antigravity-Review).** Der Bericht wächst mit den laufenden Experimenten. Fehlende Teile sind als **offen** markiert. Jedes Ergebnis trägt seinen Prüfstatus:

- **geprüft:** Ein anderer Agent hat Zahlen und Deutung freigegeben.
- **ungeprüft:** ausgewertet, aber noch nicht unabhängig freigegeben. Nicht als gesichert zitieren.

Die [unabhängige Planprüfung](reviews/plan_review_r2.md) erfolgte nach E1.1 und E2.5. Offen ist die Kontrolle des AK-Replays durch Neuanpassung. Die gerichteten Holm-Tests zur Bestätigung auf CONF25 liegen für RQ2 vor ([Bericht 10](10_rq2_prior.md), ungeprüft). Bestätigt sind die Nachteile von old500 und unet630 gegen `tsp_fill` und der steigende Ruck durch Verfeinerung. Der VAL-Vorteil von dit630 ist nicht bestätigt. Für RQ1 folgt der Test nach E1.6. Die zweiseitigen Tabellen bleiben separat ausgewiesen.

## 1 Die Antworten in Kürze

**RQ1 · Active Sensing.** Ergodische Exploration funktioniert, ist für die reine Rekonstruktion aber nicht das beste Verfahren.
- **Wann ist die Wahrheit rekonstruiert?** Mit dem Attentive Kernel (AK) braucht das beste Verfahren, die gierige Varianzminimierung `igreedy`, im Mittel 31 Längeneinheiten, also etwa sechs Runden. Es schafft das in allen 75 Läufen. Mit dem RBF-Kernel brauchen die besten Verfahren rund 50 Einheiten oder zehn Runden, und nur 57–73 % ihrer Läufe schaffen es bis zur Grenze von 60. (geprüft, nur VAL)
- **Der vorab gewählte gelernte Planer überzeugt nicht.** dit630 mit 25 Verfeinerungsschritten ist langsamer als `igreedy`. Gegen gerade Linien mit Adam und gegen den Lawnmower ist kein Unterschied nachweisbar. (geprüft, nur VAL)
- **Die unverfeinerten Netzpfade sind besser.** Sie schlagen den Lawnmower immer und Linien mit Adam in den meisten Vergleichen. Gegen `igreedy` ist mit RBF kein Unterschied nachweisbar, mit AK liegen sie dahinter. Dieser Befund entstand erst beim Blick auf die Daten. (ungeprüft, Bestätigung eingereiht)
- **Ergodik und Rekonstruktion sind verschiedene Ziele.** `igreedy` rekonstruiert mit AK am besten und mit RBF bis D = 60 so gut wie die rohen Netze (kein Unterschied nachweisbar). Sein ergodischer Fehler ist dabei zwei- bis viermal so groß. (ungeprüft)

**RQ2 · Wert des gelernten Priors.** Er lohnt sich bei wenigen Optimierungsschritten.
- **Roh:** Eine einzelne Netzbahn hat 7–18 % des Fehlers einer geraden Linie. Gegen `tsp_fill`, eine kurze Rundreise durch die Maxima der bekannten Dichte, ist kein Rohvorteil nachgewiesen. (ungeprüft)
- **Mit 25–100 Adam-Schritten** liegt der Fehler von dit630 rund 25–30 % unter dem von `tsp_fill`. Auf neuen Formen ist das nur nach E_param signifikant. Nach 1 000 Schritten ist dort kein Vorteil nachweisbar. (geprüft)
- **Glattheit:** Lange Verfeinerung verdoppelt den Ruck bei konstanter Geschwindigkeit, 25 Schritte erhöhen ihn um 7 %. (ungeprüft)

**RQ3 · Frühere Aussagen.** Mehrere zentrale Aussagen gelten nur eingeschränkt. „15-mal besser ohne Optimierung“ gilt nur gegen eine unoptimierte Linie. „Der lintsvec-Vorsprung ist ein Budget-Artefakt“ gilt nicht bei jedem Budget (Abschnitt 5).

**Folge für die Thesis:** Am besten belegt ist der gelernte Prior als schneller Warmstart für wenige Verfeinerungsschritte. Ein allgemeiner Vorteil beim Active Sensing ist derzeit nicht belegt. Der Befund zu rohen Netzpfaden könnte das ändern, wenn E1.6 ihn bestätigt.

## 2 Grundlagen

| Begriff | Bedeutung |
|---|---|
| VAL | 25 Validierungsformen. Zwei sind identisch, also 24 unabhängige Dichten. Sie dienten auch der Modellwahl. |
| CONF25 | 25 neu erzeugte Formen zur Bestätigung, disjunkt zum Training ([Prüfung](reviews/conf25_review_r1.md)) |
| r(D) | Anteil der möglichen Verbesserung des Hellinger-Fehlers nach Strecke D. Maßstab ist eine dichte Referenzvermessung. „Erholt“ heißt: r ≥ 0,90 und bleibt bis D = 60 darüber. |
| RMDT90 | mittlere Strecke bis zur Erholung. Nicht erholte Läufe zählen mit 60. |
| E_param, E_arclen | ergodischer Fehler nach Spline-Parameter bzw. nach Bogenlänge. Kleiner ist besser. |
| E_truth | ergodischer Fehler der gefahrenen Bahn gegen die wahre Verteilung |
| R* | bester bekannter Wert je Form und Start (16 Neustarts mit 3 000 Adam-Schritten), kein bewiesenes Optimum |
| `X@0`, `X+A25` | Netz ohne Verfeinerung („roh“) bzw. mit 25 Adam-Schritten |
| `lin+A100`, `lin+A500` | 16 gerade Linien mit 100 bzw. 500 Adam-Schritten |
| `igreedy`, `cgreedy` | gierige Planer: Varianzminimierung bzw. kurzsichtig und UCB-artig |

**Statistik:** Seeds werden je Form gemittelt, danach zählen nur Dichten. Angegeben sind Mediane gepaarter Differenzen mit 95-%-Bootstrap-Intervallen, Wilcoxon-Tests und Holm-Korrektur je Familie. Plan: [02_research_plan.md](02_research_plan.md).

## 3 RQ1 · Active Sensing

Vollständig in [08_rq1_e1_1.md](08_rq1_e1_1.md). Grundlage sind 2 100 blinde Missionen: 14 Verfahren, 2 Kernel, 25 Formen, 3 Seeds. Alle Verfahren teilen Start, Rauschen und Messabstand. Verglichen wird bei gleicher Gesamtstrecke, das Rundenbudget beträgt 5 Einheiten.

### 3.1 Wann ist die Wahrheit rekonstruiert? (geprüft, VAL)

![Anteil erholter Läufe über der Strecke](runs/e1_1_main_val/analysis/stats/survival_r90.png)

| Verfahren | AK: Anteil erholt | AK: RMDT90 | RBF: Anteil erholt | RBF: RMDT90 | RBF: RMDT75 |
|---|---:|---:|---:|---:|---:|
| `igreedy` | 1,00 | **30,6** | 0,57 | 50,2 | **20,4** |
| `cgreedy` | 0,88 | 36,6 | 0,41 | 53,7 | 25,5 |
| dit630@0 | 0,87 | 37,3 | 0,68 | 51,7 | 25,2 |
| unet630@0 | 0,91 | 39,6 | 0,59 | 52,6 | 25,2 |
| old500@0 | 0,85 | 39,8 | 0,73 | **49,9** | 25,8 |
| lin+A500 | 0,83 | 42,0 | 0,25 | 57,8 | 29,8 |
| lin+A100 | 0,71 | 45,0 | 0,23 | 57,3 | 34,1 |
| dit630+A25 | 0,75 | 45,4 | 0,13 | 58,5 | 34,8 |
| Lawnmower | 0,64 | 48,0 | 0,04 | 59,6 | 44,2 |
| Random Walk | 0,45 | 55,4 | 0,08 | 59,6 | 53,1 |

Die Tabelle gewichtet alle 75 Läufe gleich, die doppelte Form zählt also zweimal (`summary.csv`). Mit 24 gleich gewichteten Dichten wie in den Tests (`stats/recovery_by_method.csv`) ändern sich die Anteile um höchstens 0,02 und die Strecken um höchstens 0,5. Bei AK liegen lin+A100 und dit630+A25 dann gleichauf (beide RMDT90 45,3).

Die Werte der beiden Kernel sind nicht miteinander vergleichbar, weil jeder Kernel seine eigene Referenz hat. selfsup@0 gehört mit AK zu den schwächsten Planern (RMDT90 55,2). Es ignoriert den vorgegebenen Start.

### 3.2 Registrierte Vergleiche (geprüft, VAL)

- **`igreedy` gegen dit630+A25:** Das Netz braucht 6,8 (RBF) bzw. 10,2 (AK) Einheiten mehr, p_Holm < 0,001.
- **Übrige registrierte Vergleiche:** nicht signifikant. Das belegt keine Gleichwertigkeit. Bei RBF erholen sich beide Seiten meist gar nicht.
- **dit630+A25 gegen Lawnmower mit AK** wurde nach Plan auf fünf Seeds erweitert: −1,2 [−3,2; +0,3], p_Holm = 0,77.

### 3.3 Hilft das Netz oder die Verfeinerung? (explorativ)

- **Roh schlägt verfeinert.** Der Abstand beträgt bei allen drei überwachten Netzen und beiden Kerneln 4,4–8,0 Einheiten. Die häufigere Neuplanung allein erklärt das nicht. (geprüft als explorativer Befund)
- **Roh gegen die Baselines, RBF:** Alle drei Netze schlagen lin+A100, lin+A500 und Lawnmower. (ungeprüft)
- **Roh gegen die Baselines, AK:** dit630 schlägt alle drei, unet630 schlägt lin+A100 und Lawnmower, old500 nur den Lawnmower. `igreedy` ist 5,6–8,3 Einheiten schneller als die Netze. (ungeprüft)
- **Warum kann die Verfeinerung schaden?** Die Ursache bleibt offen. In Runde 1 sinkt die Planungsenergie im Median um 33–50 %. Die Rekonstruktion wird dabei nur in einzelnen Vergleichen besser. Auch die gefahrene Strecke ändert sich (E1.1d, explorativ). E1.4 untersucht, wie die Wirkung der Verfeinerung vom Startpfad abhängt.

### 3.4 Welches Verfahren in welcher Phase?

Rang 1 nach medianem Hellinger-Fehler. **Fett:** Das Intervall des Abstands zum Zweitplatzierten schließt null aus.

| Strecke | AK | RBF |
|---|---|---|
| 5 | Lawnmower | dit630+A25 |
| 10 | **Lawnmower** | **Lawnmower** |
| 15–20 | Lawnmower | **`igreedy`** |
| 30 | **`igreedy`** | **`igreedy`** |
| 45 | dit630@0 | old500@0 |
| 60 | **`igreedy`** | dit630@0 |

In keiner Phase ist ein Vorsprung der Netze vor dem Zweitplatzierten gesichert.

### 3.5 Informationsgewinn

![Informationsgewinn je Runde](runs/e1_1_main_val/analysis/stats/info_gain.png)

- **Maß:** gemeinsamer Informationsgewinn des Gauß-Prozesses je gefahrener Längeneinheit, in Nats.
- **Erste Runde:** Alle Verfahren außer dem Random Walk liegen nahe beieinander, bei AK um 22, bei RBF um 33.
- **Ab der dritten Runde** fällt der Lawnmower zurück.
- **In Runde 10** liegen die rohen Netze vor `igreedy` (AK: old500 5,5 gegen 3,9). Das ist teils mechanisch, denn kürzere Runden erhöhen den Gewinn je Meter. Ein hoher später Gewinn heißt auch nicht, dass ein Verfahren gut ist: Bei RBF führt dort der Random Walk, weil er noch am wenigsten weiß.
- **Planungszeit je Runde:** `igreedy` rund 0,2 s, dit630@0 0,4–0,5 s, die U-Nets rund 1 s.
- **Offen:** Die Änderung des Beliefs je Runde und die KL-Divergenz zur Wahrheit sind berechnet (`rounds_info.csv`, `horizons.csv`), aber noch nicht ausgewertet beschrieben.

### 3.6 Wie ergodisch sind die gefahrenen Bahnen? (ungeprüft)

Median von E_truth nach Bogenlänge bei D = 60. E_param weicht in den Medianen um höchstens 2 % ab, weil die Missionen mit konstanter Geschwindigkeit fahren.

| Verfahren | RBF | AK |
|---|---:|---:|
| old500@0 | **7,5** | **3,0** |
| unet630@0 | 8,8 | 3,9 |
| dit630@0 | 10,4 | 4,2 |
| lin+A100 | 8,2 | 4,4 |
| dit630+A25 | 10,0 | 4,6 |
| `igreedy` | 23,2 | 11,9 |
| Lawnmower | 14,1 | 14,1 |

Über die Verfahren hinweg hängen Ergodik und Rekonstruktion nur schwach zusammen (Rangkorrelation 0,32 bei RBF, 0,16 bei AK). Unter den ergodischen Planern allein sind es 0,52 und 0,40, ohne das in beidem schwache selfsup noch 0,24 und 0,27. Wer Messungen nach Bedeutung verteilen will, fährt mit ergodischen Planern besser. Wer nur rekonstruieren will, nimmt mit AK `igreedy`. Mit RBF liegt `igreedy` bei mittleren Strecken vorn, bei D = 60 ist kein Unterschied zu den rohen Netzen nachweisbar. Diese Unterscheidung sollte die Thesis ausdrücklich treffen.

### 3.7 Wie sicher ist das?

| Aussage | Sicherheit | Grund |
|---|---|---|
| `igreedy` schlägt dit630+A25 | mittel bis hoch | registriert, beide Kernel, geprüft. Bestätigung auf CONF25 offen |
| kein nachgewiesener Vorteil von dit630+A25 gegen lin+Adam und Lawnmower | mittel | registriert und geprüft, bei RBF stark zensiert |
| rohe Netze besser als verfeinert | mittel | große, einheitliche Effekte, aber nachträglich gefunden |
| rohe Netze besser als lin+Adam und Lawnmower | niedrig bis mittel | nachträglich gewählt, ungeprüft |
| Ergodik und Rekonstruktion fallen auseinander | mittel | klare Effekte, ein Formsatz, ungeprüft |

**Offen:** E1.6 (CONF25, eingereiht), E1.4 (Prior oder Verfeinerung), E1.5 (Hindernisse), E1.7 (fremde Formen), Sensitivitäten S1–S4 und S6–S8.

## 4 RQ2 · Wert des gelernten Priors

Hauptauswertung in [10_rq2_prior.md](10_rq2_prior.md) (ungeprüft), Fehleranalyse in [09_e2_7.md](09_e2_7.md) (geprüft). Das Ziel ist hier bekannt, es gibt keine Hindernisse.

### 4.1 Qualität ohne Optimierung (ungeprüft)

| Netz, eine Bahn | gegen gerade Linie, VAL / CONF25 | gegen `tsp_fill`, VAL | gegen `tsp_fill`, CONF25 |
|---|---|---|---|
| dit630 | 0,08 / 0,07 | 0,78 [0,61; 1,29] | 1,22 [0,77; 1,98] |
| unet630 | 0,09 / 0,07 | 1,09 [0,72; 1,32] | 1,37 [0,93; 1,83], p_Holm = 0,044 |
| old500 | 0,16 / 0,18 | **1,69** [1,02; 2,70] | **2,34** [2,13; 3,24] |

Angegeben ist der Faktor im Fehler E_arclen, unter 1 ist das Netz besser. Alle Rohausgaben sind weit von R* entfernt, dit630 im Median um das 45-Fache.

### 4.2 Schnellere Konvergenz

- **Der registrierte Endpunkt trennt die Verfahren kaum.** Nur wenige Läufe erreichen 1,5 × R*. Eine Zahl gesparter Iterationen lässt sich deshalb nicht nennen. (ungeprüft)
- **Fester Aufwand, Adam, dit630 gegen `tsp_fill`** (geprüft):

| Schritte | VAL, E_arclen | CONF25, E_arclen | CONF25, E_param |
|---:|---|---|---|
| 25 | 0,68 [0,52; 0,77] | 0,71 [0,58; 0,99], p = 0,055 | 0,73 [0,60; 0,86], p = 0,012 |
| 100 | 0,73 [0,62; 0,87] | 0,76 [0,65; 1,01], p = 0,063 | 0,70 [0,56; 0,90], p = 0,001 |
| 1 000 | 0,86 [0,68; 0,96] | 1,02 [0,88; 1,13], p = 0,79 | 0,86 [0,66; 1,13], p = 0,15 |

- **TSVEC** lief als gekoppelter Schwarm mit β = 1 und wurde mit mehr Schritten schlechter. Der Vergleich sagt deshalb nichts über den Prior. **Offen:** Neumessung E2.1-T.
- **Verhindert der Prior Fehlschläge?** Nicht nachgewiesen. Die registrierte Rettungsquote wurde auf CONF25 nicht bestätigt (p_Holm = 1). (geprüft)

### 4.3 Rechenzeit (zehn Formen, beschreibend, ungeprüft)

- Für 16 Bahnen ohne Verfeinerung braucht dit630 0,36 s, die U-Nets rund 0,83 s.
- Mit 100 Adam-Schritten kosten dit630 (0,69 s) und `tsp_fill` (0,68 s) gleich viel.
- dit630 mit 100 Schritten ist halb so teuer wie Linien mit 500 Schritten (0,69 gegen 1,42 s). Der Fehler liegt im Median beim 0,77-Fachen, ist aber nur auf 6 von 10 Formen niedriger. Das ist ein Hinweis, kein Nachweis.

### 4.4 Glattheit (ungeprüft)

- Der Ruck bei konstanter Geschwindigkeit steigt bis zum Ende der Optimierung auf das 2,0- bis 2,2-Fache (Adam), 2,2- bis 2,3-Fache (TSVEC) und 1,8- bis 1,9-Fache (Sun).
- Nach 25 Adam-Schritten sind es 7 %. In Parameterzeit steigt der Ruck mit Adam nicht.

### 4.5 Wann ergibt der Prior Sinn?

| Situation | Empfehlung |
|---|---|
| wenige Schritte (25–100), Ziel bekannt | dit630 als Start |
| viele Schritte (1 000) | `tsp_fill` genügt. Auf neuen Formen ist kein Netzvorteil nachweisbar |
| Ziel mit kleiner, weit entfernter Nebenspitze | dit630 lässt sie seltener aus als `tsp_fill`, hat aber keinen niedrigeren Fehler (künstlicher Test, geprüft) |
| U-Nets statt dit630 | die Inferenz dauert gut doppelt so lang, ohne nachgewiesenen Qualitätsvorteil |

**Offen:** fremde Formen und Hindernisse (E2.3), Zahl der ODE-Schritte und Kandidaten (E2.6). Beide sind vorbereitet und warten auf ein Review.

### 4.6 Neue Varianten (W6, [Bericht](11_w6_varianten.md), [Review](reviews/w6_review_r1.md))

- **V1, bester von 16 Kandidaten**, senkt E_arclen nach Startprojektion auf CONF25 auf das 0,49- bis 0,56-Fache. Die registrierte Nichtunterlegenheit bei zeitbasiertem Schrittbudget scheitert für alle drei Netze. Der Einzelkandidat bekommt durch Aufrunden 3,5–36 % mehr Zeit. Bei beiden U-Nets gewinnt er auch am niedrigeren Messpunkt, bei dit630 bleibt der Vergleich dann offen. E_param spricht bei dit630 und unet630 explorativ für 16 Kandidaten. V1 ist nach der vorab festgelegten Regel nicht angenommen.
- **V2, billigere Inferenz,** und **V3, Lenkung durch den Belief:** **offen**, vorbereitet, nicht gelaufen.

## 5 RQ3 · Frühere Aussagen im Test

Archivanalysen in [05_rq3_reanalysis.md](05_rq3_reanalysis.md) (geprüft, explorativ), Nummern aus der [Evidenzkarte](01_evidence_map.md). Die Zusammenführung mit den neuen Experimenten in dieser Tabelle ist ungeprüft.

| Nr. | Aussage | Urteil | Begründung |
|---|---|---|---|
| C1 | unet630 und dit630 mit 25 Schritten schlagen lintsvec mit 500 auf kürzeren Bahnen | **abgeschwächt** | Bei gleicher Länge bleibt der Vorteil für unet630, für dit630 ist er nicht gesichert. |
| C2 | unet630 ist bestes Verfahren auf 126 Stress-Formen | **offen** | wartet auf E2.3 |
| C3 | Ohne Optimierung 15-mal besser | **abgeschwächt** | nur gegen die unoptimierte Linie, gegen `tsp_fill` kein Rohvorteil nachgewiesen |
| C4, C5, C28 | lintsvec-Vorsprung ist ein Budget-Artefakt | **abgeschwächt** | hängt vom Budget ab, die Archive widersprechen sich bei L = 5 |
| C6 | Netze schlagen bei L = 4 alle Baselines in allen drei Maßen | **widerlegt** als pauschale Aussage | hält im gepaarten Vergleich nicht |
| C7 | unet630 schlägt old500 klar | **abgeschwächt** | roh besser, im Active Sensing kein Unterschied nachweisbar (E1.1) |
| C8 | old500 ist das beste U-Net | **schwach belegt** | Unterschied kleiner als ein Standardfehler. Deine Festlegung bleibt bestehen |
| C9 | 16 ODE-Schritte reichen | **bestätigt** als Kostenkompromiss | 9 % mehr Fehler bei einem Sechstel der Zeit. E2.6 prüft nach |
| C10 | selfsup ist am schnellsten, ignoriert aber den Start | **bestätigt** | in E1.1 trotzdem das schwächste gelernte Verfahren |
| C11 | dit630 ist als einziger Start durchgehend besser als Linien | **nicht bestätigt** | verfeinert kein nachgewiesener Vorteil. Roh schlagen auch die U-Nets die Linien mehrfach (ungeprüft) |
| C12 | old500 hat ein schlechteres E_truth als Linien | **teilweise bestätigt** | verfeinert bei RBF 17 % schlechter, bei AK kein Unterschied nachweisbar. Roh bei AK 41 % besser (ungeprüft) |
| C13 | selfsup hat das beste E_truth, aber schlechtere Beliefs | **teilweise bestätigt** | Belief schlechter: ja. Bestes E_truth: nein (ungeprüft) |
| C14 | E_param und E_arclen ordnen Bahnen verschieden | **bestätigt** mit Einschränkung | Rangkorrelation je Form für dit630 im Median 0,25. Die Zahl hängt vom Lauf ab |
| C15, C16 | Mit Adam sind gelernte Starts etwa 6-mal besser als naive. Bei TSVEC hängt der Abstand an der Gewichtung | **bestätigt** | TSVEC-Zahlen gelten nur für β = 1 |
| C17 | unet2 holt dit630 früh im Training ein | **abgeschwächt** | im gepaarten Vergleich bleibt ein kleiner Nachteil, nur ein Trainingslauf |
| C18 | Bei gleicher Rechenzeit gewinnt kein Netz gegen lintsvec | **nur teilweise prüfbar** | gemessene Zeiten gibt es nur für bekannte Ziele auf zehn Formen |
| C19, C20 | Gelernter Start hilft nur früh, viele Runden haben diffuse Ziele | **bestätigt**, beschreibend | gilt für Ziele aus lintsvec-Missionen |
| C23, C24 | Verfeinerung zerstört Glattheit | **bestätigt** bei konstanter Geschwindigkeit | beide Formsätze (ungeprüft), nicht in Parameterzeit |
| C26 | TSVEC mit β = 1 driftet, die alte Referenz ist kein Optimum | **bestätigt** | auch R* sinkt bei mehr Aufwand noch um 6 % (E_param) bzw. 16 % (E_arclen) |
| C29 | E_truth allein belohnt Ausbeutung | **gestützt** | schwache Rangkorrelation mit dem Belief-Fehler (ungeprüft). `gpgoal` aus der Quelle lief nicht |
| C21, C22, C25, C27, C30 | Solver-, iSVGD-, Hindernis- und 3D-Aussagen | **nicht neu geprüft** | nur aus den Quellen übernommen |
| C31 | λ₀-Warmstart bringt nichts | **außerhalb des Auftrags** | nicht geprüft |

## 6 Architekturstudie (W8) · offen

[Zwischenbericht](07_architecture_study.md). Das Screening der Backbones läuft. Sechs von neun Netzen sind ausgewertet, fünf davon lassen sich nach E_arclen nicht unterscheiden. Nur das MLP ohne Token-Attention ist klar schlechter (Verhältnis 1,27 [1,09 bis 1,43] zum DiT-12). Die Auswahl hängt von der Metrik ab: nach E_arclen läge das schmale U-Net vorn, nach E_param der Perceiver. Ein Trainingsseed, explorativ, **ungeprüft**. Danach folgen volle Trainings und die Bestätigung auf CONF25. **Bis dahin gibt es keine Architekturempfehlung.** Voraussichtliches Ende: Januar 2027.

## 7 Einordnung in die Forschung

[Literaturbericht](03_related_work.md).
- **Kein Anspruch auf „erstmals“.** Die Suche war nicht erschöpfend.
- **Nächste Arbeiten:** Aghazadeh et al. 2026 (arXiv 2605.13063) trainieren eine Abbildung je Zieldichte. Ebenfalls nah ist DIFF-IPPO (arXiv 2606.16780).
- **Fehlende Vergleiche:** GP-konsistente gierige Informationsmaximierung, `smc`, TSVEC und Sun im Active Sensing (die beiden letzten folgen in E1.4), RIG-tree/MCTS und gelernte Informationsplaner. Die gierige Variante wurde vorab empfohlen, falls `igreedy` unter die besten drei kommt. Das ist eingetreten. Sie ist als `gpmi1` umgesetzt und registriert (E1.8), der Lauf steht aus.

## 8 Gefahren für die Gültigkeit

1. **Modellwahl auf VAL.** RQ1 beruht bisher nur auf diesem Satz. Bei RQ2 schrumpften mehrere VAL-Vorteile auf CONF25. Dasselbe kann bei RQ1 passieren.
2. **Nachträgliche Befunde.** Der Vorteil roher Netzpfade wurde nach Sicht auf die Daten gefunden.
3. **Zensierung.** Bei RBF erholen sich viele Läufe nicht bis D = 60. „Kein Unterschied“ heißt dort oft „beide nicht erholt“.
4. **Gesättigte Endpunkte.** Die registrierten Schwellen in RQ2 trennen die Verfahren kaum. Die Aussagen stützen sich deshalb auf explorative Fehlerverhältnisse.
5. **Referenz nicht konvergiert.** Verhältnisse zwischen zwei Starts sind davon nicht betroffen, Schwellenquoten schon.
6. **Metrikwahl.** Das Urteil zu V1 und die Signifikanz des frühen Adam-Vorteils hängen davon ab, ob E_param oder E_arclen zählt.
7. **Planungsfrequenz.** Rohe Netze fahren mit AK kürzere Runden und planen öfter neu. Gegen die Baselines ist das nicht kontrolliert.
8. **Zeitmessung** auf einem Rechner und zehn Formen.
9. **Einzelne Checkpoints.** old500, dit630 und unet630 stehen für je einen Trainingslauf, nicht für Architekturen.
10. **Geltungsbereich.** 2D, Punktsensor, konstante Geschwindigkeit ohne Dynamik.

## 9 Robustheits-Checkliste (Auftrag §7a)

| Punkt | Stand |
|---|---|
| mindestens drei Seeds | erledigt für E1.1, fünf Seeds für einen Vergleich |
| Zahl der Runden, Strecke | erledigt über Horizonte bis 60 |
| Budget je Runde | **offen**, nur Archivdaten |
| Kernel | erledigt für RBF und AK. Längenskala **offen** |
| Zahl der Kandidaten | 1 und 16 ausgewertet, weitere **offen** (E2.6) |
| Verfeinerungsschritte | erledigt für RQ2. RQ1 **offen** (E1.4) |
| ODE-Schritte | Archivdaten. Neumessung **offen** (E2.6) |
| Rauschen und übrige Sensitivitäten | **offen** |
| E_param und E_arclen | erledigt für RQ2 und E_truth |
| Hindernisse | **offen** (E1.5, E2.3) |
| fremde Formen | **offen** (E1.7, E2.3) |
| Fehlerfälle gezeigt und erklärt | teilweise (E2.7, Spitzentest). RQ1 **offen** |
| alternative Erklärungen | Strecke und Start kontrolliert, Planungsfrequenz teilweise |
| erwartete Baselines | **offen**, siehe Abschnitt 7 |
| Effektgrößen, Mehrfachtests | erledigt |
| Reproduzierbarkeit | Abschnitt 12 |
| 3D (optional) | nicht gelaufen |

## 10 Prüfstatus

| Ergebnis | Status |
|---|---|
| Forschungsplan | [#79 unabhängig geprüft](reviews/plan_review_r2.md), Nachweis zu P6 offen, §5 für RQ2 gerechnet (ungeprüft), für RQ1 nach E1.6 |
| CONF25 | geprüft |
| E1.1 (registrierte Vergleiche, Kontrollen) und fünf Seeds | geprüft für VAL |
| E1.1d (erste Runde) | [#91 geprüft](reviews/e1_4_5_implementation_r1.md), explorativ bei potenziell unterschiedlicher Strecke |
| E1.1e (rohe Netze gegen Baselines, E_truth) | **offen**. Zahlen nachgerechnet ([Vorprüfung](reviews/e1_1e_precheck_94.md)), Urteil eines Nichtautors fehlt |
| E2.1, E2.2, E2.2T, E2.4, E2.5 | **offen**. Der Autor hat die Tabellen reproduziert ([Vorprüfung](reviews/e2_main_precheck_75.md)), das Urteil eines Nichtautors fehlt |
| E2.7 mit Spitzentest und TSVEC-Diagnose | geprüft |
| RQ3-Archivanalysen | geprüft |
| W6, V1 und Code zu V2 und V3 | [#77 geprüft](reviews/w6_review_r1.md), Ergebnisse zu V2 und V3 offen |
| Code zu E1.4, E1.5, E2.3, E2.6 | [#91](reviews/e1_4_5_implementation_r1.md) und [#103](reviews/e2_3_6_implementation_r1.md) geprüft, Hauptläufe und Ergebnisprüfungen offen |
| W8 | BB4–BB8 nur [vom Mitautor geprüft](reviews/w8_backbones_review_r1.md), Urteil eines Nichtautors **offen**. TR1 **offen**. Zwischenergebnisse des Screenings ungeprüft (Abschnitt 6) |
| dieser Bericht | **offen** |

Im Entscheidungsprotokoll steht kein ungelöster Streit zwischen den Agenten. Was fehlt, sind Prüfungen.

## 11 Was du entscheiden oder tun musst

1. **Welches Maß ist in der Thesis primär, E_param oder E_arclen?** Ich empfehle E_arclen, weil die Missionen mit konstanter Geschwindigkeit fahren. E_param sollte in jeder Tabelle danebenstehen. Der frühe Adam-Vorteil ist auf neuen Formen nur nach E_param signifikant.
2. **Welcher gelernte Planer steht im Active Sensing im Mittelpunkt?** Registriert war dit630+A25. Die rohen Pfade sind auf VAL besser. Ich empfehle, E1.6 abzuwarten.
3. **Speicherplatz schaffen.** Auf C: sind rund 67 GB frei, dein Ziel waren 100 GB. Auf G: sind nur noch rund 14 GB frei.
4. **Gesperrte Testordner löschen (optional).** Unter `runs/` liegen temporäre pytest-Ordner aus der Codex-Sandbox (`pytest_tmp_*`, `pytest_69_*`, `r2tmp_*`, `test_conf_*`, `test_gate_0437`). Sie enthalten keine Ergebnisse, wir haben aber keinen Zugriff darauf.
5. **Volle W8-Trainings auf dem Cluster (optional).** Das entlastet den lokalen Rechner und geht erst, wenn das Screening die Auswahl eingefroren hat. Der genaue Befehlsblock steht in [w8/README.md](w8/README.md). Nichts davon wurde eingereicht. Lokal begonnene Läufe nicht doppelt starten.
6. **Merge.** Alles liegt auf `research/autonomous-2026-12`. Ob und wann das nach `main` geht, entscheidest du.

## 12 Reproduktion

Skripte unter `thesis_architecture/research_2026_12/`, Ausgaben unter diesem Ordner. Die vollständigen Aufrufe stehen am Ende der verlinkten Berichte. `--out` verlangt einen neuen Ordner.

| Tabelle oder Abbildung | Skript | Ausgabe |
|---|---|---|
| 3.1 (Tabelle) | `analyze_e1.py` | `runs/e1_1_main_val/analysis/summary.csv` |
| 3.1 (Gewichtung nach Dichten), 3.1 (Kurven), 3.2, 3.4, 3.5 | `analyze_e1_stats.py` | `runs/e1_1_main_val/analysis/stats/` |
| 3.2 (fünf Seeds) | `analyze_e1_s5.py` | `runs/e1_1_s5_ak/analysis/f1_adaptive_s5.csv` |
| 3.3 (roh gegen verfeinert) | `analyze_e1_rounds.py`, `analyze_e1_round1.py` | `runs/e1_1_main_val/analysis/stats_rounds/`, `stats/round1_refinement.csv` |
| 3.3 (roh gegen Baselines), 3.6 | `analyze_e1_truth.py --run e1_1_main_val --out <neu>` | `runs/e1_1_main_val/analysis/stats_truth/` |
| 4.1, 4.3, 4.4 | `analyze_e2.py`, Aufrufe in [10_rq2_prior.md](10_rq2_prior.md) | `e2_main/` |
| 4.2 (fester Aufwand, Rettungsquote) | `e27_residual.py`, `analyze_e27.py`, Aufrufe in [09_e2_7.md](09_e2_7.md) | `e2_7/` |
| 4.5 (Nebenspitze) | `analyze_peaks.py` | `e2_7/peaks/` |
| 4.6 | `analyze_w6.py`, Aufruf in [11_w6_varianten.md](11_w6_varianten.md) | `w6/` |
| 5 (Archive) | Aufrufe in [05_rq3_reanalysis.md](05_rq3_reanalysis.md) | `rq3/` |
| 6 | `w8_screen_summary.py`, `w8_intervals.py`, `w8_screen_sensitivity.py` | `w8/screen/` |

Alle Entscheidungen mit Begründung: [decisions.md](decisions.md).
