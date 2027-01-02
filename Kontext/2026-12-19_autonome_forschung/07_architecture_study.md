# Architekturstudie W8 – Zwischenstand nach vollständigem Screening (27.12.2026)

**Stand 27.12.2026.** Auch die 14 Achsenläufe sind fertig, die Auswahl für die Volltrainings ist eingefroren. Ergebnis und Auswahl stehen im Abschnitt „Achsen-Screening auf BB2“. Die übrigen Abschnitte beschreiben das Backbone-Screening vom 23.12.

**Prüfstand 26.12.2026.** Die sieben Tabellen, die Diagnosedatei und die Abbildung aus `fcc834e17` wurden in #136 bytegenau reproduziert. Die W8-Diagnose ist nach Korrekturen [explorativ geprüft](reviews/w8_diagnostics_review_r1.md), die Restpunkte in [#141](reviews/leftovers_141_r1.md). Der Abgleich der Hauptvergleiche von E1.6, E2.3, E2.6 und W6 V2 erteilt keine Freigabe für diese Diagnose oder für die spätere Auswahl der Volltrainings.

**Alle neun Backbones (BB0–BB8) sind im Screening abgeschlossen; BB2 ist als Referenz R für die Variantenläufe eingefroren ([axis_reference.json](w8/axis_reference.json), [decisions.md](decisions.md) 23.12. 13:45 Uhr).** Bei Q liegen BB0 (0,102), BB1 (0,102) und BB2 (0,105) innerhalb der vorab festgelegten 5-%-Toleranz (≤ 0,1068). Innerhalb dieses Bandes entscheidet die warme Inferenzzeit: 142 ms für BB2 gegenüber 367 ms für BB0 und 771 ms für BB1. Bei Auswahl und Verfeinerung in Parameterzeit (Q_param) würde der Perceiver (BB6, 171 ms) diese Rolle übernehmen.

**Für die Masterarbeit bleibt die Architekturwahl offen.** Das Backbone-Screening umfasst einen Trainingsseed und ein Neuntel des vollen Budgets; außer dem Residual-MLP (BB7) lassen sich die übrigen acht Netze auf dieser Basis nicht zuverlässig trennen. Rechenweg und Tabellen des 7-Backbone-Stands wurden [unabhängig geprüft](reviews/w8_report_analysis_review_r1.md); die hier ergänzten 9-Backbone-Tabellen (BB1, BB5, Einfrieren von R = BB2) wurden durch Antigravity (Nichtautor von Training, Auswertungsskripten und R-Einfrieren) gegen die Rohläufe nachgerechnet. Das abschließende Ergebnisreview der Architekturentscheidung (`reviews/w8_result_review_r1.md`) folgt nach Achsenläufen, Volltrainings (#34) und CONF25-Bestätigung (#35). Für die laufenden RQ1- und RQ2-Vergleiche bleiben dit630, old500 und selfsup die festen Bezugspunkte. BB0 ist ein hier neu trainierter DiT-12.

## Wie sich die Auswahl ergibt

Die Auswertung verwendet die 25 VAL-Formen und die Rohgewichte nach 9 990, 11 655 und 13 320 Updates. Pro Form teilen die Netze Start, 256 Partikel und Anfangsrauschen. Der Start wird aus der bekannten Zieldichte gezogen und auf [0,05 bis 0,95] je Koordinate begrenzt. Das entspricht dem [Stage-A-Protokoll](../../thesis_architecture/evaluation_full_matrix/phase01_multisolver/model_registry.py). Aussagen zur blinden Exploration brauchen zusätzlich den Einsatztest in RQ1.

Für **Q** wählen wir aus 16 Pfaden den mit dem kleinsten E_arclen aus. Nur dieser Pfad wird mit 200 Adam-Schritten bei β = 100 und Bogenlängengewichten verfeinert. Pro Form nehmen wir das geometrische Mittel des anschließenden Fehlers über drei Trainingsstände. A und greek_upper_0 bilden dieselbe Dichte und gehen zusammen mit ihrem geometrischen Mittel ein. Q ist der Median der 24 Dichtewerte. **Q_param** verwendet E_param für Auswahl und Bewertung und die zeitgewichtete Verfeinerung. Kleine Werte sind besser.

| Netz | Q [95 % KI] | Verhältnis zu BB0 | Q_param [95 % KI] | Verhältnis zu BB0 |
|---|---:|---:|---:|---:|
| BB0 DiT-12 | 0,102 [0,050 bis 0,160] | 1 | 0,051 [0,043 bis 0,107] | 1 |
| BB1 Altes U-Net | 0,102 [0,051 bis 0,151] | 0,96 [0,86 bis 1,03] | 0,079 [0,043 bis 0,123] | **1,11 [1,06 bis 1,22]** |
| BB2 unet2 | 0,105 [0,061 bis 0,137] | 0,98 [0,92 bis 1,18] | 0,086 [0,050 bis 0,114] | **1,16 [1,07 bis 1,30]** |
| BB4 U-ViT | 0,108 [0,061 bis 0,143] | 1,01 [0,87 bis 1,11] | 0,059 [0,038 bis 0,112] | 1,02 [0,91 bis 1,15] |
| BB5 MM-DiT | 0,110 [0,062 bis 0,146] | 1,01 [0,87 bis 1,16] | 0,064 [0,043 bis 0,121] | **1,09 [1,02 bis 1,19]** |
| BB6 Perceiver | 0,110 [0,065 bis 0,181] | 1,04 [0,97 bis 1,18] | 0,053 [0,032 bis 0,110] | 1,11 [0,95 bis 1,27] |
| BB3 DiT-6 | 0,116 [0,054 bis 0,161] | 1,03 [0,95 bis 1,15] | 0,070 [0,043 bis 0,116] | 1,12 [0,94 bis 1,30] |
| BB8 Selektiver Scan | 0,117 [0,055 bis 0,151] | 0,97 [0,90 bis 1,09] | 0,068 [0,044 bis 0,118] | 1,04 [0,94 bis 1,10] |
| BB7 MLP | 0,127 [0,073 bis 0,190] | **1,27 [1,09 bis 1,43]** | 0,098 [0,051 bis 0,140] | **1,35 [1,24 bis 1,66]** |

Die Verhältnisse sind die zurücktransformierten Mediane der gepaarten Log-Verhältnisse je Dichte. Die 95-%-Perzentilintervalle beruhen auf 10 000 Bootstrap-Stichproben über Dichten. Sie erfassen weder die Streuung über Trainingsseeds noch die Modellauswahl. Fett markiert sind Intervalle ohne die 1 (bei BB5 Q_param liegt das Bootstrap-KI über 1 bei explorativem Wilcoxon p = 0,084; bei beiden U-Nets BB1 und BB2 ist p < 0,001, jeweils 4/24 Siege gegen BB0). Die [Wilcoxon-Tests](w8/screen/screen_table.csv) sind explorativ und ohne Korrektur für Mehrfachvergleiche.

**Warum die Rangfolge unsicher ist.** BB8 hat mit 0,117 ein höheres Q als BB0 mit 0,102. Trotzdem liegt BB8 auf 14 von 24 Dichten vor BB0, mit einem gepaarten Verhältnis von 0,97 [0,90 bis 1,09]. Ähnlich gewinnt BB1 auf 16 von 24 Dichten gegen BB0 (0,96 [0,86 bis 1,03], p = 0,41), hat aber denselben absoluten Median Q = 0,102. Die Rangregel vergleicht die absoluten Mediane, beim paarweisen Vergleich zählt dagegen der relative Unterschied auf derselben Dichte. Auf den drei einfachen Polygonen liegen alle drei BB8/BB0-Verhältnisse unter 1 (0,71 bis 0,86), bei den vier komplexen Polygonen reichen sie von 0,92 bis 1,37; BB5 liegt auf den vier komplexen GMMs durchgehend unter 1 (0,86 bis 0,99), auf einfachen Polygonen aber bei 1,52 (0,77 bis 1,75). Für eine allgemeine Empfehlung je [Formfamilie](w8/screen/families.csv) sind die Gruppen mit zwei bis sieben Dichten zu klein.

- **Nach Q** ergibt sich über alle neun Backbones (vor den Achsenläufen) die vorläufige Vollbudget-Liste **BB0, BB2, BB1 und BB6**: BB0 ist gesetzt; unter den übrigen gewinnt BB2 den 5-%-Gleichstand gegen BB1 (142 gegen 771 ms), danach folgt BB1 ohne Gleichstand, und um Platz drei gewinnt BB6 den 5-%-Gleichstand gegen BB4 und BB5 knapp über die Inferenzzeit (171 gegen 180 bzw. 388 ms; die Trennung zwischen BB6 und BB4 liegt innerhalb der Lauf-zu-Lauf-Streuung).
- **Nach Q_param** ergäbe sich **BB0, BB6, BB4 und BB5**. Beide 1D-U-Nets (BB1 und BB2) fielen heraus. Die registrierte Auswahl bleibt bei Q.
- Bei erneuter Ziehung der 24 Dichten mit Zurücklegen fällt die Wahl von R nach Q in **36,8 %** der Stichproben auf BB2, in **25,4 %** auf BB0, in **13,8 %** auf BB1 und in **10,1 %** auf BB5 (übrige ≤ 6,1 %). Nach Q_param gewinnt BB6 in **59,0 %** und BB0 in **22,1 %** (BB2 2,0 %, BB1 0,1 %). Diese [Häufigkeiten](w8/screen/sensitivity.json) gelten für alle neun Backbones bei festgehaltenen Inferenzzeiten.

### Stand der vorab formulierten Hypothesen (H-BB)

| Hypothese | Befund im vollständigen Backbone-Screening (9/9, 1 Seed, explorativ) |
|---|---|
| Kein Backbone ist mehr als 10 % besser als BB0 | Bei Q kein Gegenbeispiel im Punktwert (niedrigstes gepaartes Verhältnis BB1 mit 0,96 [0,86 bis 1,03]). Einzelne Stände streuen stärker: BB4 liegt nach 9 990 Updates bei 0,87 [0,74 bis 0,96], nach 13 320 bei 1,13 [0,88 bis 1,33]; BB5 nach 9 990 bei 0,88 [0,76 bis 1,15], nach 13 320 bei 1,06 [0,90 bis 1,26]. |
| BB2, BB3 und BB4 liegen innerhalb von ±10 % bei halber Inferenzzeit | Die gepaarten Schätzwerte passen mit 0,98 bis 1,03 bei 39 bis 50 % der Inferenzzeit (142 bis 182 gegenüber 367 ms). Alle drei Intervalle reichen über die Toleranz hinaus; Gleichwertigkeit ist offen. Die Inferenzzeit schwankt zwischen Aufrufen (siehe Kosten), „halb“ ist daher ein grober Richtwert. |
| BB7 ist mehr als 20 % schlechter | Geschätzt 27 % höherer Fehler (1,27 [1,09 bis 1,43]); das Intervall umfasst 20 %. BB7 nutzt Attention-Pooling für die Partikel und hat 39 % weniger Parameter als die 20-Mio.-Klasse (12,4 Mio.); gemäß [Review #111 (AG-M1)](reviews/w8_backbones_review_antigravity_r1.md) isoliert der Vergleich weder den Effekt der Attention noch den der geringeren Kapazität. |
| BB1 ist nicht besser, aber mindestens 2× langsamer | Im Screening bestätigt: Q = 0,102 wie BB0 (gepaart 0,96 [0,86 bis 1,03], p = 0,41; bei Q_param sogar schlechter mit 1,11 [1,06 bis 1,22]), bei 2,04× reiner Updatezeit (4,79 gegenüber 2,35 h) und 2,10× warmer Inferenzzeit (771 gegenüber 367 ms). |

## Rohqualität und Verlauf der Verfeinerung

Für die folgenden Tabellen zählt allein der Stand nach **13 320 Updates**. Angegeben sind Median und 95-%-Intervall über 24 Dichten. Hier gehen die zwei Beobachtungen auf der gemeinsamen Dichte arithmetisch gemittelt ein. „Erster“ ist der erste Pfad des Pools. „Auswahl“ ist der vor dem Solver gewählte Pfad. Die beiden rechten Spalten verfolgen jeweils diesen Pfad. Die Zeile BB7 (3e-5) zeigt den gesonderten Lernratenversuch.

### Bogenlänge · E_arclen

| Netz | Erster | Auswahl aus 16 | Adam 25 | Adam 200 |
|---|---:|---:|---:|---:|
| BB0 | 1,32 [1,04–2,00] | 0,74 [0,57–0,89] | 0,218 [0,162–0,302] | 0,099 [0,053–0,141] |
| BB1 | 1,94 [1,48–2,41] | 0,68 [0,60–0,86] | 0,232 [0,162–0,321] | 0,090 [0,052–0,144] |
| BB2 | 1,60 [1,23–2,24] | 0,76 [0,63–1,54] | 0,320 [0,217–0,359] | 0,125 [0,063–0,157] |
| BB3 | 1,52 [1,08–2,10] | 0,69 [0,49–1,01] | 0,237 [0,164–0,288] | 0,099 [0,041–0,161] |
| BB4 | 1,42 [1,13–2,42] | 0,68 [0,51–0,93] | 0,248 [0,180–0,424] | 0,112 [0,070–0,151] |
| BB5 | 1,69 [1,36–2,10] | 0,68 [0,62–0,86] | 0,262 [0,191–0,340] | 0,102 [0,075–0,149] |
| BB6 | 1,26 [1,07–1,95] | 0,76 [0,66–0,91] | 0,266 [0,218–0,400] | 0,099 [0,074–0,158] |
| BB7 | 2,26 [1,84–3,70] | 1,28 [1,02–1,56] | 0,496 [0,291–0,676] | 0,124 [0,074–0,199] |
| BB7 (3e-5) | 4,00 [3,25–4,57] | 1,82 [1,70–2,27] | 0,673 [0,521–0,823] | 0,163 [0,101–0,201] |
| BB8 | 1,46 [1,26–2,44] | 0,64 [0,49–0,87] | 0,206 [0,151–0,299] | 0,102 [0,069–0,141] |

### Parameterzeit · E_param

| Netz | Erster | Auswahl aus 16 | Adam 25 | Adam 200 |
|---|---:|---:|---:|---:|
| BB0 | 0,86 [0,61–1,23] | 0,57 [0,44–0,72] | 0,180 [0,111–0,201] | 0,057 [0,039–0,102] |
| BB1 | 1,41 [1,03–2,02] | 0,83 [0,71–0,98] | 0,229 [0,187–0,277] | 0,075 [0,050–0,111] |
| BB2 | 1,62 [1,31–2,22] | 1,14 [0,93–1,42] | 0,240 [0,190–0,327] | 0,095 [0,052–0,137] |
| BB3 | 0,79 [0,56–1,10] | 0,62 [0,46–0,73] | 0,193 [0,155–0,221] | 0,062 [0,045–0,113] |
| BB4 | 1,15 [0,87–1,28] | 0,74 [0,50–1,03] | 0,238 [0,139–0,299] | 0,070 [0,038–0,116] |
| BB5 | 0,93 [0,84–1,18] | 0,64 [0,47–0,70] | 0,185 [0,098–0,252] | 0,069 [0,036–0,113] |
| BB6 | 1,02 [0,70–1,15] | 0,74 [0,51–0,90] | 0,215 [0,136–0,276] | 0,052 [0,033–0,100] |
| BB7 | 2,08 [1,39–2,80] | 1,29 [1,00–1,63] | 0,423 [0,299–0,548] | 0,116 [0,047–0,140] |
| BB7 (3e-5) | 3,94 [3,29–5,92] | 2,25 [1,89–2,97] | 0,636 [0,503–0,791] | 0,121 [0,075–0,179] |
| BB8 | 1,09 [0,84–1,38] | 0,73 [0,54–0,84] | 0,197 [0,132–0,266] | 0,069 [0,037–0,114] |

**Der Messzeitpunkt verändert die Interpretation.** Bei identischer geometrischer Zusammenfassung der doppelten Dichte liegt BB2 nach Adam 200 auf zunächst 15, dann 14 und zuletzt 6 von 24 Dichten vor BB0. Die [gepaarten Faktoren BB2/BB0 für E_arclen](w8/screen/paired_snapshots.csv) sind 0,92 [0,78 bis 1,10], 0,93 [0,83 bis 1,16] und 1,18 [1,01 bis 1,38]. Über die drei späten Stände ergibt sich 0,98 [0,92 bis 1,18]. Bei E_param liegt BB2 [am letzten Stand](w8/screen/paired_last.csv) schon nach der Auswahl bei 2,39 [1,82 bis 2,68] und nach Adam 200 bei 1,37 [1,22 bis 1,53]. Auch das alte U-Net (BB1) zeigt dieses Muster abgeschwächt: bei E_arclen über alle drei Stände gleichauf mit BB0 (0,94, 0,95, 0,95; 14 bis 15 Siege), bei E_param am letzten Stand aber klar schwächer (Auswahl 1,68 [1,12 bis 1,86], Adam 200 1,23 [1,02 bis 1,51]). Die schnelle Inferenz von BB2 ist daher allein kein Grund, den bisherigen DiT in der Arbeit zu ersetzen.

**Bei BB7 hängt der Rückstand vom Solverbudget ab.** Gegenüber BB0 beträgt der gepaarte Faktor für E_arclen nach der Auswahl 1,51 [1,11 bis 1,85], nach 25 Schritten 1,96 [1,51 bis 2,61] und nach 200 Schritten 1,32 [1,03 bis 1,58]. Ein kurzer Solverlauf vergrößert den beobachteten Abstand zunächst.

### Was passiert bei später Auswahl?

Die erste Spalte zeigt pro Dichte den Median aller 16 Rohfehler. In den übrigen Spalten verfeinert Adam die ersten M Bahnen gemeinsam über 200 Schritte. Erst danach zählt das kleinste E_arclen. M verändert damit sowohl den Rechenaufwand als auch die Wechselwirkung zwischen Bahnen. Die Spalten erlauben keinen Vergleich bei gleichem Zeitbudget.

| Netz | Poolmedian roh | M = 1 | M = 4 | M = 16 |
|---|---:|---:|---:|---:|
| BB0 | 1,34 [1,20–1,78] | 0,122 [0,078–0,203] | 0,098 [0,060–0,170] | 0,076 [0,052–0,123] |
| BB1 | 1,52 [1,34–1,77] | 0,137 [0,079–0,172] | 0,112 [0,058–0,172] | 0,075 [0,049–0,134] |
| BB2 | 1,75 [1,39–2,58] | 0,121 [0,078–0,147] | 0,120 [0,075–0,157] | 0,095 [0,063–0,141] |
| BB3 | 1,36 [1,09–1,98] | 0,125 [0,086–0,187] | 0,088 [0,067–0,146] | 0,083 [0,051–0,147] |
| BB4 | 1,39 [1,17–1,88] | 0,148 [0,092–0,199] | 0,113 [0,061–0,174] | 0,104 [0,059–0,129] |
| BB5 | 1,45 [1,24–1,58] | 0,106 [0,075–0,171] | 0,113 [0,059–0,152] | 0,102 [0,052–0,123] |
| BB6 | 1,62 [1,14–1,88] | 0,104 [0,079–0,174] | 0,095 [0,063–0,140] | 0,089 [0,053–0,152] |
| BB7 | 2,30 [1,81–2,43] | 0,129 [0,102–0,191] | 0,142 [0,097–0,168] | 0,125 [0,085–0,170] |
| BB7 (3e-5) | 3,58 [2,84–4,03] | 0,192 [0,131–0,211] | 0,184 [0,141–0,212] | 0,168 [0,111–0,186] |
| BB8 | 1,43 [1,29–1,83] | 0,130 [0,096–0,186] | 0,104 [0,080–0,160] | 0,093 [0,055–0,155] |

### Länge, Vielfalt und Glattheit

Die Diversität ist der mittlere paarweise RMS-Abstand der 16 gerenderten Rohbahnen. Länge und Ruck beziehen sich auf die nach E_arclen gewählte Einzelbahn. Δ bezeichnet Adam 200 minus Rohwert je Dichte. Der Startfehler aller zehn Läufe war laut gespeichertem Maximum in jeder der 750 Form-Stand-Kombinationen null.

| Netz | Diversität | Länge roh | Länge Adam 200 | Δ RMS-Ruck konstante Geschwindigkeit | Δ RMS-Ruck Parameterzeit |
|---|---:|---:|---:|---:|---:|
| BB0 | 0,245 [0,215–0,254] | 3,46 [3,06–4,26] | 3,85 [3,34–4,77] | 3667 [2291 bis 5516] | -390 [-1387 bis -123] |
| BB1 | 0,250 [0,236–0,274] | 3,67 [3,27–4,48] | 4,06 [3,49–4,70] | 3971 [1370 bis 5305] | -356 [-664 bis -31] |
| BB2 | 0,235 [0,226–0,263] | 3,49 [3,09–4,54] | 3,96 [3,43–4,74] | 3897 [535 bis 4932] | -841 [-1384 bis -85] |
| BB3 | 0,233 [0,222–0,259] | 3,35 [3,07–4,16] | 3,81 [3,41–4,62] | 3680 [875 bis 5323] | -1029 [-2298 bis -295] |
| BB4 | 0,231 [0,219–0,245] | 3,31 [3,07–4,23] | 3,80 [3,42–4,75] | 4363 [3489 bis 6490] | -805 [-1192 bis -286] |
| BB5 | 0,227 [0,213–0,237] | 3,72 [3,12–4,43] | 4,29 [3,59–4,71] | 4828 [2945 bis 5771] | -414 [-1018 bis 24] |
| BB6 | 0,228 [0,206–0,233] | 3,50 [3,13–4,04] | 3,95 [3,50–4,48] | 4219 [1916 bis 5951] | -327 [-858 bis 81] |
| BB7 | 0,162 [0,119–0,187] | 3,71 [3,08–4,16] | 3,90 [3,40–4,41] | 3230 [1178 bis 5959] | -1086 [-1851 bis -294] |
| BB7 (3e-5) | 0,167 [0,149–0,173] | 3,88 [3,24–4,77] | 4,30 [3,74–4,94] | 3451 [357 bis 6564] | -828 [-2222 bis -148] |
| BB8 | 0,223 [0,207–0,237] | 3,31 [3,10–4,25] | 3,68 [3,37–4,75] | 4237 [1686 bis 6532] | -555 [-991 bis 304] |

Bei konstanter Geschwindigkeit steigt der diskret gemessene RMS-Ruck in allen neun Standardläufen. In Parameterzeit sinkt der Median, bei BB5, BB6 und BB8 umfasst das Intervall null. Die Ableitungen werden über eine normierte Dauer von 1 berechnet. Pfadlänge und die Umabtastung auf konstante Geschwindigkeit beeinflussen diesen Wert. Daraus folgt keine Aussage über den physikalischen Ruck eines konkreten Roboters. Beim 95. Perzentil der Krümmung liegt das gesamte Änderungsintervall für BB1 (+6,0 [1,1 bis 11,2]), BB5 (+4,7 [0,8 bis 9,6]) und BB7 (+9,0 [5,4 bis 11,6]) über null, bei den übrigen sechs Netzen umfasst es null. Die [vollständige Tabelle](w8/screen/intervals.csv) enthält auch Beschleunigung, Randanteil der Rohbahn, Längen beider Auswahlregeln und die jeweils andere Fehlermetrik auf derselben Bahn.

## Lernverlauf und Kosten

![Lernkurven über Updates und gemessene Trainingszeit](w8/screen/learning_curves.png)

Die [Lernkurven](w8/screen/learning_curves.csv) zeigen links und mittig E_arclen nach 25 Adam-Schritten, rechts die Rohqualität nach Auswahl für alle neun Backbones. BB5 startet bei 1 998 Updates deutlich schlechter als die übrigen Aufmerksamkeitsnetze (roh 3,29, nach Adam 25 0,725), schließt aber bis 9 990 Updates zur Spitzengruppe auf (0,222). Der Verlauf von BB2 steigt zuletzt von 0,255 auf 0,320. Die Kurven verwenden wie Q das geometrische Mittel für die doppelte Dichte. Dadurch können sie leicht von den Tabellen zum letzten Stand abweichen.

Die mittlere Grafik verwendet eine logarithmische Zeitachse. Für jede Fortsetzung summieren wir die gemessenen Laufzeiten der abgeschlossenen Trainingsabschnitte und die im aktuellen Abschnitt bis zum Update verstrichene Zeit. Darin enthalten sind frühere Checkpoint-Schreibvorgänge. Wartezeiten zwischen Aufrufen, Modellaufbau und Auswertung bleiben außen vor. Die Spalte „Reine Updatezeit“ summiert nur die synchronisierten Updates inklusive Batch-Erzeugung.

| GPU, Seed 42 | Parameter (Mio.) | Median s/Update | Reine Updatezeit (h) | Warme Inferenz, 16 Pfade (ms) | Speicher (MiB) |
|---|---:|---:|---:|---:|---:|
| BB0 | 40,0 | 0,633 | 2,35 | 367 | 2 601 |
| BB1 | 87,5 | 1,292 | 4,79 | 771 | 3 684 |
| BB2 | 19,8 | 0,295 | 1,09 | 142 | 1 309 |
| BB3 | 20,4 | 0,357 | 1,33 | 182 | 1 509 |
| BB4 | 21,3 | 0,365 | 1,36 | 180 | 1 561 |
| BB5 | 20,3* | 0,721 | 2,67 | 388 | 2 731 |
| BB6 | 19,3 | 0,257 | 0,96 | 171 | 1 320 |
| BB7 | 12,4 | 0,131 | 0,50 | 45 | 758 |
| BB8 | 19,8 | 3,572 | 13,23 | 801 | 3 486 |
| BB7 (3e-5) | 12,4 | 0,136 | 0,51 | 52 | 758 |

\* Bei BB5 liegen 147 840 Parameter im letzten Kontextblock ohne Gradientenfluss (effektiv 20,14 Mio. aktive Parameter); außerdem fehlt gegenüber SD3 die QK-Norm (in FP32 numerisch stabil) und die Architektur ist nur bei `S = 256` Partikeln gültig ([Review #111](reviews/w8_backbones_review_antigravity_r1.md), `M1`, `AG-m1`, `AG-m2`).

**Rechenkosten hängen nicht nur von der Parameterzahl ab.**
- **BB1** hat mit 87,5 Mio. Parametern mehr als doppelt so viele Gewichte wie BB0 und ist in Training (4,79 h) und Inferenz (771 ms) gut doppelt so teuer; zudem belegt es den meisten GPU-Speicher (3 684 MiB) und treibt den Plattenbedarf im Volltraining deutlich nach oben ([Speicherrechnung](decisions.md) 23.12. 14:20 Uhr).
- **BB5** ist trotz halbierter Parameterzahl (20,3 Mio.) langsamer als BB0 (2,67 gegenüber 2,35 h; 388 gegenüber 367 ms), weil die gemeinsame Attention in jedem Block quadratisch über alle `25 + 256 = 281` Tokens skaliert.
- **BB8** kostet in dieser reinen PyTorch-Implementierung besonders viel Zeit: Der selektive Scan mit Python-Schleife benötigt rund achtmal so lange pro Update wie geplant (0,45 s). 119 880 Updates würden bei unveränderter Geschwindigkeit rund 119 Stunden je Seed dauern. Gemäß [Review #111 (AG-M2)](reviews/w8_backbones_review_antigravity_r1.md) ist diese Laufzeit als PyTorch-Schleifen-Overhead abzugrenzen, nicht als grundsätzliche Eigenschaft von SSM/Mamba-Kernen.
- Die Inferenzmessung umfasst 16 Schritte ohne Adam und ist der Median aus fünf warmen, synchronisierten Wiederholungen am Ende des letzten Trainingsaufrufs. Zwischen den Aufrufen desselben Laufs schwankt dieser Wert deutlich: bei BB8 von 693 bis 881 ms (7 Aufrufe), bei BB0 von 339 bis 367 ms (2 Aufrufe), bei BB1 von 771 bis 786 ms (3 Aufrufe) und bei BB5 konstant 388 ms (2 Aufrufe). Die Wahl zwischen BB2 (142 ms), BB0 (367 ms) und BB1 (771 ms) berührt das nicht. Die Reihenfolge von BB3, BB4 und BB6 (171 bis 182 ms) ist damit nicht aufgelöst.

## Zweiter Lernratenversuch für BB7

Nach 3 996 Updates lag der Median von E_arclen nach Adam 25 für BB7 beim 1,98-Fachen von BB2. Das überschreitet die Schwelle von 1,5. Der [zweite Lauf](w8/screen/rescue_table.csv) mit Lernrate 3e-5 statt 1e-4 ergibt Q = 0,152 [0,082 bis 0,199] gegenüber 0,127 [0,073 bis 0,190]. Nach der registrierten Regel (kleineres Q) zählt weiter der erste Lauf. Gepaart liegt der zweite beim 1,11-Fachen [0,92 bis 1,23], der Unterschied ist also nicht aufgelöst. BB7 erhielt damit einen zusätzlichen Versuch von 0,51 Stunden reiner Updatezeit. Seine [sechs Messpunkte](w8/screen/rescue_curves.csv) bleiben separat. Die übrigen acht Standardläufe (Verhältnisse 0,85 bis 1,07 zu BB2, darunter BB1 0,94 und BB5 1,04) lösen bei der eingefrorenen Referenz BB2 keine Wiederholung aus.

## Frühere Pilotstudie

Die [Pilotstudie P2, Abschnitt 4](../2026-12-16_unet_dit_research/05_cluster_bestand_daten_plan.md) zeigt, wie stark die Wahl des Messzeitpunkts den Vergleich beeinflusst. Die Tabelle gibt den früheren Median von E_arclen nach 200 Adam-Schritten auf 25 Entwicklungsformen wieder (Seed 42, Rohgewichte, kleiner ist besser). Striche markieren fehlende Messpunkte.

| Updates | unet2 | DiT-6 | DiT-12 | Altes U-Net |
|---:|---:|---:|---:|---:|
| 1 998 | 0,159 | 0,156 | 0,144 | 0,133 |
| 3 996 | 0,148 | 0,133 | 0,156 | – |
| 6 660 | 0,155 | 0,115 | 0,123 | – |
| 9 990 | 0,113 | 0,110 | – | – |
| 13 320 | 0,104 | 0,138 | – | – |

Bei 9 990 Updates liegt DiT-6 knapp vorn, beim nächsten Messpunkt unet2. Für den letzten Punkt berichtet P2 ein gepaartes Verhältnis DiT-6/unet2 von 1,00 (95-%-KI 0,72–1,36). Der Median der formweisen Quotienten kann vom Quotienten der beiden Tabellenmediane abweichen. Ein Gleichwertigkeitsnachweis fehlt. W8 ändert zudem die Auswahl aus 16 Bahnen und fasst zwei identische Dichten zusammen. Die Pilotwerte bleiben deshalb außerhalb der W8-Rangfolge.

### Wie gut reproduziert W8 den Piloten?

[Plan §4.1](06_w8_plan.md) verlangt eine Klärung, falls BB2 nach 13 320 Updates um mehr als 20 % vom Pilotwert 0,104 abweicht. Der frühere Vermerk „0,6 % Abweichung“ verglich Q, also drei gemittelte Stände, mit einem einzelnen Pilotstand. Direkt verglichen ergibt BB2 0,124, das sind 19,5 % mehr und liegt knapp unter der Schwelle. Der Pilotwert beruht zudem auf Auswahl nach E_param. Mit der W8-Auswahl nach E_arclen steht im Piloten 0,087. Die folgende Tabelle stellt beide Trainings mit gleicher Architektur, Seed 42, gleichen Starts, Partikeln und gleichem Rauschen gegenüber.

| 13 320 Updates, Auswahl nach E_arclen, Adam 200 | Pilot | W8 | Verhältnis der Mediane | Gepaart, 24 Dichten |
|---|---:|---:|---:|---:|
| unet2 / BB2 | 0,087 | 0,124 | 1,43 | 1,02 [0,92 bis 1,27], p = 0,33 |
| DiT-6 / BB3 | 0,104 | 0,085 | 0,82 | 1,06 [0,86 bis 1,16], p = 0,62 |

Eine systematische Abweichung des neuen Trainingscodes ist nach 200 Adam-Schritten nicht erkennbar. Die Mediane bewegen sich in entgegengesetzte Richtungen, die gepaarten Intervalle enthalten die 1. Roh ist BB2 am letzten Stand schlechter als der Pilot (1,29 [0,98 bis 1,50], p = 0,02, unkorrigiert), nach 9 990 Updates dagegen eher besser (0,79 [0,76 bis 1,29]).

**Folge für die Rangfolge.** Zwei Trainings derselben Architektur unterscheiden sich im Median eines einzelnen Stands um bis zu 43 %. Die Abstände zwischen allen acht Netzen außer BB7 bei Q betragen höchstens 16 %. Q dämpft die Streuung durch drei Stände, wie stark, ist nicht gemessen. Das Screening trennt diese acht Netze deshalb nicht. Die Seed-Wiederholung TR3a und die drei Seeds im Volltraining sind dafür nötig.

## Technische Prüfung aller 23 Varianten

[Messdaten](w8/smoke100_final/timings.csv) und [Reproduktionsbefehle](w8/README.md) für 100 CPU-Updates je Variante auf den ersten 32 Trainingszeilen, Batch 4, Seed 42. Die letzte Spalte misst eine Bahn ohne Datenaufbereitung und Solver (Median dreier warmer Aufrufe, ein CPU-Thread). GF4 berechnet alle Köpfe. Parallele Last und das verkleinerte Rezept beschränken die Vergleichbarkeit. Die Trainingszeit umfasst alle 100 Updates.

| ID | Modell und Prüffrage | Parameter | Training (s) | Schritte pro Inferenz | Inferenz (ms) |
|---|---|---:|---:|---:|---:|
| BB0 | DiT-12 als neu trainierte Referenz | 39954818 | 92,92 | 16 | 1368,94 |
| BB1 | Altes U-Net als Ausgangspunkt der Arbeit | 87494018 | 250,90 | 16 | 3409,10 |
| BB2 | unet2 mit schmalem Engpass für kurze Sequenzen | 19784962 | 45,43 | 16 | 1204,65 |
| BB3 | DiT-6 zum Größenvergleich mit unet2 | 20442242 | 38,71 | 16 | 971,10 |
| BB4 | U-ViT für lange Skip-Verbindungen | 21332738 | 36,78 | 16 | 711,70 |
| BB5 | MM-DiT für gemeinsame Attention beider Modalitäten | 20288642 | 36,69 | 16 | 728,99 |
| BB6 | Perceiver für kompakten Kontext aus vielen Partikeln | 19275266 | 41,68 | 16 | 833,47 |
| BB7 | Residual-MLP als einfache Kontrolle bei 50 Koordinaten | 12377138 | 18,42 | 16 | 188,26 |
| BB8 | Selektiver Scan für bidirektionale Sequenzverarbeitung | 19826306 | 238,41 | 16 | 1916,90 |
| CE1 | Set Transformer für Kontext je Partikel | 18015794 | 29,37 | 16 | 437,65 |
| CE2 | Spektraltokens für dieselbe Basis wie im Solver | 12304562 | 23,78 | 16 | 260,59 |
| CE3 | Hybrid für globale Frequenzen und lokale Partikel | 12383666 | 25,34 | 16 | 250,40 |
| CE4 | Bildpatches für Peaks zwischen Partikeln | 12203570 | 25,09 | 16 | 360,43 |
| CE5 | Mehrskalige Fourier-Merkmale für schmale Peaks | 12377138 | 20,17 | 16 | 226,01 |
| GF1 | DDIM mit v-Prädiktion als Diffusionsvergleich | 12377138 | 16,65 | 16 | 192,40 |
| GF2 | Shortcut für variable Schrittzahl | 12525746 | 27,65 | 16 | 324,72 |
| GF3 | Regression als Kontrolle ohne Zufall | 12377138 | 21,94 | 1 | 8,35 |
| GF4 | 16 Hypothesen für Vielfalt in einem Aufruf | 12417938 | 20,52 | 1 | 15,84 |
| GF5 | Selbstüberwachung ohne Lehrerziel | 12377138 | 26,13 | 1 | 12,19 |
| TR1 | Verwerfen unzulässiger Augmentierungen gegen Randhäufung | 12377138 | 17,12 | 16 | 172,97 |
| TR2 | Hilfsverlust nur mit Bedingung gegen Zielkonflikte | 12377138 | 19,97 | 16 | 188,83 |
| TR3a | Hilfsverlust in FP32 zur Präzisionskontrolle | 12377138 | 16,66 | 16 | 234,06 |
| TR3b | Bogenlängengewichte zur Anpassung an die Ausführung | 12377138 | 20,18 | 16 | 221,11 |

CE, GF und TR liefen beim Funktionstest auf BB7. Nach der Backbone-Auswahl ändern sich damit potenziell alle Parameterzahlen und Zeiten dieser Zeilen. CE0 und GF0 entsprechen dem gewählten Backbone R im Standardrezept. Alle 23 damaligen Varianten erzeugten 16 endliche Bahnen mit fixiertem Start. Der sporadische native Absturz beim CPU-Rückwärtslauf von BB8 bleibt ein Stabilitätsrisiko.

**Versionsgrenze des Kurztests.** Die Tabelle dokumentiert den damaligen Stand. Inzwischen sitzen die [GF4-Köpfe](reviews/w8_wta_heads_review_r2.md) auf den versteckten Merkmalen, und die Augmentierung [TR1](reviews/w8_tr1_precheck_55.md) wurde überarbeitet. Insbesondere die GF4-Parameterzahl der Tabelle gilt nur für die alte Kopfstruktur. Für die spätere Auswahl zählen ausschließlich Kosten und Qualität der tatsächlich trainierten Varianten auf R.

## Achsen-Screening auf BB2: Encoder, Formulierung, Training (27.12.2026, explorativ geprüft)

**Prüfstand 27.12.2026:** Das Achsen-Screening auf `BB2`, die eingefrorene Volltrainings-Auswahl (`BB0`, `CE1`, `CE4`, `BB2`, `GF2`) und die `#145`-Speicherbereinigung (`26,07 GiB`) wurden nach Textkorrekturen (M1, m2) [unabhängig geprüft und freigegeben](reviews/w8_axis_screen_result_review_r1.md) (Antigravity, Nichtautor von Commit `4eeaa64cb`; Direkt-Nachrechnung aller Rohläufe: `max |Δ| = 0,0`). Das abschließende Ergebnisreview der Architekturentscheidung (`reviews/w8_result_review_r1.md`) folgt nach Volltrainings (`#34`) und CONF25-Bestätigung (`#35`).

**Beim Hauptmaß Q schlägt keine Variante das Referenznetz BB2 gesichert.** Alle 14 Läufe und die Rettungsläufe von CE4 und GF5 sind vollständig. Grundlage ist ein Seed mit 13 320 Updates je Variante, alle Aussagen sind explorativ.

| Variante | Q | Verhältnis zu BB2 | Q_param | Verhältnis zu BB2 | Inferenz (ms) |
|---|---:|---:|---:|---:|---:|
| BB2 Referenz unet2 | 0,105 | 1 | 0,086 | 1 | 142 |
| CE1 Partikel-Encoder mit Selbstaufmerksamkeit | 0,090 | 0,98 [0,93 bis 1,05] | 0,059 | **0,87 [0,77 bis 0,99]** | 294 |
| CE2 spektral | 0,111 | 1,13 [0,97 bis 1,38] | 0,080 | 0,89 [0,80 bis 1,04] | 167 |
| CE3 Partikel und spektral | 0,107 | 0,96 [0,89 bis 1,07] | 0,056 | **0,90 [0,75 bis 0,98]** | 140 |
| CE4 Dichtebild in Patches | 0,101 | 0,97 [0,92 bis 1,13] | 0,067 | **0,80 [0,72 bis 0,88]** | 88 |
| CE5 Mehrskalen-Fourier-Merkmale | 0,112 | **1,09 [1,01 bis 1,18]** | 0,076 | 0,96 [0,85 bis 1,09] | 139 |
| GF1 Diffusion | 0,124 | 1,06 [0,98 bis 1,20] | 0,078 | 0,97 [0,90 bis 1,06] | 140 |
| GF2 Shortcut-Modell | 0,100 | 1,02 [0,94 bis 1,14] | 0,065 | 0,89 [0,82 bis 1,05] | 142 |
| GF3 direkte Vorhersage | 0,178 | **1,38 [1,19 bis 2,13]** | 0,101 | 1,15 [0,89 bis 1,45] | 9 |
| GF4 mehrere Hypothesen | 0,164 | **1,35 [1,02 bis 1,80]** | 0,100 | 1,28 [0,94 bis 1,59] | 6 |
| GF5 ohne Lehrer (Rettungslauf, 3e-5) | 0,192 | **1,70 [1,42 bis 2,21]** | 0,105 | **1,25 [1,04 bis 1,90]** | 6 |
| TR1 Verwerfungs-Augmentierung | 0,126 | **1,13 [1,01 bis 1,21]** | 0,076 | 0,99 [0,84 bis 1,09] | 153 |
| TR2 bedingte Gewichtung | 0,122 | 1,05 [0,93 bis 1,16] | 0,065 | 0,92 [0,79 bis 1,02] | 145 |
| TR3a wie BB2, Seed 43 | 0,100 | 1,03 [0,87 bis 1,13] | 0,057 | 0,89 [0,75 bis 1,08] | 143 (wie BB2) |
| TR3b Bogenlängen-Verlust | 0,116 | 0,99 [0,86 bis 1,08] | 0,063 | **0,96 [0,76 bis 0,98]** | 141 |

Verhältnisse unter 1 sind besser als BB2 (gepaart über 24 Dichten, 95-%-Bootstrap-Intervall). Fett heißt: Das Intervall enthält die 1 nicht. Eine Korrektur für Mehrfachvergleiche gibt es nicht.

![Achsen-Screening](w8/axis_report/fig_w8_axis_overview.png)

- **Der Seed allein verschiebt viel.** TR3a ist BB2 mit anderem Seed. Q ändert sich um 3 %, Q_param um 11 %. Die Vorteile von CE1, CE3 und TR3b bei Q_param (4 bis 13 %) liegen damit in der Größenordnung des Seedeffekts. Deutlich größer ist nur der von CE4: 20 % kleinerer Fehler, 23 von 24 Dichten.
- **CE4 ist der auffälligste Kandidat.** Bei Q liegt es gleichauf mit BB2, braucht aber nur 88 statt 142 ms und trainiert schneller (0,19 statt 0,29 s je Update). Ob das bei vollem Budget hält, zeigt erst das Volltraining.
- **Direkte Vorhersage in einem Schritt ist schnell, aber schlechter.** GF3, GF4 und GF5 brauchen 6 bis 9 ms. Ihr Fehler nach der Verfeinerung ist 35 bis 70 % höher als bei BB2.

### Wenige Schritte mit GF2

![GF2 mit wenigen Schritten](w8/axis_report/fig_w8_gf2_fewstep.png)

Verglichen wird der letzte Stand (13 320 Updates) mit derselben Schrittzahl. Bei **einem** Schritt hat GF2 nach 200 Adam-Schritten nur 40 % des Fehlers von BB2 (0,40 [0,34 bis 0,44]). Bei zwei Schritten ist der Vorteil nur noch roh belegt (0,81 [0,69 bis 0,94]), bei vier Schritten ist BB2 nach der Verfeinerung besser (1,16 [1,08 bis 1,36]). Mit einem Schritt bleibt GF2 trotzdem hinter 16 Schritten zurück: Der Median liegt bei 0,20 gegenüber 0,12 für BB2.

### Vorab formulierte Hypothesen

| Hypothese | Befund |
|---|---|
| CE1 und CE5 verbessern Q auf Glyphen um mindestens 10 % | Nicht gestützt: 0,99 [0,93 bis 1,19] und 1,08 [0,95 bis 1,20], je 7 Dichten |
| CE2 insgesamt gleichauf (±10 %), auf Glyphen schlechter | Nicht gestützt: insgesamt 1,13 [0,97 bis 1,38], auf Glyphen 1,02 [0,80 bis 1,33] |
| CE4 gleichauf | Punktwert passt (0,97), das Intervall reicht bis 1,13 |
| GF1 innerhalb von ±10 % | Punktwert passt (1,06), das Intervall reicht bis 1,20 |
| GF2 mit 1 bis 2 Schritten roh schlechter, nach Verfeinerung innerhalb von 15 % des 16-Schritt-Modells | Erster Teil passt. Zweiter Teil nicht: Die Mediane liegen 60 % (1 Schritt) und 30 % (2 Schritte) über BB2 mit 16 Schritten |
| GF3 roh als Einzelpfad konkurrenzfähig, im 16er-Pool klar schlechter | Passt deskriptiv: E_arclen 1,12 gegenüber 1,60 als Einzelpfad, 1,12 gegenüber 0,76 im Pool, Vielfalt 0 |
| GF4 erhält die Vielfalt | Passt: 0,26 gegenüber 0,24. Das verfeinerte Ergebnis ist trotzdem schlechter |
| GF5 roh gut bei E_arclen, größerer Startfehler, verfeinert nicht besser | Nur der letzte Teil passt (1,70). Roh liegt GF5 im Pool bei 1,33 gegenüber 0,76. Der Startfehler ist bei allen Varianten 0 |
| TR1 verbessert Q um mindestens 5 % | Widerspricht dem Befund: 1,13 [1,01 bis 1,21] |
| TR2 neutral | Vereinbar: 1,05 [0,93 bis 1,16] |
| TR3b senkt E_arclen roh und erhöht E_param roh | Erster Teil passt im Punktwert (0,71 gegenüber 0,76), der zweite nicht (0,75 gegenüber 1,14) |

**Auflagen aus dem Review.** Bei TR1 kamen 39,7 % der Trainingsbeispiele erst im siebten oder achten Versuch zustande, also mit verkleinerter Bahn. Bei `flat`, `gmm` und `gmm_complex` waren es 50 bis 54 %, bei den übrigen Familien 17 bis 27 % ([Werte](w8/axis_report/tr1_late_tries.json)). Rückfälle gab es keine. TR1 ist deshalb ein geändertes Gesamtrezept und kein reiner Test des Randabschneidens. Bei TR3b rechnet der Trainingsverlust die Bogenlänge mit einer anderen Quadratur als die Auswertung.

### Auswahl für die Volltrainings

**Gekürzt am 02.01.2027: Gerechnet werden nur noch BB0, CE4 und BB2, je drei Seeds.** Der volle Plan braucht rund 195 GPU-Stunden, bis zum Einfrieren am 09.01. bleiben höchstens 175. Gewählt wurde nach Kosten und Fragestellung, bevor ein Volltraining fertig war. Die Screening-Werte waren bekannt ([Vorschlag](decisions.md), [unabhängiges Review](reviews/w8_amendment_review_r1.md)).

- **Kern** sind BB0 und CE4. BB2 kommt hinzu, falls alle drei Trainings bis einschließlich 09.01., 00:00 MEZ fertig sind. Sonst zählt BB2 im Holm-Test mit p = 1. Die [Vorprüfung](reviews/w8_reduction_review_r1.md) sperrt CONF25, solange die Entscheidung offen ist. Fehlen beim geplanten Start der Bestätigung Kernläufe, berichten wir ausschließlich beschreibende VAL-Werte.
- **CE1 entfällt (51 h, Inferenz 294 ms).** CE1 hatte im Screening das kleinste Median-Q (0,0902) und lag gepaart bei 0,975 gegen BB2, aber bei 1,057 gegen BB0. Dieser Kandidat bleibt damit unbestätigt.
- **GF2 entfällt (33 h).** Seine eigene Hypothese zu ein bis zwei Schritten hat es schon im Screening verfehlt.
- CE1 und GF2 bleiben in der Cluster-Option unten. Die ursprüngliche Auswahl liegt in [full_budget_selection_2026-12-27.json](w8/full_budget_selection_2026-12-27.json).

Der Rest dieses Abschnitts beschreibt die ursprüngliche Auswahl vom 27.12.

**Eingefroren waren BB0, CE1, CE4, BB2 und GF2** ([Auswahl vom 27.12.](w8/full_budget_selection_2026-12-27.json), `"frozen": true`; [Entscheidung](decisions.md), 27.12., #142; `w8/screen_all/selection.json` trägt aufgrund eines fest kodierten Strings in `w8_screen_summary.select()` weiterhin `"provisional"`). SYS1 entfällt, weil keine Variante BB2 bei Q gesichert schlägt. Nach Q_param ergäbe dieselbe Regel BB0, BB6, CE3, BB4 und TR3b. Die offene Frage nach der Hauptmetrik ändert also fast die ganze Auswahl.

**Sensitivität des `0,34 ms`-Gleichstands (`BB2` vs. `GF2`, [Review M1](reviews/w8_axis_screen_result_review_r1.md)):** Um Platz 3 trennt die warme Inferenzzeit `BB2` (`141,87 ms`) und `GF2` (`142,21 ms`) nur um `0,34 ms`, also weit unterhalb der dokumentierten Lauf-zu-Lauf-Streuung (`15–30 ms`). Bei vertauschter Reihenfolge belegten `{CE1, CE4, GF2}` die Plätze 1–3, und für Platz 4 (fehlende Familie ohne Zeit-Tie-Break) rückte **`BB1`** (`Q = 0,1017`, `BB1/GF2 = 0,92 [0,79 bis 1,01]`, `p = 0,074`) anstelle von `BB2` nach. Unter den deterministisch gespeicherten Messwerten erfüllt die eingefrorene Auswahl `BB0, CE1, CE4, BB2, GF2` die vorab registrierte Regel exakt und bleibt unverändert (`BB1` bleibt als Cluster-Option in `06_w8_plan.md §7` dokumentiert).

Alle fünf laufen mit 119 880 Updates und den Seeds 42 bis 44, zusammen rund 195 GPU-Stunden. Die Kette `w8_full_chain.ps1` ist eingereiht und wechselt sich mit den Zusatzläufen ab. Ende grob am 10.01.2027.

**Cluster-Option für Philipp (nicht abgeschickt).** Die 15 Läufe stehen in [w8_full_table.tsv](w8/w8_full_table.tsv). Denselben Lauf nicht gleichzeitig lokal und auf dem Cluster rechnen. Aufruf aus `~/Master_thesis/thesis_architecture`, nachdem Code, Datenbank und Tabelle kopiert sind:

~~~bash
sbatch --array=0-14%3 research_2026_12/sbatch_w8_full.bash ../Kontext/2026-12-19_autonome_forschung/w8/w8_full_table.tsv
~~~

Die Auswahl nach Q_param ist mit `w8_screen_summary.select` und der Spalte `qp_e_par_it200` anstelle von `q_e_arc_it200` gerechnet, einschließlich des Intervalls für den vierten Kandidaten.

**Reproduktion** (ab `thesis_architecture`, CPU, rund eine Minute):

~~~powershell
$d = '../Kontext/2026-12-19_autonome_forschung'
$py = '../.venv/Scripts/python.exe'
& $py -m research_2026_12.w8_axis compare --include_tr1 --out_dir $d/w8
& $py -m research_2026_12.w8_screen_summary --runs_dir $d/runs/w8 --out_dir $d/w8/screen_all --no_plot
& $py research_2026_12/analyze_w8_axis_report.py --include_tr1 --reference_out $d/w8 --out $d/w8/axis_report
~~~

`w8/screen_all/screen_table.csv` enthält bei GF5 den ersten Lauf (1e-4), weil dieses Skript Rettungsläufe nicht kennt. Für GF5 gilt der Wert in der Tabelle oben.

## Welche Messungen fehlen?

Das Screening ist vollständig. Es fehlen die Volltrainings, die Bestätigung auf CONF25 und die Entscheidung.

1. Erledigt am 27.12.: Achsen-Screening ausgewertet, Auswahl nach [W8 §4.4](06_w8_plan.md) eingefroren.
2. Im Volltraining vergleichen wir BB0 und die eingefrorene Auswahl bei 119 880 Updates mit EMA 0,9999. Für jede Form mitteln wir über Seeds 42–44. E_param und E_arclen, Einzelbahn und Pool sowie Glattheit bei Zeit- und Bogenlängenparametrisierung zeigen mögliche Zielkonflikte. Für die neun Läufe waren am 02.01. rund 18 GiB zusätzlich veranschlagt. Auf C: waren um 10:14 MEZ 58 GiB frei.
3. Auf CONF25 vergleichen wir gepaarte Formmittel mit BB0 (Wilcoxon, Holm für Q). Die 95-%-Intervalle der medianen Quotienten beruhen auf 10 000 Bootstrap-Stichproben über 25 Formen. Sie erfassen keine zusätzliche Unsicherheit über neue Trainingsseeds. Externe Vergleiche erfordern identische Starts und Samplingbedingungen. Die [Auswertungsanleitung](w8/README.md) trennt diese Vergleiche von F8.
4. Danach folgt das unabhängige Nichtautor-Ergebnisreview (`reviews/w8_result_review_r1.md`) der vollständigen Architekturstudie und die endgültige Architekturentscheidung für die Masterarbeit.

## Welche Alternativen bleiben außerhalb des Trainings?

Die Zuordnung folgt dem [Literaturbericht](03_related_work.md) und den Kriterien in [W8 §6](06_w8_plan.md). Eine verwandte Variante prüft jeweils nur die genannte Frage. Ein negatives Ergebnis dieser Variante schließt die übrige Familie nicht aus.

| Familie | Grund für die Abgrenzung |
|---|---|
| Spektrale, Kernel- und Transportmaße, SVGD, TSVEC, FM-Stein | Diese Verfahren definieren ein Ziel oder optimieren Bahnen. Ein Wechsel des nachgelagerten Lösers gehört zum Vergleich in RQ2. |
| Gelernte Pushforward-Abbildungen und ergodische Rückkopplungsregler | Eine räumliche Abbildung oder ein Regelgesetz liefert ohne zusätzliche Integration keinen startfixierten Kontrollpunktvektor. |
| GP-Akquisition, informationsbasierte IPP, RL und Diffusions-IPP | Sie wählen Aktionen anhand fortlaufender Messungen. Der Trainingsdatensatz enthält keine interaktiven Beobachtungsverläufe. RQ1 prüft die Planungsaufgabe. |
| Abruf früherer Lösungen, amortisierte Regression | Für den Abruf müssten Distanz und Startanpassung separat festgelegt werden. GF3 und GF4 prüfen die direkte Vorhersage mit einer bzw. mehreren Lösungen. |
| Gelernte Samplingverteilungen und Motion Planning Networks | Die Daten enthalten vollständige Splines. Labels für Graphknoten, lokale Verbindungen oder erfolgreiche Baumexpansionen fehlen. |
| Diffuser und Decision Diffuser | Der Datensatz enthält keine Aktionsfolgen mit Returns. BB1 und BB2 prüfen temporale U-Nets, GF1 die Diffusionsformulierung. |
| MPD, DiffusionSeeder und DiffuSolve | GF1 prüft Diffusion auf denselben Splines. Für die ursprünglichen Planungsaufgaben fehlen Tiefenbilder, Zielkonfigurationen oder passende Nebenbedingungen. |
| FlowMP, T-CFM und punktwolkenkonditionierte Warmstarts | CFM mit Partikelkonditionierung bildet das Grundrezept. W8 lernt keine separate Dynamik zweiter Ordnung und sagt keine beobachteten Agentenbahnen voraus. |
| Flow-Opt, TOAST und MPC mit Nebenbedingungen | Gekoppelte Roboterzustände, aktive Multiplikatoren und dynamische Rollouts fehlen im W8-Trainingsziel. |
| ABPolicy, Diffusion Policy, 3D Diffusion Policy, VITA, π0 und RDT-1B | Die Spline-Ausgabe ist bereits gemeinsam. Für Bild-, Sprach- und Aktionsvortraining fehlen hier gepaarte Demonstrationen. |
| Streaming Flow Policy | Die Auswahl nach E_arclen benötigt die gesamte Bahn vor der Ausführung. Ein gestreamtes Präfix würde die Entscheidungsregel ändern. |
| Latente Diffusion | Ein Autoencoder fügt bei 50 Ausgabekoordinaten einen eigenen Rekonstruktionsfehler hinzu. |
| MeanFlow und Consistency | GF2 prüft wenige Schritte im gemeinsamen Flow-Training. MeanFlow benötigt zusätzliche Richtungsableitungen, Consistency ein eigenes Konsistenzrezept. |
| Reflow, progressive Destillation, Selbst- und IMLE-Destillation | Zusätzliche Lehrerläufe oder Trainingsstufen verändern das festgelegte Rechenbudget. GF2 prüft kurze Inferenz im gemeinsamen Trainingslauf. |
| E(2)-äquivariante Netze und Graphencoder | Beliebige Translationen erhalten die Quadratgrenzen nicht. Die Partikel besitzen keine vorgegebene Nachbarschaft. CE1 modelliert Beziehungen ohne festgelegten Graphen. |
| Riemannsches Flow Matching, LBO auf Oberflächen | Das ebene Quadrat enthält weder Oberflächengeometrie noch SE(3)-Orientierungen. |
| Top-k-Lehrer und Hindernisreparatur im Training | Pro Bedingung liegt eine Lehrerbahn vor. Passende Trainingspaare mit Hindernissen fehlen. |
| Kosten- und Belief-Guidance, SafeFlowMatcher, AegisFlow, SearchDiffusion, Best-of-N, alternative Integratoren | Diese Eingriffe verändern die Inferenz ohne Neutraining (oder verlangen wie SearchDiffusion gelernte Objektsuch-Utility-Karten) und lassen sich mit eingefrorenen Gewichten in W6 bzw. als Hindernis-Ausblick isolieren ([03 §6.7](03_related_work.md)). |
| WarmPrior (zeitliche Flow-Quellpriors über Planungsrunden) | Ersetzt den gaußschen Quellprior im Flow Matching durch Vorrunden-Sequenzen; setzt Mehrrunden-Trainingspaare voraus, die im Einzelrunden-Datensatz von W8 nicht vorliegen ([03 §6.7](03_related_work.md)). |
| Ergodic Generative Flows (ICML 2025) | Nutzt „ergodisch“ im Sinne dynamischer Systeme für universelle Diffeomorphismen/Imitationslernen, nicht für räumliche Roboter-Coverage ([03 §6.7](03_related_work.md)). |
| OT-CFM und alternative Kopplungen | Eine minibatchweise Zuordnung muss Ziel und Start erhalten. Eine freie Umordnung der Bahnen verletzt die Konditionierung. |

## Vertiefte Diagnose des Backbone-Screenings (Trainingsdynamik, Volatilität, Metrikasymmetrie und Pareto-Front · explorativ, nach Korrekturen geprüft)

**Stand 24.12.2026 · Autor: Antigravity · Status: explorativ, [Prüfung #136, Claude Code, 26.12.](reviews/w8_diagnostics_review_r1.md). Ein Trainingsseed je Backbone. Die Deutungen sind Hypothesen.** Zur Klärung der im Zwischenstand offenen Mechanismen (U-Net-Nachteil bei `Q_param`, `BB2`-Sprung bei `u13320`, `BB7`-Versagen, Dämpfungsgrad von 3-Snapshot-`Q`, Surrogatwert der Trainingsverluste und physikalische P12-Glattheit) wurden sämtliche `133 200` Trainingsupdates (`train_log.jsonl`) und `1 500` VAL-Evaluationszeilen der zehn Screening-Läufe (`BB0–BB8` + `BB7 3e-5`) rein read-only auf der CPU ausgewertet (`thesis_architecture/research_2026_12/analyze_w8_diagnostics.py`, `7/7` Unit-Tests in `tests/test_w8_diagnostics.py`, exakte `Q`-Reproduktion gegen `eval_w8.q_value` auf `max |Δ| = 2,78·10⁻¹⁷`; Ausgaben unter [w8_diagnostics/](w8_diagnostics/)).

![W8 Backbone-Diagnose: Trainingsverlauf, Q/Q_param-Asymmetrie, Snapshot-Volatilität und Pareto-Front](w8_diagnostics/fig_w8_backbone_diagnostics.png)

### 1. Trainingsdynamik & Optimierung (`w8_train_dynamics.csv`, `13 320` Updates je Lauf)

| Lauf | `cfm` spät (Med.) | `erg` spät (Med.) | `grad_norm` spät (Med. / p95 / Max) | Späte Spikes `> 10` / `> 25` | `clipped`-Anteil | `raw E_par / BB0` | `Q_param / BB0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| BB0 (DiT-12) | **0,366** | **0,000661** | 5,20 / 11,08 / 19,38 | 278 / 0 | 100 % | 1,00 | 1,00 |
| BB1 (Altes U-Net) | 0,378 | **0,000738** | 5,39 / 11,90 / 27,65 | 329 / 2 | 100 % | **1,29** (p=7,4·10⁻⁴) | **1,11** (p=7,4·10⁻⁴) |
| BB2 (unet2, R) | 0,370 | **0,000738** | **8,05 / 17,94 / 36,59** | **1 155 / 31** | 100 % | **1,57** (p=2,3·10⁻⁶) | **1,16** (p=2,4·10⁻⁴) |
| BB3 (DiT-6) | 0,367 | 0,000681 | 4,37 / 7,54 / 14,16 | 24 / 0 | 100 % | 0,95 (p=0,53) | 1,12 (p=0,039) |
| BB4 (U-ViT) | 0,377 | 0,000682 | 5,69 / 12,62 / 22,95 | 382 / 0 | 100 % | 1,21 (p=0,0043) | 1,02 (p=0,44) |
| BB5 (MM-DiT) | 0,383 | 0,000711 | 4,11 / 6,69 / 11,67 | 7 / 0 | 100 % | 0,95 (p=0,94) | 1,09 (p=0,084) |
| BB6 (Perceiver) | 0,387 | 0,000707 | 5,23 / 8,95 / 22,69 | 83 / 0 | 100 % | 1,09 (p=0,17) | 1,11 (p=0,11) |
| BB8 (SelScan SSM) | 0,369 | 0,000715 | 4,39 / 8,35 / 18,28 | 66 / 0 | 100 % | 1,20 (p=0,053) | 1,04 (p=0,39) |
| BB7 (MLP) | **0,422** | **0,000867** | **2,13 / 2,83 / 4,17** | **0 / 0** | 100 % | **2,34** (p=2,4·10⁻⁷) | **1,35** (p=1,0·10⁻⁵) |
| BB7 (lr 3e-5) | **0,490** | **0,001002** | 6,24 / 8,74 / 13,87 | 50 / 0 | 100 % | **3,66** (p=1,2·10⁻⁷) | **1,81** (p=8,3·10⁻⁷) |

- **Mögliche Gründe des `Q_param`-Nachteils beider 1D-U-Nets (`BB1`, `BB2`):** Die Hypothese einer ungleichmäßigeren Parameterzeit-Geschwindigkeit findet keine Stütze (`speed_nonunif_jerk = raw_jerk_param / raw_jerk_constant` liegt bei `1,017×` bzw. `0,970×` gegen `BB0`, `p ≥ 0,36`). Stattdessen haben beide U-Nets im Training einen höheren späten Hilfsverlust **`erg` als alle Aufmerksamkeits- und SSM-Netze (`0,000738` vs. `0,000661–0,000715`, höher liegt nur `BB7` mit `0,000867`)** — und `erg` wird in Parameterzeit optimiert. **`BB2` zeigt zudem die mit Abstand stärkste späte Gradientenunruhe aller Backbones** (`grad_norm` Median `8,05`, `p99 = 24,72`, `max = 36,59`, `1 155` späte Spikes `> 10` gegenüber höchstens `382` bei den übrigen, und `31 > 25` gegenüber `0` bei allen Transformern), was zu einem stark erhöhten rohen `E_param` (`1,57× BB0`, `2/24` Siege) und extremer Snapshot-Streuung von `BB2` bei `raw_e_par_sel` (`within_share = 95,4 %`, 1-Snapshot-SD `×1,69`, Sprung `u11655 → u13320` `+25,2 %`) führt. Warum bleiben `BB1` und `BB2` trotzdem bei **`Q` (`E_arclen`)** mit `BB0` gleichauf (`0,96×` / `0,98×`)? Beide U-Nets erzeugen **signifikant diversere Pools** (`diversity 1,095×` / `1,071× BB0`, `p ≤ 5,1·10⁻⁶`) und etwas längere, physikalisch glattere Rohbahnen (`raw_len 1,04–1,05×`, `BB1 raw_jerk_phys 0,828×`, `p = 2,4·10⁻⁴`), sodass 200 bogenlängengewichtete Adam-Schritte ihren Fehler `16–20 %` stärker absenken als bei `BB0` (`refine_gain_arc 0,800×` / `0,837×`, `p ≤ 0,023`).
- **`BB7`: Hinweise auf Unteranpassung statt Instabilität:** `BB7` (`lr = 1e-4`) weist die **niedrigste, ruhigste Gradientennorm aller 9 Backbones** auf (`Median 2,13`, `Max 4,17`, `0` Spikes `> 10`). Der Rückstand geht einher mit hohem Verlustboden (`cfm 0,422`, `erg 0,000867`) und kollabierender Pool-Diversität (`0,160`, `0,712× BB0`, `23/24` kleiner). Das Senken der Lernrate auf `3e-5` verlangsamte den Abstieg zusätzlich (`cfm 0,490`, `erg 0,001002`).
- **100 % Gradienten-Clipping über alle 10 Läufe:** In allen `133 200` Updates überschreitet die ungeschnittene Gradientennorm die Clipping-Grenze (`clipped_rate = 1,000`); der an AdamW übergebene Gradient hat damit immer Norm 1. AdamW skaliert danach je Parameter. Eine feste Schrittweite folgt daraus nicht.

### 2. Surrogatgültigkeit der Trainingsverluste (`w8_loss_val_correlation.csv`)

- **Der Hilfsverlust `erg` ordnet rohe Qualität und `Q_param` zuverlässig, versagt aber bei `Q` (`E_arclen` nach Adam 200):** Über die 9 Standard-Backbones (späte 3 Stände) korreliert Trainings-`erg` hoch mit `raw_e_par_sel` (`ρ = +0,900`, `p = 9,4·10⁻⁴`; ohne `BB7`: `+0,857`, `p = 0,0065`), `raw_e_arc_sel` (`+0,850`, `p = 0,0037`; ohne `BB7`: `+0,786`, `p = 0,021`) und `Q_param` (`+0,817`, `p = 0,0072`; ohne `BB7`: `+0,738`, `p = 0,037`).
- **Kein Trainingsverlust prognostiziert `Q` unter den acht Spitzennetzen:** Für `Q` (`q_e_arc_it200`) fallen sowohl `cfm` (`ρ = +0,367`; ohne `BB7`: `+0,095`, `p = 0,82`) als auch `erg` (`+0,300`; ohne `BB7`: **`0,000`**, `p = 1,00`) vollständig ab. Eine Architektur- oder Checkpoint-Auswahl allein nach Trainingsverlust ist für verfeinertes `E_arclen` ungeeignet; die nachgelagerte Solver-Auswertung (`eval_w8`) bleibt zwingend erforderlich.

### 3. Snapshot-Volatilität, exakte Dämpfung durch 3-Snapshot-`Q` & Rangstabilität (`w8_snapshot_volatility.csv`, `w8_rank_stability.csv`)

Schließt den offenen Hinweis aus „Wie gut reproduziert W8 den Piloten?“ (*„Q dämpft die Streuung durch drei Stände, wie stark, ist nicht gemessen“*):
- **Exakte Zwei-Wege-Varianzzerlegung auf `log(q_e_arc_it200)` (`24` Dichten × `3` späte Stände `9 990 / 11 655 / 13 320`):** Ein einzelner Trainingsstand streut innerhalb derselben Dichte um eine multiplikative Standardabweichung von **`×1,26` (`BB5`) bis `×1,44` (`BB1`)** (Median über die 9 Backbones **`×1,365`**; mediane Max/Min-Spanne je Dichte über die 3 Stände **`1,35–1,57×`**, 90. Perzentil **`1,95–3,34×`**).
- **Dämpfung durch `Q`:** Die geometrische Mittelung über drei späte Stände senkt die Intra-Dichte-Snapshot-SD rechnerisch um **`1 − 1/√3 = 42,3 %`**, falls die Abweichungen der drei Stände unabhängig sind (nicht geprüft) (Varianzreduktion **`66,7 %`**, Median-SD sinkt von **`×1,365` auf `×1,197`**) und reduziert den Standardfehler des 24-Dichten-Mittels um **`2,3–10,4 %`** (Median **`4,7 %`**, da die Formvarianz mit `ICC_unit = 0,844–0,932` dominiert).
- **Schwache Rangstabilität von `Q` vs. stabile Rangfolge von `Q_param`:** Über die drei späten Stände erreicht die 9-Backbone-Rangfolge bei `q_e_arc_it200` nur **Kendall `W = 0,341`** (Einzelstand-Spearman gegen `Q` nur `0,42–0,60`, alle `p ≥ 0,088`; Rang 1 wechselt in jedem Stand: `u9990 → BB5`, `u11655 → BB2`, `u13320 → BB1`). Bei `qp_e_par_it200` liegt die Konkordanz mehr als doppelt so hoch (**Kendall `W = 0,781`**, `ρ = 0,78–0,95`, alle `p ≤ 0,013`). Dies quantifiziert präzise, warum das 1-Seed-Screening die acht vorderen Netze bei `Q` nicht trennt und `TR3a` (Seed 43) sowie drei Vollbudget-Seeds (#34) erforderlich sind.

### 4. Physikalische P12-Glattheit, Metrik-Konflikt, frühe vs. späte Auswahl & Pareto-Front (`w8_inductive_bias.csv`, `w8_family_profiles.csv`)

- **Physikalische Glattheit (`v = 1`, Plan P12):** Der oben tabellierte Anstieg von `jerk_constant` (`+3 667` bis `+4 828`) entsteht bei allen neun Backbones weitgehend zusammen mit der Pfadverlängerung (`L = 1,03–1,09×`, also `L³ ≈ 1,10–1,30×`; `BB7` am unteren Ende). Bei konstanter physikalischer Geschwindigkeit (`jerk_phys = jerk_constant / L³`, `acc_phys = acc_constant / L²`) bleiben 200 Adam-Schritte über alle neun Backbones **ohne erkennbare große Änderung der Glattheit** (Median, kein Äquivalenztest, `jerk_phys_ratio = 0,901` bei `BB0` und `0,928–1,065` bei `BB1–BB8`; `acc_phys_ratio = 0,978–1,053`).
- **Universeller Metrik-Konflikt nach Verfeinerung:** Bogenlängen-Adam (`200` Schritte) treibt `E_param` bei allen neun Backbones auf das **`13,0–17,8`-Fache** von `Q_param`, während Parameterzeit-Adam `E_arclen` auf das **`6,8–11,1`-Fache** von `Q` anhebt (`BB7` 6,8).
- **Frühe vs. späte Pool-Auswahl (`bom16_e_arc_it200 / q_e_arc_it200`):** Gemeinsame Verfeinerung aller 16 Kandidaten senkt den Medianfehler gegenüber der rohen Vorauswahl (`q`) bei acht Backbones um **`1–10 %`**, bei `BB8` gar nicht (`0,898×` bei `BB0`, `0,915×` `BB6`, `0,926×` `BB2`, `0,989×` `BB1`, `1,006×` `BB8`) — die billige Roh-Vorauswahl liegt also nahe am Ergebnis der gemeinsamen Verfeinerung. Welcher Anteil des Pool-Gewinns damit erreicht ist, lässt sich aus diesem Verhältnis nicht ablesen.
- **Kosten-Qualitäts-Pareto-Front (`Panel D`):** Auf `(warme Inferenzzeit ms, Q)` sind genau drei Backbones Pareto-optimal: **`BB7` (`45 ms`, `Q = 0,127`) → `BB2` (`142 ms`, `0,105`) → `BB0` (`367 ms`, `0,102`)**. **`BB1` (`771 ms`, `87,5 Mio.`, `4,79 h`) wird von `BB0` in den Punktschätzern dominiert** (`Q = 0,1017`, praktisch gleich `BB0`, aber doppelte Laufzeit, doppelter Speicher und schlechteres `Q_param`). Der Abstand in `Q` beträgt nur `10⁻⁵`. Bei `Q_param` besteht die Front aus `BB7` (`0,098`), `BB2` (`0,086`), `BB6` (`171 ms`, `0,0527`) und `BB0` (`0,0515`).

Reproduktion der Diagnose (CPU-only, aus dem Projektstamm):
~~~powershell
$env:CUDA_VISIBLE_DEVICES = '-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w8_diagnostics.py `
  --out Kontext/2026-12-19_autonome_forschung/w8_diagnostics_replay
.venv/Scripts/python.exe -m pytest -q thesis_architecture/research_2026_12/tests/test_w8_diagnostics.py
~~~

## Reproduktion des Screenings

Die [Screening-Tabelle](w8/screen/screen_table.csv) und [Intervalle mit Mittelwert und Maximum](w8/screen/intervals.csv) beruhen auf den vollständigen VAL-Panels. In der Intervalltabelle kennzeichnet `run` den Lernratenversuch eindeutig. `late` bezeichnet den geometrisch aggregierten Vergleich, `13320` den letzten Stand. [sensitivity.json](w8/screen/sensitivity.json) enthält Metrikvergleich, Stabilität von R und Rettungsregel. BB0, BB2 und BB3 liefen vor der Umstellung der GF4-Köpfe (Commit 1ea405f2), die übrigen danach. Geändert wurden nur GF4-Zweige. BB0 wurde mit beiden Ständen ausgewertet und ergab auf allen 75 gemeinsamen Punkten denselben Wert nach 25 Adam-Schritten. Die [Kurztestanleitung](w8/README.md) nennt die Befehle für die historische CPU-Tabelle.

Reproduktion ab `thesis_architecture` in PowerShell. Der folgende Aufruf kopiert nur die benötigten Protokolle und Tabellen der neun abgeschlossenen Backbones (sowie des BB7-Rettungslaufs) in ein neues temporäres Verzeichnis. Dadurch bleibt das reine Backbone-Screening auch nach Beginn der 14 Achsenläufe reproduzierbar.

~~~powershell
$d = '../Kontext/2026-12-19_autonome_forschung'
$tmp = Join-Path $env:TEMP ('w8_report_' + [guid]::NewGuid().ToString('N'))
foreach ($name in 'BB0-s42','BB1-s42','BB2-s42','BB3-s42','BB4-s42','BB5-s42','BB6-s42','BB7-s42','BB8-s42','BB7-s42-lr3e-5') {
    $branch = if ($name.EndsWith('lr3e-5')) { 'w8_rescue' } else { 'w8' }
    $run = "runs/$branch/$name"
    foreach ($sub in '', 'eval/VAL_full_raw', 'eval/VAL_reduced_raw') {
        $dest = New-Item -ItemType Directory -Path "$tmp/$run/$sub" -Force
        $files = if ($sub) { 'manifest.json','rows.csv' } else { 'manifest.json','train_log.jsonl','summaries.jsonl' }
        foreach ($file in $files) {
            Copy-Item -LiteralPath "$d/$run/$sub/$file" -Destination $dest.FullName
        }
    }
}
$py = '../.venv/Scripts/python.exe'
$out = "$tmp/w8/screen"
& $py -m research_2026_12.w8_screen_summary --runs_dir "$tmp/runs/w8" --out_dir $out
& $py -m research_2026_12.w8_intervals $tmp --out_dir $out
& $py -m research_2026_12.w8_screen_sensitivity --runs_dir "$tmp/runs/w8" --out_dir $out
~~~
