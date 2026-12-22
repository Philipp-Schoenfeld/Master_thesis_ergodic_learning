# W6 · Neue Varianten V1–V3

Stand 22.12.2026 · Autor Claude Code (#71) · [Unabhängige Prüfung durch Codex](reviews/w6_review_r1.md). **V1 ist geprüft. Die Implementierung von V2 und V3 ist freigegeben.** Beide Läufe stehen noch aus.

## Kurzantwort

| Variante | Frage | Stand |
|---|---|---|
| **V1** Bester von 16 Kandidaten | Lohnt sich die Auswahl? | **Roh ja. Der registrierte Zeitvergleich scheitert bei allen drei Netzen.** Ein einzelner Kandidat mit mehr Adam-Schritten hat am aufgerundeten Messpunkt das kleinere E_arclen. Der Vorteil bleibt für beide U-Nets auch beim Abrunden bestehen. Die Qualität bei exakt gleicher Zeit bleibt für dit630 offen. |
| **V2** Billigere Inferenz (CFG 1, Konditionierung nur einmal berechnet) | Gleiche Qualität in weniger Zeit? | Gespeicherte Daten reichen nicht. Lauf vorbereitet, geschätzt 3 h GPU. |
| **V3** Belief-Guidance beim Sampling | Weniger Strecke bis zur Rekonstruktion? | Runner und Auswertung getestet, geschätzt 6–8 h GPU. |

## V1 · Bester von N Kandidaten

Daten: E2.1 (VAL, 24 Dichten), E2.5 (CONF25, 25 Dichten), je drei Starts, Zeiten aus E2.2T (zehn VAL-Formen). Die Regeln standen vor der Rechnung in `decisions.md` (22.12., #71). Faktoren unter 1 sprechen für 16 Kandidaten.

**V1a, ohne Verfeinerung.** Geprüft wird, ob E_arclen nach Startprojektion (S1) um mehr als 20 % sinkt. Die Auswahl minimiert E_arclen ohne Ausschluss von Randverletzungen. Auf CONF25 sind bei N = 16 für old500, dit630 und unet630 jeweils 71, 74 und 74 der 75 Gewinner zulässig, bei N = 1 jeweils 69, 75 und 75. Die Tabelle zeigt Mediane der pro Dichte gemittelten Logverhältnisse nach Rücktransformation und 95-%-Bootstrap-Intervalle.

| Netz | VAL: Faktor [KI] | CONF25: Faktor [KI] | p_Holm (CONF25, gegen 0,8) |
|---|---|---|---:|
| old500 | 0,50 [0,42; 0,59] | 0,56 [0,45; 0,60] | 9·10⁻⁸ |
| dit630 | 0,60 [0,52; 0,67] | 0,56 [0,53; 0,63] | 8·10⁻⁷ |
| unet630 | 0,50 [0,47; 0,56] | 0,49 [0,44; 0,69] | 8·10⁻⁷ |

**V1b, Zeitbudget aus gemessenen Laufzeiten.** 16 Kandidaten mit 25 Adam-Schritten gegen einen Kandidaten, der die gesparte Zeit in Adam-Schritte steckt. Geprüft wird, ob V1 höchstens 5 % schlechter ist. Alle hier verglichenen Gewinner auf CONF25 sind zulässig.

| Netz | Zeit für N = 16 + 25 Schritte | Schritte bei N = 1 in dieser Zeit | E_arclen, CONF25 | E_param, CONF25 |
|---|---:|---:|---|---|
| dit630 | 0,43 s | 94 (Messpunkt 100) | **1,55 [1,41; 1,77]** | 0,86 [0,72; 0,99] |
| unet630 | 0,90 s | 356 (Messpunkt 500) | **3,48 [3,30; 4,07]** | 0,66 [0,59; 0,73] |
| old500 | 0,91 s | 350 (Messpunkt 500) | **5,43 [5,05; 6,58]** | 0,82 [0,64; 1,00] |

- Alle drei Tests auf Nichtunterlegenheit nach E_arclen scheitern (p_Holm = 1), auf VAL ebenso.
- **Das Aufrunden gibt N = 1 mehr Zeit.** Am gewählten Messpunkt braucht dit630 0,444 s (+3,5 %), unet630 1,193 s (+32 %) und old500 1,241 s (+36 %). Beim nächstniedrigeren Messpunkt bleibt N = 16 bei beiden U-Nets unterlegen (Faktor 2,18 [1,97; 2,62] bei 200 Schritten für unet630, 3,38 [3,12; 4,43] für old500). Bei dit630 umfasst das Intervall gegen 50 Schritte sowohl Gleichstand als auch Nachteile über 5 % (1,04 [0,95; 1,16]).
- **Das Ergebnis hängt vom Maß ab.** Adam minimiert hier E_arclen. Beim selben Gewinner spricht E_param explorativ für N = 16 bei dit630 und unet630, auch am niedrigeren Messpunkt. Bei old500 liegt die ungerundete obere KI-Grenze bei 0,998, der zweiseitige Wilcoxon-p-Wert bei 0,067. Gegen 200 statt 500 Schritte liegt der Faktor bei 0,97 [0,84; 1,07]. Diese Umkehr ist weniger robust. Die E_param-Vergleiche sind ohne Holm-Korrektur.
- **Bei gleicher Schrittzahl** bleibt der Vorteil für N = 16 erhalten. Nach 25 Schritten beträgt der Faktor 0,63–0,72, nach 1 000 Schritten 0,73–0,82 (E_arclen, CONF25). Nach E_param ist er bei 1 000 Schritten nicht mehr nachweisbar. Bei der Verfeinerung wirkt neben der Auswahl auch die Kopplung der 16 Kandidaten durch Adam-SVGD.
- **Kein Merkmal des gelernten Priors:** 16 Strahlen statt einem bringen roh sogar mehr (0,42 auf CONF25).
- **Grenze:** Die Zeiten stammen von zehn VAL-Formen, die Schrittzahl K′ ist zwischen gemessenen Budgets interpoliert. Bei den U-Nets dominiert die Inferenz für 16 Kandidaten (0,83 s gegen 0,13 s). Genau das verkleinert V2, deshalb wird V1b mit dem schnellen Sampler wiederholt.

## V2 · Billigere Inferenz

**Was die gespeicherten Daten zeigen** (Stage A, VAL, ein Start je Form, `w6/v2_plan/v2_plan.csv`): CFG 1 braucht beim Sampling das 0,55-Fache der Zeit. Nach 20 Adam-Schritten liegt der mittlere Faktor bei dit630 bei 1,07 (90-%-KI 0,95–1,20), bei unet630 bei 0,95 (0,84–1,07). Gleichheit innerhalb von ±5 % ist damit weder belegt noch widerlegt.

**Planung:** Die Streuung je Form ist groß (Standardabweichung 0,33–0,36 auf der Logskala). Selbst mit zehn Starts je Form erreicht der ±5-%-Test im günstigsten Fall nur 48 % Power. Er bleibt trotzdem registriert. Dazu kommt ein Endpunkt, der die praktische Frage direkt beantwortet: Ist CFG 1 besser, wenn die gesparte Zeit in Adam-Schritte fließt?

**Entscheidung je Netz auf CONF25.** V2 erfordert bei N = 16 ohne Verfeinerung höchstens 60 % der Originalzeit und nach Abrunden der bezahlbaren Adam-Schritte einen Vorteil in E_arclen gegenüber dem Original nach 25 Schritten (V2b, Holm über drei Netze). Das Feld `accept_v2` verbindet beide Bedingungen. Die Äquivalenz nach 25 Schritten (V2a) wird gesondert geprüft. Die symmetrischen Grenzen auf der Logskala entsprechen Faktoren von 1/1,05 bis 1,05, sekundär 1/1,10 bis 1,10.

**Kontrolle (explorativ, `V2b_cached`).** CFG 1 wird zusätzlich mit CFG 2 mit Cache verglichen. Die Originalimplementierung bündelt beide CFG-Zweige in einem Batch, der Cache-Pfad wertet sie nacheinander aus. Ein unterschiedliches Testergebnis allein kann den Zeitgewinn daher keiner einzelnen Ursache zuordnen.

## V3 · Belief-Guidance

Das Netz wird während der Integration auf das Planungsziel und auf die erwartete Verringerung der Unsicherheit gelenkt (`belief_guidance.py`). Zwei Fassungen, mit Informationsterm (β = 1) und ohne (β = 0), je roh und mit 25 Adam-Schritten. Starts, Rauschen und Planer-Seeds sind mit E1.1 gepaart. Codehashes, Checkpoints und Protokoll stimmen mit E1.1 überein.

- **Einschränkung:** Der beste Kandidat wird weiter nach der ergodischen Energie gewählt, nicht nach dem Informationsterm. Das kann den Effekt verkleinern.
- **Der Informationsterm wirkt fast nur in den ersten Runden.** In sechs kurzen Testmissionen war sein Gradient in Runde 1 im Median 50- bis 98-mal so groß wie der des Planungsziels, in Runde 2 noch 1- bis 10-mal, in Runde 5 höchstens 0,22-mal. β = 1 heißt also: erst fast nur Information, später fast nur Ziel. Ein möglicher Nutzen ist deshalb vor allem in der frühen Phase zu erwarten.
- Die Guidance bewertet 32 Messorte auf der ganzen Bahn. Gefahren werden höchstens 5 Längeneinheiten, gemessen wird in festen Streckenabständen. Der Informationsterm schätzt die Verringerung der Varianz spektraler Koeffizienten.
- Je Kernel und Verfeinerungsstufe müssen p_Holm < 0,05 und mindestens 10 % Rückgang des Mittelwerts gegenüber dem ungelenkten Arm zusammen vorliegen. Holm umfasst je vier Vergleiche für RMDT90 und für mittleres H bei D = 1–60. Über beide Familien beträgt die Fehlerschranke 10 %. Bei vorzeitigem Ende bleibt RMDT konservativ bei 60. Ein nur über beobachtete Strecken gebildetes H ist rein deskriptiv.

## Reproduktion

```text
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v1 --run e2_1_curves_val  --time_run e2_2t_time_val --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v1 --run e2_5_curves_conf --time_run e2_2t_time_val --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py plan_v2 --out <neu>
```

Tabellen: `w6/v1_val`, `w6/v1_conf`, `w6/v2_plan`. V2 und V3 laufen über `runs/logs/w6_chain.ps1 -Stage v2` und `-Stage v3`. Der Code ist freigegeben, beide Stufen starten in der registrierten Reihenfolge nach E1.6.
