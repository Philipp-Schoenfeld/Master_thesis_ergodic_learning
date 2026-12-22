# W6 · Neue Varianten V1–V3

Stand 22.12.2026 · Autor: Claude Code (#71) · **Status: noch nicht unabhängig geprüft.** Es gibt nur eine [Vorprüfung durch den Autor](reviews/w6_precheck_77.md) ohne Urteil. V1 ist ausgewertet. V2 und V3 sind vorbereitet, aber noch nicht gelaufen.

## Kurzantwort

| Variante | Frage | Stand |
|---|---|---|
| **V1** Bester von 16 Kandidaten | Lohnt sich die Auswahl? | **Roh ja, bei gleicher Rechenzeit nein.** Nach E_arclen ist ein einzelner Kandidat mit mehr Adam-Schritten besser. Nach E_param ist es bei dit630 und unet630 umgekehrt, bei old500 ist kein klarer Unterschied nachweisbar. V1 ist nach der vorab festgelegten Regel **nicht angenommen**. |
| **V2** Billigere Inferenz (CFG 1, Konditionierung nur einmal berechnet) | Gleiche Qualität in weniger Zeit? | Gespeicherte Daten reichen nicht. Lauf vorbereitet, geschätzt 3 h GPU. |
| **V3** Belief-Guidance beim Sampling | Weniger Strecke bis zur Rekonstruktion? | Runner und Auswertung getestet, geschätzt 6–8 h GPU. |

## V1 · Bester von N Kandidaten

Daten: E2.1 (VAL, 24 Dichten), E2.5 (CONF25, 25 Dichten), je drei Starts, Zeiten aus E2.2T (zehn VAL-Formen). Die Regeln standen vor der Rechnung in `decisions.md` (22.12., #71). Faktoren unter 1 sprechen für 16 Kandidaten.

**V1a, ohne Verfeinerung.** Geprüft wird, ob E_arclen um mehr als 20 % sinkt.

| Netz | VAL: Faktor [KI] | CONF25: Faktor [KI] | p_Holm (CONF25, gegen 0,8) |
|---|---|---|---:|
| old500 | 0,50 [0,42; 0,59] | 0,56 [0,45; 0,60] | 9·10⁻⁸ |
| dit630 | 0,60 [0,52; 0,67] | 0,56 [0,53; 0,63] | 8·10⁻⁷ |
| unet630 | 0,50 [0,47; 0,56] | 0,49 [0,44; 0,69] | 8·10⁻⁷ |

**V1b, gleiche gemessene Zeit.** 16 Kandidaten mit 25 Adam-Schritten gegen einen Kandidaten, der die gesparte Zeit in Adam-Schritte steckt. Geprüft wird, ob V1 höchstens 5 % schlechter ist.

| Netz | Zeit für N = 16 + 25 Schritte | Schritte bei N = 1 in dieser Zeit | E_arclen, CONF25 | E_param, CONF25 |
|---|---:|---:|---|---|
| dit630 | 0,43 s | 94 (Messpunkt 100) | **1,55 [1,41; 1,77]** | 0,86 [0,72; 0,99] |
| unet630 | 0,90 s | 356 (Messpunkt 500) | **3,48 [3,30; 4,07]** | 0,66 [0,59; 0,73] |
| old500 | 0,91 s | 350 (Messpunkt 500) | **5,43 [5,05; 6,58]** | 0,82 [0,64; 1,00] |

- Alle drei Tests auf Nichtunterlegenheit nach E_arclen scheitern (p_Holm = 1), auf VAL ebenso.
- **Der gewählte Messpunkt gibt N = 1 etwas mehr Zeit.** Mit dem nächstniedrigeren Messpunkt bleiben die U-Nets klar unterlegen (Faktor 2,2 bei 200 Schritten für unet630, 3,4 für old500). Bei dit630 liegt N = 16 dann gleichauf: 1,04 [0,95; 1,16] gegen 50 Schritte.
- **Das Ergebnis hängt vom Maß ab.** Adam minimiert hier E_arclen. Mehr Schritte helfen diesem Maß direkt, E_param dagegen kaum. Mehr Kandidaten verbessern beide. Bei old500 reicht das KI für E_param bis 1,00, und gegen 200 statt 500 Schritte liegt der Faktor bei 0,97 [0,84; 1,07]. Dort ist die Umkehr also nicht belegt. Diese Abhängigkeit gehört zur offenen Entscheidung E_param oder E_arclen.
- **Bei gleicher Schrittzahl** bleibt der Auswahlgewinn erhalten: nach 25 Schritten 0,63–0,72, nach 1 000 Schritten 0,73–0,82 (E_arclen, CONF25). Nach E_param ist er bei 1 000 Schritten nicht mehr nachweisbar.
- **Kein Merkmal des gelernten Priors:** 16 Strahlen statt einem bringen roh sogar mehr (0,42 auf CONF25).
- **Grenze:** Die Zeiten stammen von zehn VAL-Formen, die Schrittzahl K′ ist zwischen gemessenen Budgets interpoliert. Bei den U-Nets dominiert die Inferenz für 16 Kandidaten (0,83 s gegen 0,13 s). Genau das verkleinert V2, deshalb wird V1b mit dem schnellen Sampler wiederholt.

## V2 · Billigere Inferenz

**Was die gespeicherten Daten zeigen** (Stage A, VAL, ein Start je Form, `w6/v2_plan/v2_plan.csv`): CFG 1 braucht beim Sampling das 0,55-Fache der Zeit. Nach 20 Adam-Schritten liegt der mittlere Faktor bei dit630 bei 1,07 (90-%-KI 0,95–1,20), bei unet630 bei 0,95 (0,84–1,07). Gleichheit innerhalb von ±5 % ist damit weder belegt noch widerlegt.

**Planung:** Die Streuung je Form ist groß (Standardabweichung 0,33–0,36 auf der Logskala). Selbst mit zehn Starts je Form erreicht der ±5-%-Test im günstigsten Fall nur 48 % Power. Er bleibt trotzdem registriert. Dazu kommt ein Endpunkt, der die praktische Frage direkt beantwortet: Ist CFG 1 besser, wenn die gesparte Zeit in Adam-Schritte fließt?

**Kontrolle (explorativ, `V2b_cached`):** Der registrierte Vergleich läuft gegen das Original ohne Cache. Ein Vorteil könnte also allein vom Cache kommen. Deshalb wird CFG 1 zusätzlich gegen CFG 2 mit Cache bei gleicher Zeit verglichen. Das kostet keine GPU-Zeit.

## V3 · Belief-Guidance

Das Netz wird während der Integration auf das Planungsziel und auf die erwartete Verringerung der Unsicherheit gelenkt (`belief_guidance.py`). Zwei Fassungen, mit Informationsterm (β = 1) und ohne (β = 0), je roh und mit 25 Adam-Schritten. Starts, Rauschen und Planer-Seeds sind mit E1.1 gepaart. Codehashes, Checkpoints und Protokoll stimmen mit E1.1 überein.

- **Einschränkung:** Der beste Kandidat wird weiter nach der ergodischen Energie gewählt, nicht nach dem Informationsterm. Das kann den Effekt verkleinern.
- **Der Informationsterm wirkt fast nur in den ersten Runden.** In sechs kurzen Testmissionen war sein Gradient in Runde 1 im Median 50- bis 98-mal so groß wie der des Planungsziels, in Runde 2 noch 1- bis 10-mal, in Runde 5 höchstens 0,22-mal. β = 1 heißt also: erst fast nur Information, später fast nur Ziel. Ein möglicher Nutzen ist deshalb vor allem in der frühen Phase zu erwarten.
- Die Guidance bewertet die ganze Bahn, gefahren werden höchstens 5 Längeneinheiten.

## Reproduktion

```text
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v1 --run e2_1_curves_val  --time_run e2_2t_time_val --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py v1 --run e2_5_curves_conf --time_run e2_2t_time_val --out <neu>
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_w6.py plan_v2 --out <neu>
```

Tabellen: `w6/v1_val`, `w6/v1_conf`, `w6/v2_plan`. V2 und V3 laufen über `runs/logs/w6_chain.ps1 -Stage v2` und `-Stage v3`, **erst nach dem Implementierungsreview**.
