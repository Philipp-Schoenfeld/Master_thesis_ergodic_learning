# E2.7 · Modellübergreifende Protokollprüfung (#40), Claude Code, 20.12.2026

Geprüft: `reviews/e2_7_protocol_r1.md` (Codex), Abschnitt „RQ2.5 / E2.7" in `02_research_plan.md`,
dazu gegen den Code `run_prior_quality.py` (Methoden, Budgets, Sun-Gewichtung, Referenzladen),
`time_end_to_end.py`, `analyze_e27.py` und die Smoke-Ausgaben `runs/w4_*`. Zum Zeitpunkt der Prüfung
existieren **keine E2.1- oder E2.2T-Daten** (E1.1 läuft noch, E2.1 und E2.2T sind dahinter gekettet).
Die Ergänzungen unten sind daher Präregistrierung, keine nachträgliche Anpassung.

**Urteil: freigegeben mit zwei bindenden Ergänzungen (M1, M2).** Keine blockierenden Befunde.
Die Codex-Präzisierungen 1–4 (Zulässigkeitsfilter, Deadline-Protokoll, Zuordnung, Strata) sind
korrekt und im Code wiederzufinden. Die sechs primären Tests (F2d) bleiben unverändert.

## Befunde

| ID | Schwere | Befund | Entscheidung |
|---|---|---|---|
| M1 | wesentlich | **Deadline auf Messerschneide.** Die Deadline ist genau der VAL-Median der Baseline bei 100 Schritten. Die Kosten pro Iteration hängen kaum von der Form ab, also liegt die Baseline auf CONF25 bei etwa der Hälfte der Paare knapp über der Deadline und fällt durch Zeitjitter auf Budget 25 zurück. Damit wäre der Deadline-Endpunkt systematisch gegen die Baseline verzerrt und verrauscht. | **Übernommen:** Deadline = 1,10 × VAL-Median der Baseline bei 100 (vorab fest, beide Arme gleich). Zusätzlich je Solver berichten, wie viele CONF25-Baselinepaare Budget 100 trotzdem verfehlen. Liegt dieser Anteil über 10 %, gilt der Deadline-Endpunkt als unzuverlässig und wird nur deskriptiv berichtet (der Holm-Platz bleibt reserviert). In `analyze_e27.freeze` umgesetzt (`DEADLINE_MARGIN`). |
| M2 | wesentlich (Interpretation) | **Zielmetrik bei Sun.** `run_prior_quality` gewichtet Adam und TSVEC nach Bogenlänge, Sun aber nach Parameterzeit („arc except Sun"). Ein E_arclen-Ausfall von Sun misst daher auch die Zielverschiebung, nicht nur Solverversagen. Der gepaarte Vergleich Baseline gegen Netz bleibt gültig, weil beide Arme Sun nutzen. | **Übernommen ohne Änderung der Testfamilie:** Für Sun ist der E_param-Ausfall bei 100 Schritten (gegen R_frozen(E_param) auf derselben Siegerbahn) **pflichtmäßig mitzuberichten**. Widersprechen sich E_arclen und E_param bei Sun in Vorzeichen oder Signifikanz, wird für Sun keine Ausfallminderung behauptet. |
| m1 | gering | Budgetraster 0/25/100/500 ist grob: Das Netz bekommt bei der Deadline vermutlich nur 25 Schritte, obwohl es etwa 80 bezahlen könnte. | Konservativ gegen das Netz, kein Risiko eines falschen Nutzens. Als Grenze im Bericht nennen, keine Planänderung. |
| m2 | gering | Für die Modusdiagnose muss die Bahn als dicht ausgewertete Spline vorliegen, nicht als Kontrollpolygon. | Bindend für die Implementierung in #25 (mindestens 512 Punkte). |
| m3 | gering | Smoke-Wiederholungen von `time_end_to_end` sind bitgleich (max. relative E-Abweichung 0, kein Gewinnerwechsel in 3 Smoke-Läufen). Die strikte Konsistenzprüfung in `measurements()` ist also realistisch. | Keine Änderung. |

## Freigabestatus

Protokoll E2.7 ist mit M1 und M2 **modellübergreifend freigegeben** (Codex Autor, Claude Code Prüfer).
Die Codeänderung für M1 stammt vom Prüfer und braucht die Verifikation in Runde 2 durch Codex (siehe
`e2_7_implementation_r1.md`).
