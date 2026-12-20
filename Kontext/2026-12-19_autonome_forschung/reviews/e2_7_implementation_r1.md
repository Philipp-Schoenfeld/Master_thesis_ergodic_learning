# E2.7 · Unabhängiges Implementierungsreview (#41), Claude Code, 20.12.2026

Geprüft: `thesis_architecture/research_2026_12/analyze_e27.py` und `tests/test_e27.py` (Codex, Commit
1c74b3f4), gegen `reviews/e2_7_protocol_r1.md`, `e2_7_protocol_review_claude_r1.md` und die echten
Spaltennamen und Voreinstellungen von `run_prior_quality.py` / `time_end_to_end.py` (Smoke-CSV
`runs/w4_curves_s2`, `runs/w4*_time*`).

**Urteil: freigegeben für den bisher implementierten Teil (Auswahl, Deadline, F2d-Kontraste, Diagnosehelfer),
mit zwei Prüferkorrekturen. Der noch fehlende Teil (siehe unten) braucht vor CONF25 ein eigenes Review.**

## Geprüft und korrekt

- `failure`: Paarung über Form, Seed, Layout und Start, Referenz nur zulässig, endlich, positiv und mit passender Zielmetrik; R_frozen muss exakt dem im Lauf verwendeten `R_<metric>` entsprechen. Ausfall = unzulässiger Gewinner oder E > 2 R.
- `freeze`: Nur VAL ohne Hindernisse, Pool 16, 16 ODE-Schritte, Stufe S3 bei 100 Iterationen; A und greek_upper_0 werden zu einer Dichte zusammengelegt (je halbes Gewicht, 24 gleich gewichtete Dichten); Rang = (gewichtete Ausfallrate, Median der Dichtemediane von E/R), dann Methoden-ID. Methoden- und Solvernamen stimmen mit `run_prior_quality.METHODS/SOLVERS` überein; Sun-Prüfpunkt 100 existiert (Kappung erst bei 600).
- `measurements`: verlangt genau die Budgets 0/25/100/500 mit Wiederholungen 0–2, gleiche Eingaben, gleichen Gewinner und E innerhalb rtol 1e-5; fehlende Zeiten → fehlend, Abweichungen → Abbruch (keine Bestenauswahl). Die Smoke-Wiederholungen sind bitgleich.
- `deadline_failure`: rückblickend größtes Budget mit Medianzeit ≤ Deadline, kein Budget → Ausfall, feste Variante zählt Überschreitungen als Ausfall, fehlende Referenz → None.
- `missed_modes`: Trennung der geschlossenen 2σ-Ellipsen über das Dualkriterium max_t t(1−t)·δᵀ((1−t)Cᵢ+tCⱼ)⁻¹δ > 4 (die Funktion ist konkav in t, daher genügt die beschränkte skalare Optimierung); Treffer über den kleinsten quadrierten Mahalanobis-Abstand je Segment ≤ 4 (Tangente zählt). Mathematisch korrekt.
- `contrasts`: Differenz Baseline − Netz je Dichte (Mittel über Seeds), Cluster-KI über Dichten, Wilcoxon, Holm über genau sechs Tests; leerer Kontrast → p = 1 (`stats.wilcoxon_units`), Rohzahlen gerettet/verschlechtert/beidseitig mit Fehlzahl.
- `main`: SHA-256 aller Eingaben vor und nach der Analyse, Ausgabe mit Modus `x` (kein Überschreiben).

## Befunde

| ID | Schwere | Befund | Status |
|---|---|---|---|
| I1 | wesentlich | Deadline ohne Spielraum (Protokollbefund M1). | **Behoben vom Prüfer:** `DEADLINE_MARGIN = 1.10`, Ausgabe enthält `deadline_margin` und `baseline_seconds_at_100`; Test zeigt ein CONF25-Paar, das 4 % langsamer ist und ohne Spielraum auf ein fehlschlagendes 25-Schritt-Ergebnis zurückfiele. |
| I2 | gering | `stagnation` gab für „keine Referenz", „ungültig bei 200" und „Nullbasis" gleichermaßen None zurück; das Protokoll verlangt getrennte Zählung. | **Behoben vom Prüfer:** gibt jetzt eine Kategorie zurück (`no_reference`, `missing_end`, `invalid_at_200`, `zero_baseline`, `passed`, `stagnated`, `improved`); alle Fälle getestet. |
| I3 | gering | `freeze` bricht bei fehlendem Arm mit KeyError statt mit erklärender Meldung ab. | Offen, unkritisch (bricht laut ab). |
| I4 | offen | Noch nicht implementiert: S1-Rekonstruktion des Siegerindex (Ruck, Komponentenübergänge), feste Starts mit drei Planner-Seeds, Endpunkt am Ende (1000 / Sun 600), E-Faktoren 1,5/1,1, E_param-Sensitivität (für Sun Pflicht, M2), Strata (Familie, Layout, Komponentendistanz, Länge ≤ 6,1), GMM-Parameterquelle für `missed_modes`, Zählung der CONF25-Baselinepaare über der Deadline (M1). | Teil von #25, eigenes Review vor CONF25. |

Tests: `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider thesis_architecture/research_2026_12/tests/test_e27.py` → 6 bestanden.

Runde 2: Codex prüft die beiden Prüferkorrekturen I1/I2 (nur `freeze`, `stagnation` und die zwei Tests).
