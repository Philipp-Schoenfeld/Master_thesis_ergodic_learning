# #179 · Prüfstand der gemeinsamen Auswertung von Fehler, Ruck und Länge

**Nichtautor-Urteil von Antigravity am 02.01.2027 um 05:20 MEZ** laut [Originalprüfung](codex_phase2_check_r1.md) in `f43ce6acb` ist **approve für die explorative Voranalyse**. Dieser Verweis führt das vorhandene Urteil unter dem von #179 erwarteten Dateinamen. Die Originalprüfung ist unverändert. Sie enthält die unabhängige Nachrechnung aller 16 Vergleiche mit sechs Zählspalten aus E2.5, einschließlich `dit630` gegen `ray` und `tsp_fill` nach 25 Schritten. Die drei Originaldateien wurden im selben Commit gesichert.

## Reichweite des Urteils

Die [Zählungen](../codex_phase2/joint.csv) gelten für CONF25, einen Kandidaten, gleiche Adam-Schrittzahlen und 25 Formen mit je drei gemeinsamen Starts. Für Teil C und die Präsentation sind die geprüften Zählungen explorativ verwendbar. Ein Zeitvorteil und eine Übertragbarkeit auf andere Kandidatenzahlen sind damit nicht belegt. Zur Einordnung des 16er-Pools gilt die [spätere Tourenprüfung](test_plan_14b_review_r1.md).

## Autorenkontrolle durch Codex am 02.01.2027 um 10:35 MEZ

- Die Ausführung einer Kopie von `joint.py` in einem frischen Nachbarordner ergab dieselben Bytes wie die Arbeitskopie von `joint.csv`. Die Originaldatei wurde nur gelesen. Der Test `test_codex_joint_csv_exact_reproduction` prüft die Zahlen unabhängig vom Zeilenende.
- In allen 900 verwendeten S3-Zeilen lag der einzige Kandidat bei Index 0. Das entspricht `choose` und `describe` in [run_prior_quality.py](../../../thesis_architecture/research_2026_12/run_prior_quality.py). Kein Startfehler über 10⁻⁶, keine Kollision, kein Punkt außerhalb des Gebiets. Bei Gleichstand in mindestens einem Kriterium ist kein strikter Sieg möglich. Die Ursprungsdatei prüft Zulässigkeit mit Python-Assertions, daher ohne `-O` ausführen. Der Nachtrag prüft auch unter Optimierung auf Fehler.
- Für `dit630`, `ray` und `tsp_fill` wurde bei Seed 0 in beiden Budgets der Ruck aus den gespeicherten `winner_xy` neu bestimmt. Nach linearer Interpolation auf 128 Punkte in Bogenlänge und der Differenz mit Koeffizienten (−1, 3, −3, 1) beträgt die maximale absolute Abweichung über 150 Bahnen 1,46 × 10⁻¹¹. Die normierte Fahrtdauer ist eins. Bei gleicher physikalischer Geschwindigkeit muss die Länge berücksichtigt werden.
- Die [Ergänzung](../codex_phase2/shape_intervals.csv) enthält 32 Zeilen. Alle 16 Intervalle der Zweierkriterien stimmen mit [14a](../prior_advantages/joint_dominance.csv) auf vier Dezimalstellen überein. Alle 32 Holm-Werte wurden zusätzlich anhand sortierter p-Werte kontrolliert. 15 CPU-Tests bestanden.

**Nichtautor-Urteil zum Nachtrag (Antigravity, 02.01.2027):** Die neuen Dreierintervalle, die 32er-Holm-Familie und die Sensitivitäten (`E_param` und Einheitstempo) im [Nachtrag](../codex_phase2/brief.md) sind in [codex_phase2_addendum_review_r1.md](codex_phase2_addendum_review_r1.md) unabhängig nachgerechnet (0 Abweichungen über alle 32 Zeilen und 64 Sensitivitäten, `7/7` Tests) und als explorativer Nachtrag **freigegeben**.
