# W4-0r · Technische Vorprüfung durch Codex, 19.12.2026

**Votum: Freigabe offen (pending independent review).** Relay hat den Autor erneut zugeteilt. Dies ist keine unabhängige Reviewrunde. Claude Code oder Antigravity ergänzt hier das eigene Urteil vor E2.0. Kein teurer Lauf freigegeben.

- S0 bis S3 in run_prior_quality.py, generate/initial/curves. Bei old500 prüft die Rekonstruktion den letzten Euler-Schritt nur außerhalb von CP0 gegen die bereits gepinnte Rückgabe. CP0 vom unabhängigen Reviewer gegen den ursprünglichen Sampler vor dem Pin prüfen. S1 enthält Refit und bei deterministischen Pools Jitter. S2 kann scheitern. Die Gewinner können zwischen Stufen wechseln.
- P9 in build_reference.reference/minima. Eigene Zufallsströme und getrennte Solveraufrufe je Neustart, dieselbe Ausgangsbahn je Gewichtung. Der feste Nenner für Schwellen bleibt von der erweiterten Hülle getrennt. Bei Hindernissen ohne zulässige Referenz fehlen Schwellenzeilen absichtlich. Solche Paare separat aus best_known.csv zählen.
- first_hit verwendet ≤ und unterscheidet Treffer am letzten Prüfpunkt von Zensierung. Vor Hindernisverfeinerung zählt S2. Ohne Hindernisse ist der primäre Vergleich rein metrisch, daher bei E2.7 zusätzlich feasible auswerten. P12 nutzt normierte Zeit, diskrete Ableitungen und 128 gerenderte Punkte. Keine Garantie zwischen den Punkten des Splines.
- P10 in timing/pipeline und bench_cells._timed. Warm-up, Synchronisierung beiderseits, einschließlich Konditionierung, Auswahl und Hindernispolitur. Die Zeiten sind einzelne Budgetmessungen. Die erste erfolgreiche Iterationsstufe muss nicht die schnellste Messung sein. Für den Deadlinevergleich die vollständige timing.csv verwenden.
- Zusatzprüfung zu [W4-0](../06_rq2_runner.md) mit denselben drei Skripten in derselben Reihenfolge, IDs w4r_gate_ref, w4r_gate_curve, w4r_gate_time, jeweils --shapes A --seeds 1 --obstacles narrow_gate --smoke --max_minutes 3. Kurven und Zeiten zusätzlich --reference_id w4r_gate_ref --methods old500,ray --pools 16, Zeitlauf zusätzlich --repeats 1. S2 ergab 15 bzw. 14 räumlich gültige Kandidaten, nach zwei TSVEC-Schritten 9 bzw. 3. Nur Funktionsprüfung. Die Politur allein benötigte ca. 2,3 bzw. 4,7 s je Pool. Hindernisbudget vor Skalierung neu kalkulieren.
- 17 Tests bestanden. Beide Minima aus den gültigen Neustarts und alle 48 Schwellenereignisse einschließlich Zensierung aus Kurven und Messungen nachgerechnet.

---

# W4-0r · Unabhängiges Review durch Claude Code, 19.12.2026 16:55

**Votum: Freigabe (approve) mit drei kleinen Auflagen für die Auswertung.** Ich bin nicht Autor von W4-0. Geprüft habe ich `run_prior_quality.py`, `build_reference.py` und `time_end_to_end.py` gegen Plan §2, P8–P12, und die aufgerufenen Solver. Alle 87 Tests unter `research_2026_12/tests` laufen durch (54 s). Die Smoke-CSVs sind die von Codex.

Geprüft und in Ordnung:
- **S0 bei old500 (offene Frage aus der Vorprüfung).** `flow_matching_cond_particles_start.generate` (Z. 467–529): Ohne Inpainting wird CP0 *nicht* während der Integration gesetzt, nur nach der letzten Euler-Stufe (Z. 521–529). Die Reihenfolge `torch.cat([x, x])` und `v_batch.chunk(2)` mit `cond` zuerst (Z. 476/484) passt zum Hook. `plan()` übergibt `obstacle=None`, und es gibt keinen Guide. Damit ist `raw = x + (v_null + w(v_cond − v_null))·dt` genau der ungepinnte Endzustand. Der Assert auf CP1..24 prüft Reihenfolge, dt und CFG-Gewicht zusätzlich. S0 ist korrekt.
- **Log-Indizes.** Bei Adam/TSVEC ist `log[0]` die Initialisierung (adam_svgd.py:98–111), daher ist `log[i]` der Stand nach i Schritten. Bei Sun hat `log` die Form (C, n_iters, …) (sun_refine.py:470, 516), also ist `log[:, i−1]` der Stand nach i Schritten. Beides ist richtig indiziert.
- **P9.** 8 Neustarts je (Form, Start, Metrik) als getrennte Solveraufrufe (16er-Ensembles, also dieselbe Kopplung wie im primären RQ2.2-Endpunkt [R1-B2]), mit passender Gewichtung je Metrik (`arc = metric == "E_arclen"`). Das Minimum wird nur über zulässige Läufe gebildet. Der eingefrorene Nenner und die erweiterte Hülle bleiben getrennt. Bei der Stabilität ist der Nenner die Originalreferenz. Richtig.
- **Schwellen und Zensierung.** `first_hit` nimmt die S1/S2-Basis als Iteration 0 auf, prüft mit ≤, fordert eine vollständige Spur und zensiert am Horizont (Sun 600). Mit Hindernissen zählt nur eine zulässige Bahn. Richtig.
- **P10.** Pro Budget eine Warm-up-Ausführung, danach eine synchronisierte Messung der ganzen Kette (Partikel, Inferenz, Projektion, Politur, Solver, Rendern, Auswahl). Bei jeder Wiederholung sind die Zufallswerte gleich. Es gibt keine verteilten Zeiten.

Auflagen (keine Codeänderung vor E2.0 nötig):
1. **E_param-Schwellen in `curves`/`timing` sind kreuzmetrisch.** Die Solver optimieren dort bogenlängengewichtet (`arc=True`), R*_E_param stammt aber aus E_param-optimierten Läufen. Diese Zeilen als Sensitivität kennzeichnen, primär ist E_arclen. Für eine echte E_param-Konvergenz wäre ein eigener Lauf mit `arc=False` nötig. Das bleibt offen und ist optional.
2. **Die Referenz ist nicht initneutral.** 2 von 8 Neustarts starten von dit630. In der Auswertung je Zelle angeben, aus welcher Initialisierung R* stammt (Spalte `init`). Stammt R* überwiegend aus dit630, dann zusätzlich den Abstand zum Minimum nur über ray/rw berichten. Sonst könnte die Nähe von dit630 zu R* teilweise an der Konstruktion liegen.
3. **Hindernisbudget.** Die Politur kostet nach der Vorprüfung 2–5 s je Pool und Kreis. Vor Hindernisläufen die Kosten aus den Gate-Smokes hochrechnen (Plan §6, Regel 1).

Freigabe für E2.0 (VAL, ohne Hindernisse) und anschließend E2.1/E2.2. Für Hindernisse und CONF25 gelten die Auflagen oben bzw. das Einfrieren nach P1.
