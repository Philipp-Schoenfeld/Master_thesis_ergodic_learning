# W3-0r Implementierungsreview der Forschungsbibliothek, Runde 1

Datum: 2026-12-19 · Prüfer: Claude Code · Gegenstand: `thesis_architecture/research_2026_12/` aus Commit 25512138
(`ro_db`, `fingerprint`, `rng_streams`, `horizons`, `belief_metrics`, `recovery`, `stats`) gegen Spec §3a Punkte 3–6, 8,
11, 12 und Plan P3–P7, P11.

**Einschränkung:** Der Relay hat das Review dem Autor (Claude Code) zugewiesen. Es ist ein kritisches Selbstreview mit
Code-Lektüre, Tests, Hand-Nachrechnung und einem echten Archiv-Replay. Nach Spec §6 bleibt die Bibliothek
**„pending independent review“**, bis ein anderer Agent (Codex) Runde 2 bestätigt. Dafür ist ein Folge-Subtask angelegt;
er kann mit dem Runner-Review W3-1r zusammengelegt werden.

## Urteil

**approve mit kleinen Korrekturen (angewendet).** Kein blockierender Befund. Zwei inhaltliche Hinweise (M1, M2) betreffen
nicht den Code, sondern die Auswertung und gehen als Pflichtangaben in die E1-Auswertung.

## Geprüfte Punkte

| Punkt | Prüfung | Ergebnis |
|---|---|---|
| KL-Richtung | `belief_change` = KL(p_t ‖ p_{t-1}), Fehler zur Wahrheit = KL(truth ‖ belief), wie Spec RQ1.2 und P7 | ok |
| Epsilon/Normierung | Clip bei 0, Normierung, ohne Masse uniform, Mischung (1-α)q + αu mit α = 1e-3; Wahrheit identisch | ok, dokumentiert |
| Nullmittel-Prior | μ ≡ 0 → uniform; Runde 0 im Replay: Hellinger 0,62, Varianzsumme 4096 = 64² · 1 | ok |
| Negative Mittelwerte | werden geklippt, Anteil als `neg_mass_frac` ausgegeben | ok, aber siehe M1 |
| Unsicherheits-Proxy | Summe der Randvarianzen (nicht σ-Summe wie `total_uncertainty`) | ok |
| Gemeinsamer Informationsgewinn | Kettenregel ½[logdet(K_all+s²I) − logdet(K_old+s²I)] − n_new·log s = ½ logdet(I + s⁻² K_new\|old): algebraisch nachgerechnet; `noise` ist wie in `GPBelief` eine Standardabweichung (`belief.py:134`) | ok |
| Anhaltende Erholung | letzter Index unter Schwelle +1; Lücken im Inneren werfen; admin-zensierte Läufe primär „nicht erholt“ | ok |
| Mittelwerte nie nur über Erfolge | `rmdt_conservative` zählt Nicht-Erholte mit τ; `recovered_fraction_curve` über alle Läufe | ok |
| Kaplan-Meier/RMST | Risikomenge `t ≥ u` (Zensur bei gleicher Zeit im Risiko), Stufenintegral bis τ | ok |
| Cluster-Bootstrap | zieht ganze Cluster, Statistik über die Einheiten der gezogenen Cluster | ok |
| Pseudoreplikation | `paired_unit_differences` mittelt erst je Basisform, wirft bei ungepaarten Schlüsseln | ok |
| Holm, Wilson, Vorzeichen-Permutation | gegen Lehrbuchformeln geprüft; exakte Enumeration bis 16 Cluster, sonst MC mit +1 | ok |
| Horizonte | linear/Stufe, keine Extrapolation (NaN), doppelte Distanzen behalten den letzten Wert; `observation_mask` = Beobachtungen mit D ≤ Horizont | ok |
| Messpunkte ds | Fortsetzung über Runden, Rundungstoleranz 1e-9·ds, Nulllängen-Segmente | ok |
| Rauschpaarung | Wert k hängt nur von (Strom-Seed, k) ab; Test zeigt identisches Rauschen für zwei Planer mit gleicher Messfolge | ok |
| Startverteilung | gleichverteilt auf [0,1; 0,9]², nur aus (Familie, Form, Seed) → wahrheitsunabhängig | ok, siehe m4 |
| Archiv-Schreibschutz | `mode=ro` + `query_only`; WAL-DBs `immutable=1` oder Temp-Kopie | ok, siehe m1/m2 |
| Fingerprint | Konfiguration + Checkpoint-Hashes + explizite Code-Dateien; Prüfung vor jedem Schreiben; nicht-leerer Ordner ohne Manifest wird verweigert | ok, siehe m3 |

## Archiv-Replay (Abnahmekriterium)

`replay_belief_metrics.py` (neu) auf
`transfer/15_12_26/.../exploration_comparison_screen_s13_as_L40.db`, Form `A`, 16 Läufe (8 Methoden × 2 Varianten, RBF;
diese DB enthält nur RBF) × 5 Runden + Prior. Ausgabe: `bench/replay_s13_A.csv`, `bench/replay_s13_A.png`.

- Dekodierung und Orientierung stimmen: neu gerechnetes `belief_rmse` weicht vom gespeicherten um höchstens 1,0e-5 ab
  (float16-Blobs).
- Archiv unverändert: Dateianzahl und Zeitstempel im DB-Ordner gleich (die vorhandene `-shm` vom 19.12. 11:00 stammt aus
  W0a, Befund F6). Zugriff lief über `immutable=1`.
- Kurven plausibel: Hellinger fällt von 0,62 (Prior) auf 0,24–0,30 nach Runde 5; die Varianzsumme fällt monoton
  (4096 → 60–1200, `gpgoal` am langsamsten); die Belief-Änderung ist in den ersten Runden am größten und fällt dann.

## Befunde

**M1 (major, Auswertung, kein Codefehler): hoher Klippanteil.** Im Replay liegt `neg_mass_frac` bei Median 16 %,
Maximum 35 % der absoluten Masse von μ. Alle dichtebasierten Metriken (Hellinger, KL, Belief-Änderung) beziehen sich
also auf die geklippte Belief-Dichte. Das ist vorab festgelegt und bleibt so. Vorschlag: `neg_mass_frac` je Runde in
jeder E1-Tabelle mitberichten, und `belief_rmse` (rohes μ, kein Klippen) als klippfreie Kontrolle danebenstellen.
→ angenommen, als Auswertungspflicht in `decisions.md`.

**M2 (major, Auswertung): KL(truth ‖ belief) hängt stark am Boden α.** Über alle Runden von Form A:
α = 1e-4 / 1e-3 / 1e-2 gibt KL-Median 0,54 / 0,47 / 0,39 und Maximum 3,18 / 2,46 / 1,71; Hellinger nur
0,341 / 0,335 / 0,317. KL steigt nach Runde 1 teils über den Prior-Wert (Belief konzentriert, Wahrheitsmasse fällt auf
den Boden). Bestätigt die Wahl im Plan: Hellinger ist der primäre Endpunkt, KL nur sekundär und mit
α-Sensitivität {1e-4, 1e-3, 1e-2}. → angenommen.

**m1 (minor, behoben): Kopie-Fallback ohne `-journal`.** Bei einem heißen Rollback-Journal kopierte `open_ro` nur DB und
`-wal`. Die Kopie hätte halb geschriebene Seiten ohne Rücksetzung gelesen. Jetzt werden `-wal` und `-journal`
mitkopiert. Test `test_copy_fallback_takes_journal_along`.

**m2 (minor, behoben, Doku): `immutable=1` nur für statische Archive.** Ohne Sperren wären Lesezugriffe auf eine DB, in
die ein laufendes Experiment noch schreibt, inkonsistent. Der Modul-Docstring sagt das jetzt. Eigene laufende DBs normal
öffnen.

**m3 (minor, für W3-1/W4-0): Code-Identität nur so gut wie die Dateiliste.** `fingerprint` hasht nur die übergebenen
Dateien, keine transitiven Importe. Die Runner müssen alle numerisch relevanten Module angeben (mindestens Runner,
`sample_annealed_mission.py`, `common/belief.py`, `common/ak_belief.py`, `mission_baselines.py`, `model_registry.py`,
Solver-Module, `research_2026_12/*.py`). → Hinweis an die Runner-Autoren.

**m4 (minor, für W3-1): gemeinsamer Start und Hindernisse.** `common_start` kann in einem Hindernis landen. Der Runner
muss bei `--obstacles` deterministisch und wahrheitsunabhängig neu ziehen (z. B. Strom `aux:start_retry`) und das
dokumentieren.

**m5 (minor, behoben, Doku):** `stats.py` sprach von „Vorzeichenwechsel der Cluster-Summen“, die Funktion nimmt aber
beliebige Werte je Cluster (bei uns Mittelwerte je Basisform, gleich gewichtet). Docstring präzisiert.

**Hinweis (kein Befund):** Für gemessene Zeit (Spec 3a.11) enthält die Bibliothek bewusst nichts; das gehört in W4-0
(`time_end_to_end.py`).

## Tests nach den Korrekturen

`.venv/Scripts/python.exe -m pytest -p no:cacheprovider -p no:dash -q thesis_architecture/research_2026_12/tests`
→ 52 passed (3 neu in `test_replay_belief_metrics.py`). `run_all_tests.py --match research_` → 6/6 Dateien ok.
