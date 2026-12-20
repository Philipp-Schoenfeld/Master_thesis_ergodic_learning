# Review W5a (RQ3-Archivanalysen) – Runde 1

20.12.2026, ca. 02:00–02:40 · Prüfer: Claude Code (Nichtautor; W5a stammt von Codex) · Subtask #26

**Urteil: freigegeben mit kleinen Korrekturen (approve with minor fixes).** Kein blockierender Befund. Die
Korrekturen m1, m2, m4 und m5 sind direkt in `05_rq3_reanalysis.md` eingetragen (markiert mit
„Review W5a-mX“). m3 ist dort ebenfalls als Hinweis vermerkt. Die CSVs bleiben unverändert, weil sie
bitgenau reproduzierbar sind und die betroffenen p-Werte in keine Aussage eingehen. Alle sieben F3-Tests
bleiben explorativ, wie im Bericht angegeben.

## Was geprüft wurde

| Punkt | Ergebnis |
|---|---|
| Reproduktion | `python -m thesis_architecture.research_2026_12.rq3.audit --out %TEMP%\rq3_replay_020253` lief in 71 s und erzeugte alle fünf CSVs **bitgenau identisch** (SHA-256) zu `rq3/`. Danach meldete `git status` keine Änderungen an getrackten Archivdateien. SQLite wird nur über `ro_connect` geöffnet. |
| Präfixkürzung (E3.1) | `prefix()` bewertet zuerst den vollständigen verketteten Pfad neu und vergleicht ihn per Assertion mit dem gespeicherten E_truth (atol/rtol 2e-4). Danach wird auf die kürzere Länge gekürzt, ebenfalls mit Assertion. Der Schlüssel enthält keinen Kernel, aber die Assertion würde eine Vermischung zweier Kernel aufdecken, und sie hält. Korrekt. |
| D-Horizonte (E3.3) | `path_len` ist kumulativ (`run_exploration_comparison.py:79`, `:445`), also ist „letzte Runde mit Strecke ≤ D“ richtig umgesetzt. In jeder Zelle gibt es 50 bzw. 75 Paare, es fallen also keine Läufe heraus. Der Abstand der realisierten Strecken siehe m2. |
| F3 und Holm | Sieben Tests, wie Plan §3 sie vorsieht (E3.1–E3.6, E3.8). Holm von Hand nachgerechnet (8,3e-7; 2,5e-5; 0,0070; 0,0094; 0,0117; 0,0423; 0,0425), alle Werte stimmen. Welche Vertreter je Prüfpunkt getestet werden, legte erst die Implementierung fest, nicht die Präregistrierung. Das Label „explorativ“ ist daher richtig und nötig. Die DB-Holm-Familie umfasst 21 Zellen mit p, das stimmt. |
| Stresscluster | Clusterbildung über `stress_<familie>_*`. Showcase hat 5 Cluster, stress_active 7, groups 2. Siehe m4. |
| s5 gegen s7 (E3.2) | Dieselben Formen, Varianten und Seeds (300/301), derselbe Start (0,5; 0,5), je 5 Runden, n_iters 500 bzw. 0. Siehe m5. |
| Originale gegen bogenlängengewichtete Pilotauswahl (E3.4) | Die Konfigurationsfilter `euler16_cfg2__p1` bzw. `__p1__selarc` trennen die beiden Auswahlen eindeutig (`table` verlangt per Assertion eindeutige Schlüssel). Die Mediane 0,1106/0,1125 und die gepaarten Δ im Bericht stimmen mit original.csv bzw. contrasts.csv überein. |
| Spearman-Quellen (E3.8) | Quelle sind die pro Form archivierten Werte in `metric_integrity_within_shape.csv` aus drei Läufen. Die Werte im Bericht stimmen. Dass die Formstatistiken keinen Neuberechnungs-Rang erlauben, ist korrekt vermerkt. |
| 3240 Rundenaufgaben (E3.11) | 1642 G0 + 1598 G1–4 = 3240. Die G0-Anteile (gewichtet über die Runden) habe ich nachgerechnet: 52,5 % Stress, 66,1 % Gruppen, 79,1 % VAL, wie im Bericht. Die Gruppengewinne (Median G1–4 +2,25 % [1,40; 2,96], G0 −0,83 % [−2,13; 0,96]) stimmen. Die Auswahl erfolgt je Checkpoint nach minimalem E_plan, das entspricht dem Code. |
| Statusurteile | Alle Urteile (abgeschwächt, bestätigt, nicht prüfbar) folgen aus den Zahlen. Bei E3.3/s14 widersprechen sich der Wilcoxon-Test (p_F3 = 0,042) und das Median-KI (enthält 0). Der Bericht nennt das offen. Das Urteil „abgeschwächt“ ist daher angemessen. |

## Befunde

- **m1 (minor, Textfehler, behoben):** Der Bericht behauptete, die Evidenzkarte nenne für C19/C20 die falsche
  Quelle. Das stimmt nicht. In `01_evidence_map.md` verweist „ebd. §5A/§3B“ auf die Quelle der Vorzeile C18,
  also `2026-12-14_abschlussanalyse` (§5A Runden-Studie steht dort in Zeile 210). Der Satz ist gestrichen und
  durch eine Richtigstellung ersetzt.
- **m2 (minor, behoben im Text):** In s0 und s1 ist „Δ bei D20“ kein Vergleich bei gleicher Strecke. Die
  realisierten Strecken unterscheiden sich in s0 um 4,0, in s1 um 0,36. Gleiche Strecke halten nur s13–s15
  und budget5 ein (≤ 0,11). Im Bericht ist das jetzt vermerkt. Empfehlung für spätere Neuauswertungen:
  E_truth zwischen den Rundenenden linear in der kumulierten Strecke interpolieren (`horizons.py`).
- **m3 (minor, als Hinweis vermerkt):** Die Zeilen `*:G0` in `contrasts.csv` testen einen Anteil gegen null.
  Die p-Werte (bis 1e-22) haben keine Bedeutung. Die p-Werte der b1/gn/gn_arc-Zeilen behandeln 186 Formen
  als unabhängig, obwohl sie nur 33 Cluster bilden. Keine Aussage im Bericht stützt sich auf diese p-Werte;
  maßgeblich sind die Cluster-KIs. Bei einem künftigen Neulauf in `audit.py` dort `infer=False` setzen.
- **m4 (minor, behoben im Text):** Beim Showcase-Kontrast (E3.1, primär) gibt es nur fünf Familien. Der
  Vorteil zeigt sich in allen fünf (Familienmediane −1,55 bis −0,16; 22 von 25 Formen negativ). Ein
  Vorzeichentest auf Familienebene kann zweiseitig aber höchstens p = 0,0625 erreichen. Der Wilcoxon-Test
  über 25 Formen setzt voraus, dass die Formen einer Familie unabhängige Ziehungen sind. Das steht jetzt im
  Bericht.
- **m5 (minor, behoben im Text):** `seg_budget` steht in s5/s7 nicht in der runs-Tabelle. Gleiches Budget ist
  nur aus dem DB-Namen und der Jobkonfiguration erschlossen. Das steht jetzt im Bericht.
- **n1 (nit, keine Änderung):** In `prefix()` fehlt der Kernel im Kurvenschlüssel. Die Neubewertungs-
  Assertion sichert das ab. Robuster wäre es, den Kernel in den Schlüssel aufzunehmen.

## Folgen

Die W5a-Ergebnisse gelten damit als **geprüft (explorativ)**. Die Bestätigung der Kernaussagen kommt aus
den neuen, gepaarten Läufen E1.1 (gleiche Strecke, gepaartes Rauschen) und E2.1/E2.2. Runde 2 ist nicht
nötig: Es gibt keinen offenen Dissens, alle Befunde sind im Text behoben oder vermerkt.
