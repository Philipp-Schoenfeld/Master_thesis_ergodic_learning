# Review W0d: Forschungs- und Rechenplan (Runde 1)

Stand 2026-12-19. Geprüft: `02_research_plan.md` (Stand d13c4a49) und `01_evidence_map.md` gegen Auftrag §3a (13 Punkte)
und §7a, Kostenwerte gegen `bench/bench_cells.csv`, Protokollannahmen gegen den Code.

**Wichtige Einschränkung zur Unabhängigkeit:** Relay hat diese Review-Aufgabe Claude Code zugewiesen, also dem Autor
des Plans. Das hier ist deshalb eine **kritische Selbstprüfung gegen den Code, kein unabhängiges Review**. Laut
Auftrag bleibt der Plan „pending review“, bis ein anderer Agent (Codex) die Änderungen in Runde 2 verifiziert hat.
Dafür ist eine kurze Folgeaufgabe angelegt (W0d-2). Sie blockiert nur die teuren Läufe (E1.1 und folgende), nicht
W1, W2, W3-0 und das Schreiben der Runner.

**Verdikt Runde 1: revise.** 2 blockierende, 4 größere und 7 kleinere Befunde. Alle sind in `02_research_plan.md`
eingearbeitet (Abschnitt „Änderungen nach Review W0d“ am Ende des Plans und an den jeweiligen Stellen).

## Blockierend

**B1. D_max = 60 wird nicht von jeder Methode erreicht. Dadurch wird die Zensur methodenabhängig.**
- Befund: Der Plan fährt fest 12 Runden mit L = 5 als *Obergrenze* (P6). Wer kürzere Runden fährt (kürzere Gewinner,
  §3a.3), endet z. B. bei D = 48. Dann sind r(D) und das „anhaltend bis D_max“-Kriterium für D ∈ (48, 60] nicht
  definiert, und die RMDT auf [0, 60] ist für diese Methode nicht berechenbar. Das wäre genau das Budget-Artefakt
  (C4/C5), nur über die Hintertür der Zensur.
- Korrektur: Missionen laufen, bis die kumulierte Distanz ≥ D_max ist (höchstens 20 Runden). Der κ-Zeitplan wird
  über die nominellen 12 Runden definiert, danach gilt κ = 0,3 konstant. Erreicht eine Mission D_max auch nach
  20 Runden nicht, wird sie bei der erreichten Distanz administrativ zensiert. Diese Fälle werden je Methode gezählt
  und als Befund berichtet.

**B2. SVGD koppelt die Kandidaten eines Batches. Gemischte Batches und N = 1 messen deshalb etwas anderes als gedacht.**
- Befund im Code:
  - Adam-SVGD: `adam_svgd.py:68-80`, φ* = (K·score + Repulsion)/N, Median-Heuristik über *alle* Zeilen des Batches.
    Bei N = 1 gibt die Funktion nur den Score zurück, das ist also reines Adam-Gradientenverfahren.
  - TSVEC: `tsvec_svgd.py:482-493`, dieselbe Kopplung. `kernel='none'` ist ausdrücklich „N unabhängige
    Ein-Partikel-Schwärme“.
- Folgen:
  - (a) Mehrere Inits in *einem* Batch beeinflussen sich gegenseitig. „Iterationen bis 1,5 × R\* von Init X“ hinge
    dann von den Nachbarn ab, und die Paarung wäre verletzt.
  - (b) Der primäre RQ2.2-Endpunkt mit N = 1 misst Gradientenabstieg ohne Stein-Wechselwirkung, nicht SVGD.
  - (c) Die 8 „unabhängigen“ Neustarts von P9 sind nur unabhängig, wenn sie getrennt laufen.
- Korrektur:
  - Jede (Init, Neustart)-Kombination ist ein eigenes Ensemble.
  - Unabhängige N = 1-Läufe dürfen nur mit `use_kernel=False` (Adam) bzw. `kernel='none'` (TSVEC) gebündelt werden.
    Ein Test in W4-0 zeigt, dass das bitgleich bzw. auf 1e-6 gleich zu Einzelläufen ist.
  - RQ2.2 primär wird auf **N = 16 je Init** umgestellt: Ensemble aus demselben Init-Typ (16 Netzstichproben bzw. der
    16-Strahlen-Fächer bzw. 16 Random Walks), Kennzahl = bestes E_arclen im Ensemble je aufgezeichneter Iteration.
    Bei bekanntem Ziel ist die Auswahl nach dem wahren Ziel legitim. N = 1 wird sekundär, mit der Kennzeichnung
    „ohne Stein-Wechselwirkung“.
  - F2b-Gegner wird der 16-Strahlen-Fächer (Ensemble) statt „bester Strahl/16“ als Einzelinit.
  - Sun (`sun_refine.py:218`, `_kernel`) muss in W4-0 geprüft werden: Koppelt der Kernel Kandidaten oder nur Punkte
    *einer* Bahn? Erst danach darf gebündelt werden.

## Größere Befunde

**M1. Kosten von E2.2 und E2.2T sind unterschätzt.**
- E2.2: 75 (Form, Start) × 8 Inits × (Adam 1000 It. 2,5 s + TSVEC 1000 It. ≈ 2,7 s + Sun 600 It. ≈ 24 s, je N = 16,
  aus `bench_cells.csv`) ≈ 4,9 h je Gewichtung. Mit den gebündelten N = 1-Läufen sind das ≈ 7–8 h, nicht 2 h.
- E2.2T: 25 × 8 × 5 Wiederholungen, Sun allein bei Budget 500 ≈ 20 s ergibt ≈ 7 h, nicht 1 h.
- Korrektur:
  - E2.2 mit 8 h ansetzen.
  - E2.2T auf 10 Formen × 3 Wiederholungen reduzieren (≈ 2 h). Zeit ist kein formbezogener Inferenz-Endpunkt; die
    Streuung über Formen ist bei festen Tensorgrößen klein.
  - Als Ausgleich wandert S7 (Rauschen) von „2. Priorität“ nach „optional“.
  - Neue Pflichtsumme ≈ 151 h.

**M2. Das Sensormodell ist nicht festgelegt. „Code-Default“ ist mehrdeutig.**
- Befund: Die Defaults widersprechen sich je nach Einstieg:
  - `GPBelief`: noise 0,01;
  - `observation.measure`: noise_std 0,02, sensor_radius 0;
  - Archiv-AS-Protokoll `variant_runner.py:338-339`: sensor_radius 0,06, gp_noise 0,05, meas_noise 0,05, max_obs 64.
- Dazu kommt: `thin()` (`observation.py:76-88`) dünnt die *verkettete* Liste [Bahnpunkte; Ringpunkte] gleichabständig
  im Index aus.
  - Mit Ring würde Δs = 0,078 die Beobachtungszahl verfünffachen (≈ 3 840 bei D = 60). Das wird beim AK-Fit kubisch
    teuer.
  - Die Information pro Strecke wäre dann nicht mehr mit dem Archiv vergleichbar.
- Korrektur, fest registriert: Punktsensor (sensor_radius = 0), Δs = 5/64 ≈ 0,078 entlang der gefahrenen Bahn
  (= 12,8 Beobachtungen je Einheit, dieselbe Dichte wie im Archiv), Messrauschen σ = 0,05, GP-Rauschen 0,05,
  RBF-Längenskala 0,08, Varianz 1,0, Gitter 64 × 64. Die Abweichung vom Archiv (kein Ring) wird im Bericht genannt.

**M3. Der Lawnmower ist nicht spezifiziert. Seine Bahngeometrie entscheidet aber sein Ergebnis.**
- Befund: Ein dichter Lawnmower der Länge 60 hätte erst am Ende die ganze Fläche gesehen. Ein grober wiederholt sich.
  Vorhanden ist `sample_annealed_mission_overview.lawnmower_round_fn(sweep_len, n_rounds)`: ein grober Sweep pro Runde
  (~L lang), Bahnraster je Runde versetzt (`SWEEP_OFFSETS`, Zyklus 8).
- Korrektur: Diese Funktion mit sweep_len = L nehmen. Die Anfahrt vom gemeinsamen Start zur ersten Bahnecke kommt zu
  Runde 1 dazu, der Sweep wird nicht gekürzt. Ab Runde 9 wiederholt sich das Versatzmuster, das wird berichtet.
  Fortsetzung bis D_max wie B1.

**M4. H_ref könnte zu schwach oder zu stark sein. Das ist ungeprüft.**
- Befund: Bustrophedon mit Bahnabstand 0,05 (< Längenskala 0,08) und Länge ≈ 21. Methoden haben bei D = 60 etwa
  dreimal so viele Beobachtungen, r > 1 ist also möglich. Ist H_ref nicht nahe am Rauschboden, wird r ≥ 0,90 zu leicht.
- Korrektur: E1.0 rechnet zusätzlich eine dichtere Vermessung (Bahnabstand 0,025, Länge ≈ 41). Sinkt der Median von H
  dadurch um mehr als 5 % von (H_0 − H_ref), wird die dichtere Vermessung zur Referenz. Das wird *vor* allen
  Methodenläufen entschieden und eingefroren. Der Anteil der Läufe mit r > 1 wird berichtet.

## Kleinere Befunde

- **m1** AK-Horizont-Replay mit Runden-Hyperparametern: Toleranz vorab festlegen. Der Kontrollvergleich an 3 Formen
  besteht, wenn der Median von |ΔH| ≤ 5 % von (H_0 − H_ref) ist. Sonst nutzt AK nur Horizonte an Rundenenden
  (dort exakt), und die Überlebenskurve wird stufig.
- **m2** Joint-Informationsgewinn bei AK: Alte und neue Beobachtungsmenge werden mit den Hyperparametern der Runde t
  bewertet. So festgelegt, damit die Differenz nicht Hyperparameter-Wechsel als „Information“ zählt.
- **m3** Die Bestätigung testet 10 Kontraste einseitig ohne Korrektur. Bei 10 Tests ist die Chance auf eine zufällige
  „Bestätigung“ groß. Neu: Holm auch in der Bestätigungsfamilie; unkorrigiert wird nur zusätzlich berichtet.
- **m4** §7a Reproduzierbarkeit: Jede Abbildung und Tabelle nennt Skript, Kommando und `manifest.json`. Aufgenommen in P11.
- **m5** 3D fehlt völlig, obwohl §0 des Auftrags „3D where feasible“ als Vertiefung nennt. Als optionale Erweiterung
  aufgenommen (M1c auf der 3D-Ebene, `mission_plane3d.py`, 1 Seed), nach allen Pflichtblöcken.
- **m6** Die anhaltende Erholung auf dem 1,0-Gitter reagiert empfindlich auf kleine Schwankungen um 0,90. Keine
  Änderung, weil vorab registriert und Erst-Erreichen sekundär ist. Zusätzlich wird r(D_max) je Lauf berichtet, damit
  „knapp verfehlt“ sichtbar wird.
- **m7** Die Kosten für 12 Runden sind aus 4-Runden-Zellen hochgerechnet. Der AK-Glaubensfit wuchs von 0,81 s
  (64 Beobachtungen) auf 1,0 s (256). Bei ≈ 770 Beobachtungen sind 1,5–2 s je Runde plausibel, also ≈ 25–30 s je
  AK-Mission. Das deckt sich mit dem Ansatz. Mit B1 (bis zu 20 Runden für kurze Fahrer) kommen etwa 10 % dazu,
  gedeckt durch die 50 % Reserve. Pilot-Regel 1 bleibt die Absicherung.

## Geprüft und in Ordnung

- §3a.3/4 Starts gleichverteilt und wahrheitsunabhängig. Getrennte Ströme `start`/`noise`/`planner`/`solver`;
  Rauschen pro Beobachtungsindex, damit gleiche Layouts gleiches Rauschen bekommen.
- §3a.5 Belief-Metriken ehrlich benannt (belief_change, uncertainty_proxy als Varianzsumme, Abschneiden negativer
  Mittel mit Bericht des Anteils).
- §3a.6 Anhaltende Erholung, Rechtszensur, RMDT, nie Mittel nur über Erfolge.
- §3a.7 CONF25 neu erzeugt mit Disjunktheitsprüfung; `val_flat` zu Recht verworfen; Einfrieren vor CONF.
- §3a.8 Basisform als Einheit, Mittel über Seeds vor Wilcoxon, Holm je Familie.
- §3a.9 Best-known statt Optimum, Stabilitätscheck (siehe aber B2c).
- §3a.10 Stufen S0–S3, selfsup-Startfehler markiert.
- §3a.11 Gemessene Zeit, 15-%-Validierungsregel.
- §3a.12 Read-only-Archive, Fingerprint, eigene Ausgabepfade.
- §3a.13 Kalender mit 3 reservierten Schlusstagen, Abbruchregeln, Plattenbudget (Schätzung 250 KB je Mission plausibel).
- Rechnung der Tabelle: Die Summe der Zeilen ergibt 151 h (Plan: „≈ 155 h“), gedeckt.
- `01_evidence_map.md`: Keine blockierenden Befunde. Claims, Vorbehalte und Prüfwege sind konsistent mit dem Plan
  (E3.x). Pseudoreplikation bei den 7 Varianten (C1, C2) wird in E3.1/E3.5 durch Aggregation pro Basisform behandelt.

## Runde 2

Offen für Codex (W0d-2): Prüfen, ob die Änderungen B1–M4 und m1–m7 im Plan korrekt und ausreichend sind,
insbesondere B2 (Ensemble-Primärendpunkt) und M2 (Punktsensor statt Ring). Ergebnis nach
`reviews/plan_review_r2.md`.
