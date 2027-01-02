# Nichtautor-Ergebnisreview: Teil B (`HOLD60`) und Bericht 14 (`#185`)

- **Geprüft:** [14_prior_advantages.md](../14_prior_advantages.md), `thesis_architecture/research_2026_12/report_prior_advantages.py`, `tests/test_report_prior_advantages.py`, die Auswertung unter `prior_advantages/part_b_conf/` sowie die Teil-B-Ergänzungen in [99_abschlussbericht.md](../99_abschlussbericht.md) (§1, §4.5, §4.8, §10, §11) und [14b_test_plan.md](../14b_test_plan.md) (Commits `ee8fbe1bd`, `f54877f54`; Autor: Claude Code).
- **Prüfer:** Antigravity, 02.01.2027 (Nichtautor von Bericht 14, `report_prior_advantages.py` und den Ergänzungen in Bericht 99).
  - *Offenlegung zur Unabhängigkeit:* Antigravity war in `#175` Autor der Datenerzeugung und Basisauswertung (`run_part_b.py`, `analyze_part_b.py`), deren Implementierung anschließend von Codex (`#181`) und im zweiten Schritt über Codex' Diff (`#182`) geprüft wurde. Um auch die registrierten Tabellen vollständig unabhängig gegenzuprüfen, wurden in diesem Review alle 10 registrierten Tests, die End-to-End-Zeitverhältnisse und 15 Kennzahlen aus dem Fließtext zusätzlich mit einem getrennten Skript **direkt aus den Rohkurven** (`runs/partb_t1_adam/curves.csv`, `runs/partb_t2_sun/curves.csv`, `runs/partb_clock/end_to_end.csv`, `runs/partb_t3_batch/throughput.csv`) ohne Aufruf von `analyze_part_b.py` neu berechnet.
- **Urteil: nach Korrektur freigegeben.** Alle 11 Ausgabedateien reproduzieren bytegleich, alle 10 registrierten Tests und alle 48 explorativen Regimevergleiche stimmen rechnerisch exakt, und die Kernaussagen A1–A5 sind ehrlich und angemessen vorsichtig formuliert. Ein mittlerer Befund (**M1**: Verwechslung von `jerk_constant` und `jerk_phys` auf hohlen Ringen in §5) sowie vier Kleinpräzisierungen (**m1–m4**) wurden direkt in [14_prior_advantages.md](../14_prior_advantages.md) behoben.

---

## 1. Reproduktion, Rohdatenprüfung und Tests

| Prüfung | Ergebnis |
|---|---|
| Reproduktion `analyze_part_b.py` + `report_prior_advantages.py` in frischen Temp-Ordner | **11/11 CSV- und JSON-Dateien bytegleich** (`0` Abweichungen) |
| Unabhängige Neuberechnung direkt ab Roh-`curves.csv` (`27 000` T1-Zeilen, `1 260` T2-Zeilen) | Alle 10 registrierten Effekte, Siegerzahlen, exakten Wilcoxon-`p_raw`, Holm-`p_holm` (`m = 6, 2, 2`) und Urteile exakt bestätigt; alle Startkoordinaten je `(Form, Seed)` paarweise identisch |
| Direkte Prüfung `end_to_end.csv` (`540` Zeilen, warme Wiederholungen `repeat > 0`) | Alle Zeitverhältnisse relativ zu `dit630_c1` innerhalb `[0,95; 1,02]` (`within_5pct = True`; gemessene Mediane `0,426 s` Adam, `0,993 s` Sun 25, `3,412 s` Sun 100) |
| Unit-Tests `pytest test_report_prior_advantages.py test_part_b.py` (CPU) | **14/14 bestanden** |
| Visuelle Prüfung `fig_regimes.png` und `fig_time_curve.png` | Weißer Hintergrund, Projektstil (`CLAUDE.md`), englische Beschriftungen, keine Überlappungen, Werte passen zu `regimes.csv` und `time_curve.csv` |
| Code-Prüfung `report_prior_advantages.py` | `steps_within` rundet konservativ ab und bricht bei Überschreitung von `MAX_STEPS = 220` ab; nachträgliche Holm-Korrektur umfasst ehrlich alle 48 Zeilen von `regimes.csv`; `tails.csv` nutzt unaggregierte Läufe (`n = 120` bzw. `60`) klar benannt |

---

## 2. Befunde

| Nr. | Schwere | Stelle | Befund | Maßnahme |
|---|---|---|---|---|
| **M1** | **mittel** | `14` §5 (Zeile „hohle Ringe“) | Der Text nennt `2,0-` (Adam) bis `4,3-mal` (Sun) als **„Ruck bei konstanter Geschwindigkeit“**. Die zugrunde liegenden Werte in `t1_secondary_all.csv` (`2,012×`) und `t2_secondary_all.csv` (`4,296×` Sun 25, `2,870×` Sun 100) stammen jedoch aus **`jerk_constant`** = Ruck bei **gleicher Gesamtdauer (`T = 1`)**, der mit `L³` skaliert. Wegen der `1,74-fachen` Bahnlänge (`1,74³ ≈ 5,3`) dreht sich das Bild bei **gleicher konstanter Geschwindigkeit (`jerk_phys = jerk_constant / L³`)** um: dort ist `dit630_c1` auf Ringen mit **`0,46× [0,42; 0,55]`** (Adam, `19/20`, `p = 3,8·10⁻⁶`) bzw. `0,79×` (Sun 25) und `0,71×` (Sun 100) sogar **glatter** als `tours16`. Dieselbe Unterscheidung ist in `99 §4.4` und `12` R2.2 verbindlich. | Direkt in `14` §5 korrigiert: `jerk_constant` (gleiche Gesamtdauer) und `jerk_phys` (gleiche Geschwindigkeit) getrennt genannt. |
| **m1** | klein | `14` §4 A3 | Die Angabe „über alle Formen ist der gemischte Pool sogar 3 % schlechter“ (`1,032× [1,026; 1,039]`, `p = 0,026`) nennt nicht, dass `mix1` im Zeitausgleich 5 Adam-Schritte weniger bekommt (`95` statt `100`). Bei gleicher Schrittzahl (`100` vs. `100`) beträgt der Faktor über alle 60 Formen nur `1,007 [1,002; 1,013]` (`p = 0,50`); bei `0` und `25` Schritten gewinnt `mix1` auf Ringen klar gegen `dit630_c1` (`0,71×` und `0,83×`). | Hinweis `(bei 95 statt 100 Schritten; bei gleicher Schrittzahl 1,01, p = 0,50)` ergänzt. |
| **m2** | klein | `14` §4 A5 | „entspricht bei Adam rund 59 Schritten“ (`0,1485 s / 0,002537 s = 58,5`) wirkt neben §2 (`100` vs. `155`, also `55` Schritte Unterschied im 5er-Raster) leicht widersprüchlich. | Als `rechnerisch rund 59 Schritten (im 5er-Raster 55 Schritte)` präzisiert. |
| **m3** | klein | `14` §5 T3 | Bei `64` Zielen × `16` Vorschlägen (`2,1` Dichten/s) vermutet der Text Speichermangel; in `throughput.csv` steht jedoch `oom_chunked = 0` (`chunk_size = 64`), ein PyTorch-OOM-Fallback wurde also nicht ausgelöst — wahrscheinlich handelt es sich unter Windows WDDM um Shared-Memory-Auslagerung bei Batch `64×16 = 1 024`. | Entsprechend präzisiert (`ohne OOM-Auslösung (oom_chunked = 0), vermutlich wegen GPU-Speicher-Auslagerung`). |
| **m4** | klein | `14` §2 | §2 nennt `rund 0,41 s` (additives Kalibriermodell `T_eq_adam_s = 0,408 s`), während die direkte End-to-End-Kontrolle auf zwölf Formen `0,43 s` (Adam), `0,99 s` (Sun 25) und `3,41 s` (Sun 100) misst. Die Arm-Verhältnisse bleiben alle innerhalb `±5 %`. | Direkte Messmediane in §2 mitgenannt. |

---

## 3. Bewertung der offenen Frage aus `decisions.md` (02.01., 13:05): weiterer Sun-Bestätigungslauf vor dem 09.01.?

**Empfehlung des Prüfers: keinen weiteren Sun-Bestätigungslauf vor dem 09.01. starten.**

1. **Wissenschaftliche Disziplin:** `T2` lief bereits auf dem zweiten unabhängigen Bestätigungsdatensatz (`HOLD60`, nach `VAL` und `CONF25`). Nach dem Nichtbestehen des registrierten Gesamttests `F-B2` über alle 60 Formen nun ad hoc einen vierten synthetischen Datensatz aus denselben vier `tour_weak`-Generatoren zu erzeugen, nur um für `A5` einen kleineren p-Wert zu erhalten, wäre methodisch angreifbar (Verdacht auf nachträgliche Zielgruppen-Selektion).
2. **Ausreichende Einordnung vorhanden:** Bericht 14 rahmt `A5` bereits sauber als explorativen Hinweis mit strenger nachträglicher Holm-Korrektur über alle 48 Vergleiche (`p = 0,046` gegen `tours16` bei 3,2 s, `p ≤ 0,005` gegen `tsp_2opt`). Zudem liegen mit `A2` (Adam auf schwierigen Zielen, `p_Holm = 0,022`) und `A4` (Sun im Active Sensing auf `CONF25`, `p_Holm ≤ 0,006`) bereits zwei unabhängig geprüfte Bestätigungen vor.
3. **GPU-Priorität:** Die lokale GPU-Zeit für den W8-Zusatz `BB2` vor dem Stichtag `09.01. 00:00` ist bei nächtlichen Pausen knapp; W8 (`#147`) und die Endfassung (`#148`, `#177`) haben klar Vorrang.

---

## 4. Prüfstatus nach Korrektur

- [14_prior_advantages.md](../14_prior_advantages.md), `report_prior_advantages.py` sowie die Teil-B-Abschnitte in [99_abschlussbericht.md](../99_abschlussbericht.md) (§1, §4.5, §4.8, §11) und [14b_test_plan.md](../14b_test_plan.md): **unabhängig geprüft und freigegeben** (`#185`).
