# Unabhängiges Nichtautor-Review: Vorschlag zur W8-Kürzung und GPU-Budget (02.01.2027)

- **Geprüfter Vorschlag:** [decisions.md](../decisions.md) (Eintrag `02.01.2027 04:55 MEZ · Claude Code #143`) und [STATUS.md](../STATUS.md) (`02.01.2027 04:55 MEZ`), gegen [.collab/relay/specs/2027-01-01_woche3_schwerpunkt.md](../../../.collab/relay/specs/2027-01-01_woche3_schwerpunkt.md) Teil D, [06_w8_plan.md](../06_w8_plan.md), [07_architecture_study.md](../07_architecture_study.md), [w8/full_budget_selection.json](../w8/full_budget_selection.json), [w8_full_budget.py](../../../thesis_architecture/research_2026_12/w8_full_budget.py), [w8_confirm.py](../../../thesis_architecture/research_2026_12/w8_confirm.py) und [runs/logs/w8_full_chain.ps1](../runs/logs/w8_full_chain.ps1).
- **Autor des Vorschlags:** Claude Code.
- **Prüfer (Nichtautor):** Antigravity (`2027-01-02 05:10 MEZ`).
- **Betriebsbedingungen:** Reine CPU-/Leseprüfung ohne PyTorch/JAX; laufende Kette `w8_full_chain.ps1` (`BB0-s42-full`) unberührt.

## Urteil

**`approve with conditions` (freigegeben zur technischen Umsetzung durch Codex vor dem Ende von `BB0-s42-full`, unter Beachtung der Auflagen `M1`–`M2` und `m1`).**

Der Vorschlag erfüllt die bindenden Vorgaben aus Teil D der Woche-3-Spezifikation:

1. **Keine Verwendung von Volltrainingsergebnissen:** Alle fünf Kandidaten der ursprünglichen Auswahl (`BB0`, `CE1`, `CE4`, `BB2`, `GF2`) liegen ausschließlich im Screening-Stand (`13 320` Updates) vor. Nur `BB0-s42-full` rechnet aktuell (zum Prüfzeitpunkt Schritt `22 541 / 119 880`, noch ohne Auswertung oberhalb `13 320`). Es existiert kein einziges abgeschlossenes Volltraining.
2. **Kosten- und Relevanzbegründung schlüssig:** Das ursprüngliche 15-Läufe-Programm benötigt ab `02.01. 05:00` allein **`191,6 h`** reine Updatezeit (`BB0` `60,0 h` + `CE1` `51,0 h` + `CE4` `17,8 h` + `BB2` `29,5 h` + `GF2` `33,3 h`) plus rund `7 h` Auswertung und Neustart-Overhead (`≈ 199 h`) und passt mathematisch nicht in die verbleibenden **`175 h`** bis zum Einfrieren am `09.01. 12:00` — erst recht nicht neben bis zu `45 h` für Teil B.
   - Der Verzicht auf **`CE1`** (`51,0 h` Updatezeit, langsamste neue Inferenz mit `293,9 ms`, `25,4 Mio.` Parameter) und **`GF2`** (`33,3 h` Updatezeit, `142,2 ms` Inferenz, hat seine eigene 1–2-Schritt-Hypothese bereits im Screening verfehlt) folgt objektiv aus Rechenkosten und Informationsgehalt.
   - Der Kern **`BB0` + `CE4`** (`77,8 h` reine Updatezeit) prüft die bisherige Basis (`DiT-12`, `366,8 ms`) gegen den schnellsten und günstigsten Gesamtkandidaten (`unet2` + Dichtebild-Patch-Encoder, `88,1 ms`, stärkster `Q_param`-Gewinn im Screening `0,80 [0,72; 0,88]` bei gleichem `Q`).
   - Der Zusatz **`BB2`** (`29,5 h`, `141,9 ms`) isoliert bei ausreichender Restzeit sauber den reinen Backbone-Wechsel (`unet2` gegen `DiT-12` bei unverändertem Partikel-Encoder).
3. **Wiederaufnahme und Fingerprints unverletzt:** `BB0-s42-full` und `BB2-s42-full` haben `mode=fresh_after_mismatch` (Änderungen an `w8/formulations.py` und `w8/variants.py` nach dem Backbone-Screening); `CE4-s42` hat `mode=continue_screening` ab Schritt `13 320`. Alle nötigen Anpassungen liegen in `w8_full_budget.py`, `w8_confirm.py`, `w8_full_chain.ps1` und `w8/full_budget_selection.json` — also **außerhalb von `w8/*.py`**. Die Trainings-Fingerprints bleiben unverändert; `BB0-s42-full` verliert beim geplanten Neustart nach Exit 4 keinen einzigen abgeschlossenen Update-Block, und `CE4-s42` setzt weiter nahtlos ab `13 320` fort.
4. **Prioritätsreihenfolge `BB0-42 → CE4-42/43/44 → BB0-43/44 → BB2-42/43/44` sinnvoll:** Alle drei Seeds von `CE4` sind nach insgesamt `~37 h` vollständig, und der komplette Kern `{BB0, CE4}` ist fertig, bevor GPU-Zeit in `BB2` fließt.

---

## Unabhängige Nachrechnung (aus Rohlogs `runs/w8/*/train_log.jsonl`)

| Kandidat | Modus Seed 42 | Verbleibende Updates (3 Seeds) | Gemessener Median `s/Update` | Reine Updatezeit (h) | Geschätzte VAL+CONF25-Eval + Overhead (h) | Zusatzplatz `C:` (GiB) | Screening `Q` / `Q_param` (`screen_table.csv`) | Warme Inferenz (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BB0` (Kern) | `fresh_after_mismatch` (ab 22 274) | `337 366` | `0,6350` | `59,5–60,0` | `~2,0` | `+8,4` | `0,1017` / `0,0515` | `366,8` |
| `CE4` (Kern) | `continue_screening` (ab 13 320) | `346 320` | `0,1854` | `17,84` | `~0,8` | `+4,1` | `0,1012` / `0,0673` | `88,1` |
| `BB2` (Zusatz) | `fresh_after_mismatch` (ab 0) | `359 640` | `0,2949` | `29,46` | `~1,4` | `+5,1` | `0,1046` / `0,0855` | `141,9` |
| *Summe Kern (`BB0+CE4`)* | – | `683 686` | – | **`77,8`** | **`~2,8`** | **`+12,5`** | – | – |
| *Summe Kern + `BB2`* | – | `1 043 326` | – | **`107,3`** | **`~4,2`** | **`+17,6`** | – | – |
| *Gestrichen: `CE1`* | `continue_screening` (ab 13 320) | `346 320` | `0,5304` | `51,03` | `~1,8` | `+5,4` | `0,0902` / `0,0590` | `293,9` |
| *Gestrichen: `GF2`* | `continue_screening` (ab 13 320) | `346 320` | `0,3463` | `33,31` | `~1,4` | `+4,2` | `0,1002` / `0,0645` | `142,2` |

- **Plattenplatz geprüft:** Auf `C:` sind aktuell **`56,56 GiB`** frei (`60 727 050 240` Bytes). Alle neun Läufe (`BB0`, `CE4`, `BB2`, je 3 Seeds × 14 Meilensteine + `checkpoint_last.pt`) benötigen rund **`17,6 GiB`** zusätzlich → am Ende verbleiben **`~39 GiB`**, deutlich über der 20-GiB-Schutzgrenze.
- **Auswertungsdauer geprüft** (`w8/axis_status.jsonl`): Ein voller VAL-Snapshot dauert ca. `1,5 min`, ein reduzierter ca. `0,35 min` → je Volltraining ca. `9,5 min` VAL-Auswertung (`3 × full` + `14 × reduced`) und ca. `1,5 min` für CONF25 (`ema0.9999`). Zuzüglich ~`2–3 %` Neustart-/Warte-Overhead (`45 s` `Assert-Safe` je 120-min-Aufruf) ergeben sich rund `2,8 h` (Kern) bzw. `4,2 h` (Kern + `BB2`).

---

## Befunde und verbindliche Auflagen für die Umsetzung

### M1 (Major — Konservatives Holm-Verfahren bei unvollständigem `BB2` in `w8_confirm.py` erzwingen)

- **Befund:** Der Vorschlag legt korrekt fest: *„Holm bleibt bei zwei Tests, ein unvollständiger Kandidat zählt mit p = 1.“* Im bestehenden Code ([w8_confirm.py:86-90](../../../thesis_architecture/research_2026_12/w8_confirm.py#L86-L90)) berechnet `comparisons()` die Holm-Korrektur aber nur über `primary` = die tatsächlich übergebenen Kandidaten außer `BB0`. Wird `BB2` wegen Fristablauf nicht an `w8_confirm.py` übergeben, korrigiert der Code stillschweigend über **`m = 1`** statt **`m = 2`** und halbiert damit den korrigierten p-Wert von `CE4` gegen `BB0`.
- **Auflage für Codex:** `w8_confirm.py` muss die vorab registrierte Familiengröße `m = 2` (für die geänderte Auswahl `{BB0, CE4, BB2}`) fest erzwingen — z. B. durch explizites Auffüllen fehlender, nicht fristgerecht fertiger Auswahlkandidaten mit `p = 1.0` und `status = "incomplete_at_cutoff"` (plus Unit-Test, der prüft, dass `p_holm(CE4) = min(1, 2 * p_raw(CE4))` auch dann gilt, wenn `BB2` fehlt).

### M2 (Major — Stichtag `08.01. 24:00` präzisieren und Budget-Puffer für Teil B beachten)

- **Befund:**
  1. Der Vorschlag nennt „fertig bis 08.01. 24:00 Uhr“, definiert aber nicht eindeutig, ob damit der Abschluss der drei Trainings (`u119880.pt` + `reason == "done"`) oder auch der VAL-Auswertungen gemeint ist, und lässt offen, wann CONF25 spätestens starten muss, damit Einfrieren (`09.01. 12:00`) und Nichtautor-Prüfung nicht kollidieren.
  2. Mit Auswertung + Overhead braucht der Kern `{BB0, CE4}` **`~80,6 h`** (mit `BB2` **`~111,5 h`**). Läuft der Rechner nachts nicht (`~112 h` gesamt bis `09.01. 12:00`), bleiben neben `45 h` für Teil B nur **`~67 h`** — dann würde selbst der Kern nicht vollständig fertig.
- **Auflagen:**
  1. **Eindeutige Stichtagsregel:** `BB2` geht genau dann in die einmalige CONF25-Bestätigung ein, wenn alle drei `BB2`-Trainings (`BB2-s42-full`, `BB2-s43`, `BB2-s44`) spätestens am **`09.01.2027 00:00:00 MEZ`** den Schritt `119 880` (`reason == "done"`) erreicht haben. Die CONF25-Auswertung startet unabhängig davon spätestens am **`09.01.2027 09:00 MEZ`** (3 Stunden Puffer vor dem Einfrieren um `12:00` für `eval_w8` + `w8_confirm.py` + Nichtautor-Prüfung).
  2. **Budget-Hinweis für `#174` (Teil B):** Da unklar ist, ob der Rechner nachts durchläuft, sollte `#174` die GPU-Tests für Teil B nach Möglichkeit kompakt halten (`15–30 h`, Obergrenze bleibt `45 h`), damit der W8-Kern `{BB0, CE4}` (`~80,6 h`) auch bei nächtlichen Pausen realistisch fertig wird.

### m1 (Minor — Exakte Kennzeichnung von `CE1` und technische Checkliste für Codex)

- **Berichtsauflage (`CE1`):** In `07_architecture_study.md` und `99_abschlussbericht.md` beim Ausweis des gestrichenen Kandidaten `CE1` beide Screening-Zahlen nennen: `CE1` hatte den kleinsten absoluten Median `Q = 0,0902` (gepaart `CE1/BB2 = 0,975 [0,929; 1,052]`, aber gepaart gegen `BB0` `1,057`, `Q_param = 0,0590`, Inferenz `293,9 ms`, Trainingskosten `51,0 h`). Damit ist transparent, was durch die Streichung unbestätigt bleibt; `CE1` und `GF2` bleiben als Cluster-Option in `w8_full_table.tsv` (bzw. einer separaten Ergänzungstabelle) für Philipp dokumentiert.
- **Technische Umsetzungs-Checkliste für Codex (keine Datei unter `w8/` anfassen!):**
  1. `Kontext/2026-12-19_autonome_forschung/w8/full_budget_selection.json`: auf die drei Kandidaten `BB0`, `CE4` (`reference: "BB2"`), `BB2` mit expliziter Reihenfolge (`BB0-42`, `CE4-42/43/44`, `BB0-43/44`, `BB2-42/43/44`) und Verweis auf das Amendment (`decisions.md, 02.01.2027` + dieses Review) umstellen; ursprüngliche 5-Kandidaten-Liste als `dropped_by_amendment` bzw. im Cluster-TSV dokumentieren.
  2. `w8_full_budget.py`: `validate_selection()` für `3..5` (mit Amendment-Feld auch `2..5`) Kandidaten öffnen; opt-in-Reihenfolge (`job_order` / Tier-Reihenfolge) unterstützen, sodass ohne das Feld das bisherige Seed-Major-Verhalten und alle bestehenden Tests unverändert bleiben.
  3. `runs/logs/w8_full_chain.ps1`: Zeile 130 (`$jobs.Count -notin 12,15`) auf `6,9,12,15` erweitern.
  4. `w8_confirm.py`: Auflage `M1` (feste Holm-Familiengröße `m = 2` auch bei Ausfall von `BB2` am Stichtag) mit Unit-Test ergänzen.
  5. **Zeitpunkt & Neustart:** Nach Tests und `-DryRun` die neue Auswahl aktivieren; die laufende `w8_full_chain.ps1` beendet daraufhin ihren aktuellen 120-min-Aufruf von `BB0-s42-full` regulär mit Exit 4 (Verlust: 0 Updates) und wird einmal sauber per `relay_detach.py` neu gestartet — sicher vor dem Ende von `BB0-s42-full` (frühestens ~22:30 MEZ), sodass `CE1` nicht anläuft.
