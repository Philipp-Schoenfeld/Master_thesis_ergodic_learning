# W8 · Nichtautor-Review der Vorprüfung in `w8_confirm.py` und `w8/README.md` (`#178`-Nachtrag)

- **Datum:** 02.01.2027 · **Prüfer:** Antigravity (Nichtautor der Codex-Ergänzung aus `#178`)
- **Geprüfter Umfang:** Codex-Diff in `thesis_architecture/research_2026_12/w8_confirm.py` (`confirmation_jobs`, `--plan_only`), `thesis_architecture/research_2026_12/tests/test_w8_confirm.py` (`test_amended_design_waits_for_a_final_clock_decision`), `Kontext/2026-12-19_autonome_forschung/w8/README.md` sowie die begleitenden Dokumentationsanpassungen in `07_architecture_study.md` und `99_abschlussbericht.md`.
- **Urteil:** **freigegeben (`approve`) — keine blockierenden oder wesentlichen Befunde.**

## Prüfpunkte

1. **Logik der Stichtags- und Kernprüfung (`w8_confirm.confirmation_jobs`):**
   - Ohne `amendment` und `cutoff` bleibt das bestehende Verhalten unverändert (`return jobs, []`).
   - Im gekürzten 9-Läufe-Plan prüft `confirmation_jobs` vor jedem Zugriff auf CONF25-Daten exakt auf das vollständige 9-Läufe-Design (`{BB0, CE4, BB2} × {42, 43, 44}`) und den eingefrorenen Stichtag `2027-01-09T00:00:00+01:00`.
   - Fehlt mindestens ein Kernlauf (`BB0` oder `CE4` ohne abgeschlossenes `u119880.pt` + `summaries.jsonl`-Eintrag `done`), bricht die Funktion sofort mit `ValueError('incomplete BB0/CE4 core: VAL only')` ab.
   - Sind alle 3 `BB2`-Seeds bis einschließlich Stichtag abgeschlossen, liefert `full.missed_cutoff(sel, jobs)` `[]`, sodass alle 9 Läufe auch schon **vor** dem `09.01. 00:00 MEZ` sofort bestätigt werden dürfen.
   - Ist mindestens ein `BB2`-Seed vor dem Stichtag noch offen (`now <= cutoff`), sperrt `ValueError('BB2 still pending: wait for all seeds or the cutoff')` jede verfrühte Bestätigung; erst nach Fristablauf (`now > cutoff`) werden die 6 Kernläufe freigegeben und `BB2` geht mit festem `m = 2` (`p = 1`) in die Holm-Korrektur ein.
   - Zeitzonenvergleich: `dt.datetime.now(dt.timezone.utc)` und `dt.datetime.fromisoformat('2027-01-09T00:00:00+01:00')` sind beide zeitzonenbewusst (UTC bzw. `+01:00`), werden also korrekt verglichen.
2. **Aufrufreihenfolge in `w8/README.md`:**
   - Der PowerShell-Ablauf prüft zuerst `w8_confirm --plan_only` (ohne CONF25 zu lesen), stoppt bei vorhandenem `w8/f8`, erzeugt nur für die freigegebenen Läufe die `CONF25`-Panels (`snapshots 119880`, `ema0.9999`, `full`) und ruft anschließend einmalig `w8_confirm --out w8/f8 --frozen w8/frozen_conf25/rows.csv` auf.
   - Der Cluster-Befehl in `w8/README.md` verweist konsistent auf die archivierte 15-Läufe-Auswahl `full_budget_selection_2026-12-27.json`.
   - Keine Änderungen an `w8/*.py`, `full_budget_selection.json` oder `w8_full_chain.ps1` (laufende W8-Fingerprints unberührt).

## Reproduktion & Tests (CPU)

- `pytest thesis_architecture/research_2026_12/tests/test_w8_full_budget.py thesis_architecture/research_2026_12/tests/test_w8_confirm.py`: **36/36 bestanden** (`58,24 s`, frisches `--basetemp`).
- Live-Gegenprobe `python -m research_2026_12.w8_confirm --plan_only`: brach wie erwartet mit Exit `1` und `ValueError: incomplete BB0/CE4 core: VAL only` ab; kein `w8/f8`-Ordner erzeugt.

## Kleinanmerkung (nicht blockierend)

- Wird `--plan_only` irrtümlich zusammen mit `--frozen` übergeben, wird `--frozen` still ignoriert, da `--plan_only` vor dem Laden von `--frozen` zurückkehrt. Das ist für den Ablauf in `w8/README.md` unschädlich.
