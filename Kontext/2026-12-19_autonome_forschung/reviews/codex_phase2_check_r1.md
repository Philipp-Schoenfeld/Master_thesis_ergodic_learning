# Unabhängige Nichtautor-Prüfung: `codex_phase2` (02.01.2027)

- **Geprüfte Dateien:** [codex_phase2/brief.md](../codex_phase2/brief.md), [codex_phase2/joint.py](../codex_phase2/joint.py), [codex_phase2/joint.csv](../codex_phase2/joint.csv) (erstellt von Codex am `02.01.2027 04:53 MEZ`, noch uncommittet wegen schreibgeschütztem Git-Index in Codex' Sandbox).
- **Prüfer (Nichtautor):** Antigravity (`2027-01-02 05:20 MEZ`).
- **Betriebsbedingungen:** Reine CPU-/Leseprüfung (`analyze_prior_evidence_map.py`, `test_prior_evidence_map.py`, kein PyTorch/JAX, keine GPU-Nutzung).

## Urteil

**`approve` (rechnerisch vollständig bestätigt; als explorative Voranalyse auf CONF25 für die Teil-B-Planung und die Ergebnisvorstellung verwertbar).**

## Prüfpunkte

1. **Bitgenaue Reproduktion von `codex_phase2/joint.csv`:**
   - Unabhängige Nachrechnung über [analyze_prior_evidence_map.py](../../../thesis_architecture/research_2026_12/analyze_prior_evidence_map.py) (`verify_codex_joint_csv`, getestet in [test_prior_evidence_map.py](../../../thesis_architecture/research_2026_12/tests/test_prior_evidence_map.py)::test_codex_joint_csv_exact_reproduction): **`16 / 16` Zeilen stimmen in allen sechs Zählspalten (`wins2, losses2, mixed2, wins3, losses3, mixed3`) exakt überein (`0` Abweichungen)**.
   - Alle verwendeten Zeilen aus `runs/e2_5_curves_conf/curves.csv` (`pool = 1, stage = S3, solver = adam, iterations ∈ {25, 1000}`) sind zulässig (`feasible == True`), endlich und startpunktgepaart (`25` CONF25-Formen × `3` Seeds = `75` Paare).
2. **Methodische Ehrlichkeit in `codex_phase2/brief.md`:**
   - Korrekt als explorativ auf bekannten CONF25-Daten gekennzeichnet.
   - Korrekt gewarnt, dass die `75` Paare aus `25` Formen × `3` Starts stammen und keine `75` unabhängigen Formen sind.
   - Wichtiger Befund korrekt herausgearbeitet: Gegen `tsp_fill` gewinnt `dit630` bei `N = 1, Adam 25` bei `(E_arclen, jerk_constant)` mit `27 : 10` (`38` gemischt), verliert aber bei zusätzlicher Forderung nach kürzerer Pfadlänge (`4 : 7`, `64` gemischt), weil der frühe Energievorteil oft etwas mehr Pfadlänge nutzt.
3. **Ergänzende Einordnung aus der breiteren Evidenzkarte ([14a_prior_evidence_map.md](../14a_prior_evidence_map.md)):**
   - Auf Formebene aggregiert (`n = 25` unabhängige CONF25-Dichten) ist der Netto-Dominanzvorteil `(E_arclen, jerk_constant)` von `dit630` gegen `tsp_fill` bei `N = 1, Adam 25` explorativ signifikant (`+0,227 [+0,040; +0,413]`, `p = 0,030`) und vergrößert sich im eigentlichen Produktivbetrieb (`N = 16`) deutlich: **`38 : 6`** (`Adam 25`, `p = 0,00045`), **`38 : 5`** (`Adam 100`, `p = 0,00051`), **`43 : 4`** (`Sun 25`, `p = 0,00023`), **`54 : 13`** auf den vier Hindernis-Layouts (`Adam 100`, Zulässigkeit zuerst, `p = 0,00092`, dort sogar **`30 : 9`** inklusive kürzerer Strecke).
   - Alle vier in `brief.md` genannten Literaturtreffer (`Sharony et al. MISO 2411.02158`, `Zheng et al. TRACE 2608.02304`, `Celestini et al. 2410.11723`, `Aghazadeh et al. 2605.13063`) wurden im unabhängigen Antigravity-Suchlauf ([13_literature_antigravity_search.md](../13_literature_antigravity_search.md)) zu `4 / 4` (`100 %`) unabhängig verifiziert und mit Venue-Updates versehen.
4. **Kein Eingriff in `codex_phase2/`:** Die drei Dateien werden unverändert zusammen mit dieser Prüfung gesichert (Commit), damit Codex' Vorarbeit nicht ungesichert im Arbeitsbaum liegt.
