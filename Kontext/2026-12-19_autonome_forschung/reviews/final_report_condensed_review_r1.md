# Unabhängige Nichtautor-Prüfung (`#149`): gekürzter Abschlussbericht (`99_abschlussbericht.md`) und kombinierte RQ1-Phasenrangliste (`rq1_combined/`)

- **Prüfer:** Antigravity (Nichtautor; Autor von Commit `8973a4e6c` und der Kürzung ist Claude Code).
- **Datum:** 27.12.2026, ~05:30 MEZ (CPU-only, lesend auf Laufdaten, keine GPU-Last).
- **Gegenstand:**
  1. **Teil 1 (kombinierte RQ1-Auswertung):** `thesis_architecture/research_2026_12/analyze_rq1_combined.py`, `tests/test_rq1_combined.py`, `rq1_combined/*` und `08_rq1_e1_1.md` §19.
  2. **Teil 2 (gekürzter Abschlussbericht im Vollabgleich gegen die Langfassung):** `99_abschlussbericht.md` gegen `git show 385829e86:Kontext/2026-12-19_autonome_forschung/99_abschlussbericht.md`, Einzelberichte `05`, `07`, `08`, `09`, `10`, `11`, `03`, `decisions.md` und die zugrunde liegenden CSVs.

## Urteil

- **Teil 1 (`analyze_rq1_combined.py`, `rq1_combined/*`, `08 §19`):** **Freigegeben (`approve`)** — vollständige unabhängige Nachrechnung ohne Aufruf von `analyze_rq1_combined.py` (`max |Δ| = 0,00e+00`, 4/4 Tests, Abbildung visuell geprüft) bereits dokumentiert in [final_report_144_review_r1.md](final_report_144_review_r1.md).
- **Teil 2 (gekürzte Zwischenfassung `99_abschlussbericht.md` im Abgleich gegen Langfassung `385829e86`):** **Nach Korrektur der Befunde M1–M5 (insbesondere des Sachfehlers in §5 C10 und der Präzisierungsverluste in §4.2, §4.5, §4.6, §3.5, §3.6, §4.7, §8 und §11) als Zwischenstand freigegeben (`approve after fixes`).** Die Endfassung nach Abschluss von W8 und allen Zusatzläufen (`#148`) benötigt eine eigene Abschlussprüfung.

## Teil 1 · Kombinierte RQ1-Auswertung (`rq1_combined/`)

Die Prüfung aus [final_report_144_review_r1.md](final_report_144_review_r1.md) deckt sämtliche Punkte der `#149`-Prüfliste ab:
- **Regelkonformität (`decisions.md` 27.12. 04:50):** Kompatibilitätsprüfungen (`shape_set`, `obstacles`, `d_max`, `step`, `ak_rule`), Ausschluss von `gpmi4`, `A`/`greek_upper_0`-Zusammenlegung auf 24 Dichten, Gruppierung `learned` vs. `other`, gepatchte `check_panel`-Vollständigkeit, Halb-erholt-Runde.
- **Unabhängige Nachrechnung:** Alle vier Tabellen (`best_per_horizon.csv`, `learned_vs_other.csv`, `recovery_distance.csv`, `recovery_rounds.csv`) direkt aus `runs/{e1_1_main_val,e1_4_factorial_val,e1_8_gpmi_val}/analysis/` und `h_ref.json` nachgerechnet (`max |Δ| = 0,000e+00`).
- **Bereits behobene Kleinbefunde aus Runde 1:** Zwei KI-Rundungen in `08 §19` (`7,8` statt `7,9`; `10,6` statt `10,7`) und AK-`D = 5`-Vorbehalt (`#102`). `pytest test_rq1_combined.py` 4/4 bestanden.

## Teil 2 · Systematischer Abgleich `99_abschlussbericht.md` gegen Langfassung (`385829e86`)

Jeder Abschnitt (§§1–12), jede RQ3-Zeile (`C1–C31`), die Sicherheitsbewertungen (§3.8, §4.7), die Grenzen (§8) und die Empfehlungen (§11) wurden direkt gegen `git show 385829e86:Kontext/2026-12-19_autonome_forschung/99_abschlussbericht.md` geprüft.

### Wesentliche Befunde (direkt in `99_abschlussbericht.md` behoben)

- **M1 (Sachfehler durch Kürzung in §5 C10):**
  - *Vorher:* „Alle rohen Einzelbahnen verfehlen den Start. Die nötige Anpassung verändert den Vergleich.“
  - *Problem:* Die Langfassung (`385829e86` §5 C10) bezog sich ausschließlich auf **`selfsup`** („In E2.1 und E2.5 verfehlen alle 75 S0-Einzelbahnen je Panel die Zulässigkeit“). `dit630` und `unet630` verwenden Start-Inpainting und treffen den Start. Die gekürzte Aussage war sachlich falsch.
  - *Korrektur:* Präzisiert auf „Alle rohen Einzelbahnen von `selfsup` verfehlen den Start. Die nötige Anpassung verändert den Vergleich.“

- **M2 (Verlust verbindlicher Review-Vorbehalte in §4.6 V2):**
  - *Vorher:* „In zusätzliche Adam-Schritte gesteckt, halbiert das den Fehler annähernd oder besser (0,19 bis 0,58, auf 25 von 25 CONF25-Formen). Bei unet630 wird E_param dabei schlechter (1,15).“
  - *Problem:* Gemäß der unabhängigen `#136`-Prüfung ([w6_v2_result_review_r1.md](w6_v2_result_review_r1.md)) und `385829e86` §4.6 wurden die CONF25-Schrittbudgets (`K = 200`/`75`) aus VAL-Zeitinterpolation abgeleitet (keine direkte Zeitmessung auf CONF25), und die Äquivalenz bei festem `K = 25` (`V2a`, ±5 %/±10 %) ist auf CONF25 nicht belegt (`CFG = 2` hilft auf GMMs bei festem `K = 25`, wird unter `V2b` überkompensiert).
  - *Korrektur:* Beide Vorbehalte in §4.6 ergänzt.

- **M3 (Übervereinfachung des Hindernis-Befunds in §4.5 `F-OBS`):**
  - *Vorher:* „Nach Reparatur und 100 Adam-Schritten schlagen unet630 (96 % zulässig, p_Holm = 0,017) und dit630 (90 %, p_Holm = 0,021) tsp_fill (79 %).“
  - *Problem:* In `385829e86` §4.5 (nach `#136`-Korrektur in [e2_3_obs_result_review_r1.md](e2_3_obs_result_review_r1.md)) prüft `F-OBS` den **kombinierten Score aus Zulässigkeit und Energie** (die bedingten Energiefaktor-KIs schließen `1` ein), und bei `N = 1, S2` ohne Adam schlägt kein Netz `tsp_fill` (`old500` signifikant schlechter, `p_Holm = 0,013`).
  - *Korrektur:* Kombinierten Score, KI-Vorbehalt der bedingten Energie und fehlenden `S2`-Rohvorteil in §4.5 ergänzt.

- **M4 (Verkürzung der ungekoppelt-TSVEC-Aussage in §4.2):**
  - *Vorher:* „Gekoppelt (β = 100) ist dit630 nach 100 Schritten schlechter als tsp_fill (2,31 [1,80; 2,54]), ungekoppelt besser (0,73 [0,63; 0,87]).“
  - *Problem:* Die Langfassung (`385829e86` §4.2, nach `#119`-Prüfung [e2_1t_result_review_r1.md](e2_1t_result_review_r1.md)) betont ausdrücklich, dass gegen den **ungekoppelt stärksten konventionellen Start (`ray`)** bei `E_arclen` nach 100 Schritten kein Vorteil mehr gesichert ist (nur nach 25 Schritten: `old500` `0,45`). Die isolierte Nennung von `tsp_fill` überschätzt den ungekoppelt-TSVEC-Vorteil.
  - *Korrektur:* Vorbehalt gegen `ray` in §4.2 ergänzt.

- **M5 (Wichtige fachliche/methodische Auslassungen in §3.5, §3.6, §4.7, §8 und §11):**
  1. **§3.5 (Informationsgewinn):** Ohne `selfsup` und Random Walk fällt die AK-Korrelation des Gesamt-Informationsgewinns auf `0,21 [−0,06; 0,36]` (kein klarer Zusammenhang); in E1.1 entfallen konkurrierende Missionen aus den Zeitraten (CONF25 hatte `0`). Ergänzt.
  2. **§3.6 & §8 Punkt 2 (`gpmi1` bei festem RBF):** Der zentrale konzeptionelle Hinweis aus `385829e86` §1, dass `gpmi1` bei festem RBF gar nicht von den gemessenen Dichtewerten abhängt (rein geometrischer, nicht-adaptiver GP-Entwurf aus Messorten und Kern), war entfallen. Ergänzt.
  3. **§4.7 (Sicherheitstabelle RQ2):** Enthielt keine Zeile für OOD/Hindernisse (`E2.3`, Sicherheit `mittel` — registriert und geprüft, OOD familiengeclustert KI über 1, Hindernisse nur VAL nach S2-Reparatur) und begründete den Unterschied zwischen `gering (Adam)` und `mittel (Sun)` bei Rechenzeit nicht (`großer Effekt auf 10/10 Formen, aber ein Rechner`). Ergänzt.
  4. **§8 Punkt 10 (Modellwelt):** Der Hinweis aus `385829e86` §8 Punkt 10, dass Grenzverletzungen in den hindernisfreien RQ2-Energien enthalten bleiben, ergänzt.
  5. **§11 Punkt 1 (Metrikempfehlung):** Den Anti-Zirkularitäts-Vorbehalt aus `385829e86` §11 Punkt 1 ergänzt, dass Sinkhorn und MMD ebenfalls nach Bogenlänge (konstante Geschwindigkeit) abtasten und bei Ausführung in Parameterzeit `E_param` sinnvoll ist.

### Geprüfte Punkte ohne Korrekturbedarf

- **Sicherheitsbewertungen §3.8:** Alle neun Zeilen stimmen mit `385829e86` §3.7 und den jeweiligen Einzelprüfungen überein; die Ergänzung von `gpmi1`, `dit630+S60` und der Phasenrangliste ist angemessen vorsichtig (`mittel bis hoch`, `mittel`, `gering bis mittel`).
- **Übrige RQ3-Urteile (C1–C9, C11–C31):** Alle 30 übrigen Urteile geben den geprüften Stand aus `05_rq3_reanalysis.md` und `385829e86` ohne Übertreibung wieder.
- **W8 (§6) & Verwandte Arbeiten (§7):** Keine Architekturempfehlung vor Volltrainings, kein „Erstmals“-Anspruch, `smc`/`tsp_ucb` korrekt als E1.9-Folgelauf benannt.
- **Abnahme- und Robustheits-Checklisten (§9.1, §9.2) & Prüfstatus (§10):** Vollständig und konsistent mit `STATUS.md` und den verlinkten Prüfberichten; keine ungelösten Widersprüche zwischen Agenten.
- **Verzicht auf Item 4 aus `385829e86` §11 (unlesbare Temp-Ordner unter `runs/`):** Vertretbar, da keine Nutzeraktion erforderlich ist und der Punkt in `04_cleanup_log.md` und `speicher_kandidaten.md` dokumentiert bleibt.

## Nachprüfung nach Korrekturen

- `reviews/check_144_report.py` nach Anwendung von M1–M5 erneut ausgeführt: `0` kaputte Links, `0` fehlende Skripte, `0` fehlende Ausgabeordner.
- Alle geänderten Zahlenwerte gegen `385829e86`, `05`, `08`, `09`, `10` und `11` abgeglichen.
