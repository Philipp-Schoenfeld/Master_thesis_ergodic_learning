# Vorab-Konsistenzprüfung vor dem Einfrieren am 09.01.2027

- **Erzeugt von:** `thesis_architecture/research_2026_12/export_thesis_tables.py` (reine CPU-Prüfung, read-only auf Berichten und CSVs)
- **Geprüfte Hauptberichte:** `20` Markdown-Dateien, `830` relative Links (`0` defekt)
- **Bibliografie-Abgleich:** `333` Einträge in `13_thesis_master.bib`, `0` fehlende Kern-Schlüssel aus `core_papers_matrix.csv`
- **Cluster-Tabelle:** `w8/w8_full_table.tsv` enthält `15` Zeilen (passt zum optionalen Cluster-Befehl `--array=0-14%3`; für die lokale 9-Läufe-Auswahl sind die Indizes im Bericht explizit abzugrenzen)

## Vormerkungen für die Endfassung nach dem Einfrieren (`#148` / `99_abschlussbericht.md`)

Diese Punkte betreffen den Zwischenstand von `99_abschlussbericht.md` vor den Änderungen vom `02.01.2027` (Woche-3-Aktivierung, W8-Kürzung, `tours16`-Tor, Speicherbereinigung auf `G:`). `99_abschlussbericht.md` wird bewusst erst nach dem Einfrieren am `09.01. 12:00` vollständig überarbeitet; diese Liste verhindert, dass alte Textstellen stehen bleiben.

| ID | Datei & Zeile | Grund für Aktualisierung nach 09.01. |
|---|---|---|
| `99_s7_running` | `99_abschlussbericht.md:427` | S7 was paused and deferred on 2027-01-02 04:55 in favor of W8 and Part B. |
| `99_metric_open` | `99_abschlussbericht.md:460` | Philipp decided E_arclen as primary metric (co-reporting E_param) on 2027-01-02. |
| `99_fobs_needs_action` | `99_abschlussbericht.md:461` | F-OBS failed the tours16 fairness gate on 2027-01-02 and was retracted as a pool-diversity artifact. |
| `99_drive_g_full` | `99_abschlussbericht.md:462` | Drive G: was cleared on 2027-01-01/02 (~154 GiB free); update before final report. |
| `99_w8_15_local` | `99_abschlussbericht.md:394` | Local W8 full budget was amended on 2027-01-02 to 9 runs (BB0, CE4, optional BB2); 15 runs remain cluster-only. |
| `99_w8_four_against_bb0` | `99_abschlussbericht.md:358` | Amended local W8 confirmation tests 2 candidates (CE4, BB2) against BB0 with fixed Holm m=2. |
| `99_mufm_unread_title_only` | `99_abschlussbericht.md:365` | MUFM-RPL metadata & abstract were verified (Gao et al., ACC 2026, pp. 2645-2650); only full text remains behind paywall. |

## Offene Nichtautor-Reviews (Stand 02.01.2027, vor Endfassung abschließen)

1. `#175` Teil-B-Paket (`hold60_shapes.py`, `run_part_b.py`, `analyze_part_b.py`, `part_b_chain.ps1`) + `14b` §2 (`tours16`-Tor) + `14a` R2-Abnahme.
2. Literatur-Nachtrag (`13` §§4a–4b, `r7`, `core_papers_matrix.csv`, `13_thesis_master.bib`, 13 Einträge aus Suchlauf 1).
3. Thesis-Werkzeuge (`12_thesis_asset_map.md`, `audit_thesis_assets.py`, `build_presentation.py`, `w8_report_plots.py`, `export_thesis_tables.py`).
4. Nach dem Einfrieren (`09.01. 12:00`): Teil-B-Ergebnisse (`14_prior_advantages.md`), W8-Volltrainings & CONF25 (`07`), Endfassung `99_abschlussbericht.md` (`#148`) und Präsentation `15_ergebnisvorstellung` (`#177`).
