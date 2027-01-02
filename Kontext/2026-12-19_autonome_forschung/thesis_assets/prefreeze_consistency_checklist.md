# Vorab-Konsistenzprüfung vor dem Einfrieren am 09.01.2027

- **Erzeugt von:** `thesis_architecture/research_2026_12/export_thesis_tables.py` (reine CPU-Prüfung, read-only auf Berichten und CSVs)
- **Geprüfte Hauptberichte:** `21` Markdown-Dateien, `909` relative Links (`0` defekt)
- **Bibliografie-Abgleich:** `333` Einträge in `13_thesis_master.bib`, `0` fehlende Kern-Schlüssel aus `core_papers_matrix.csv`
- **Cluster-Tabelle:** `w8/w8_full_table.tsv` enthält `15` Zeilen (passt zum optionalen Cluster-Befehl `--array=0-14%3`; für die lokale 9-Läufe-Auswahl sind die Indizes im Bericht explizit abzugrenzen)

## Vormerkungen für die Endfassung nach dem Einfrieren (`#148` / `99_abschlussbericht.md`)

Diese Punkte betreffen den Zwischenstand von `99_abschlussbericht.md` vor den Änderungen vom `02.01.2027` (Woche-3-Aktivierung, W8-Kürzung, `tours16`-Tor, Speicherbereinigung auf `G:`). `99_abschlussbericht.md` wird bewusst erst nach dem Einfrieren am `09.01. 12:00` vollständig überarbeitet; diese Liste verhindert, dass alte Textstellen stehen bleiben.

| ID | Datei & Zeile | Grund für Aktualisierung nach 09.01. |
|---|---|---|
| `99_s7_running` | `99_abschlussbericht.md:443` | S7 was paused and deferred on 2027-01-02 04:55 in favor of W8 and Part B. |
| `99_metric_open` | `99_abschlussbericht.md:477` | Philipp decided E_arclen as primary metric (co-reporting E_param) on 2027-01-02. |
| `99_mufm_unread_title_only` | `99_abschlussbericht.md:381` | MUFM-RPL metadata & abstract were verified (Gao et al., ACC 2026, pp. 2645-2650); only full text remains behind paywall. |

## Offene Nichtautor-Reviews (Stand 02.01.2027, vor Endfassung abschließen)

1. Literatur-Nachtrag (`13` §§4a–4b, `r7`, `core_papers_matrix.csv`, `13_thesis_master.bib`, 13 Einträge aus Suchlauf 1).
2. Thesis-Werkzeuge: geprüft in `reviews/thesis_tools_review_r1.md` (`#187`). Offen ist die Gegenprüfung der dabei gemachten Korrekturen und der neuen Teil-B-Tabelle.
3. Teil-B-Ergebnisse (`14_prior_advantages.md`, `#185`).
4. Nach Abschluss / Einfrieren (`09.01. 12:00`): W8-Volltrainings & CONF25 (`07`), Endfassung `99_abschlussbericht.md` (`#148`) und Präsentation `15_ergebnisvorstellung` (`#177`).

*(Bereits am `02.01.2027` nicht-autorseitig abgeschlossen: `#178` W8-Kürzung & Guard, `#179` `codex_phase2`/Nachtrag, `#181` `tours16`-Tor/`14a` R2/`14b` §§1–4, `#182` Teil-B-Implementierung.)*
