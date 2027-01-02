# Nichtautor-Review der Thesis-Werkzeuge und von 14a R2

- **Geprüft:** `export_thesis_tables.py`, `audit_thesis_assets.py`, `build_presentation.py`, `w8_report_plots.py`, [12_thesis_asset_map.md](../12_thesis_asset_map.md), [14a R2](../14a_prior_evidence_map.md) (Autor: Antigravity)
- **Prüfer:** Claude Code, 02.01.2027 (`#187`, Stand `ee8fbe1bd`)
- **Urteil: nach Korrektur freigegeben.** Ich habe keine falsche Zahl in den Tabellen gefunden. Falsch oder veraltet waren Beschriftungen, Statusangaben und einzelne Aussagen in der Asset-Map. Die meisten Punkte sind korrigiert, vier bleiben offen (siehe unten).
- **Noch nicht gegengeprüft:** meine Korrekturen und die neue Teil-B-Tabelle.

## Was ich geprüft habe

| Prüfung | Ergebnis |
|---|---|
| Alle zehn Tabellen neu erzeugt | neun Tabellen und die Vorschaudatei bytegleich. Nur die Prüftabelle ändert sich, weil Bericht 14 dazukam |
| Zeilenauswahl in sechs Tabellen | jede Abfrage trifft genau eine CSV-Zeile |
| Kernaussagen der Asset-Map | stichprobenweise mit Berichten und CSVs verglichen, Abweichungen unten |
| LaTeX und BibTeX | übersetzt ohne fehlende Verweise oder Warnungen |
| Bilder und Links der Asset-Map | 92 von 92 Bildern und 190 von 190 Links in Ordnung (Stand vor den Korrekturen) |
| 14a R2 | Befunde B1 bis B5 aus [R1](prior_evidence_map_review_r1.md) sind eingearbeitet. Die `tours16`-Werte stimmen mit den CSVs überein |

Die Tabellenwerte habe ich gegen die CSVs geprüft, nicht neu aus den Rohkurven berechnet.

## Befunde

### Korrigiert

| Nr. | Schwere | Befund | Korrektur |
|---:|---|---|---|
| 1 | mittel | Teil B fehlte in Tabellen und Folienplan, die Map nannte ihn „läuft“ | neue Tabelle mit allen zehn registrierten Tests. Status überall „ungeprüft (`#185`)“ |
| 2 | mittel | R2.2 nannte den Anstieg um 1,8–2,3× „Parameterzeit“. Gemessen ist Ruck bei gleicher Gesamtdauer | richtig benannt, drittes Maß `jerk_param` erwähnt |
| 3 | mittel | R2.4 gab für Ringe „3,35× / 7,6×“ an. Der zweite Wert war ein 90-%-Quantil (7,5), kein Median | Median 3,35 und 1,15, Quantile getrennt genannt |
| 4 | mittel | Die Prüftabelle schrieb „Clean“ und „Matches“ unabhängig von den Zahlen | Text folgt den Zahlen. Falsche Zeilenzahl der Cluster-Tabelle führt zu Exitcode 1 |
| 5 | mittel | Mehrdeutige CSV-Treffer wurden still durch den ersten ersetzt | bricht jetzt ab |
| 6 | mittel | `w8_report_plots.py confirm` ignorierte eine fehlende Datei mit alten Netzen oder eine fehlende `inputs.json` | bricht jetzt ab |
| 7 | mittel | 14a V-9 schrieb 9 von 12 bestätigte Tests dem Netz zu. Darin stecken beide Netze und zwei Siege von `igreedy` | `dit630` gegen `lawn` und `lin+A100`: 4 von 4. Der Sieg von `igreedy` bei AK ist genannt. `E_truth` jetzt 0,36–0,43 |
| 8 | klein | V2 „halbiert“ den Fehler, gemessen sind 0,19–0,58× | Spanne statt „halbiert“ |
| 9 | klein | Hindernisvorteil als „Artefakt“ bezeichnet, obwohl die Ursache offen ist | „hängt vom Gegner ab“ |
| 10 | klein | CONF25-Tabelle sagte nicht, dass sie eine Auswahl zeigt und einseitig testet | ergänzt |
| 11 | klein | R1.1, R1.2 und R1.5 verwiesen auf unpassende CSVs, R1.1 auf Meter statt Streckeneinheiten | ersetzt |
| 12 | klein | ICC 0,79 stand für alle Vergleiche, gilt aber nur für einen | eingegrenzt |
| 13 | klein | Folie F4 versprach „100 % Nichtautor-Prüfung“, F5 nannte `tsp_ucb` nur bei AK | korrigiert |
| 14 | klein | `--strict_final` ließ Platzhalter wie `[LÄUFT`, `[Ziel:` und `[Part B` durch | werden erkannt |
| 15 | klein | Fertige Screening-Läufe erschienen als laufende Volltrainings | eigener Status `screening_only` |
| 16 | klein | Die Linkprüfung lief vor dem Schreiben der Tabellen und meldete neue Tabellen als fehlend | Reihenfolge geändert |
| 17 | klein | Auffällige Bilder änderten den Exitcode nie, ein Git-Fehler blieb unbemerkt | neue Option `--strict_png`, Warnung bei Git-Fehler |

### Offen

1. **Latenz im W8-Bild:** Die Zeiten der neuen Netze kommen aus dem Training, die der drei alten aus der Auswertung. Ob beide vergleichbar sind, ist nicht geklärt. Die Achse behauptet jetzt keine gemeinsamen Einstellungen mehr. Vor einer Aussage zur Geschwindigkeit müssen alle Netze gleich gemessen werden.
2. **`asset_audit_summary.json`** meldet bei einem Git-Fehler weiter `tracked_only: true`. Die Warnung erscheint nur in der Konsole.
3. **Übersichtsgrafik in 14a** zeigt noch die zurückgezogenen Punkte V-2 und V-4. Die Bildunterschrift sagt das. Nicht in Thesis oder Präsentation verwenden.
4. **Literaturmatrix:** Inhalt und Volltextangaben gehören zu `#186` und sind hier nicht geprüft.

## Tests

- Fünf Testdateien (`test_thesis_assets`, `test_export_thesis_tables`, `test_build_presentation`, `test_w8_report_plots`, `test_prior_evidence_map`): 37 bestanden, davon 10 neu.
- Export mit `--compile_check`: 11 Tabellen aus 29 CSVs, LaTeX ohne Warnungen, kein defekter Link, Exitcode 0.
- Bild- und Linkprüfung mit `--strict_doc --strict_png`: 92 von 92 Bildern, alle Links der Asset-Map vorhanden, Exitcode 0.
- `w8_report_plots.py curves` auf den laufenden Trainings ausgeführt und das Bild angesehen: lesbar, Zwischenstand als solcher beschriftet.
