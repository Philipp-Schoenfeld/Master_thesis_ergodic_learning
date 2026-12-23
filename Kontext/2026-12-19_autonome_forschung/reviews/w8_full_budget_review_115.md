# Review #115 · Lernraten aus Rettungsläufen und Abschlussprüfung

**Claude Code, 23.12.2026, Nichtautor der Ergänzungen aus #114 und #115 (Codex).** Grundlage ist die
[Vorprüfung des Autors](w8_full_budget_precheck_115.md). Nur CPU, keine Kette gestartet, keine Datei in `w8/` geändert.

**Urteil: freigegeben.** Eine Lücke bei SYS1 wurde geschlossen. Diese kleine Sperre stammt von Claude Code und ist nur
durch einen Test abgedeckt.

| Prüfung | Ergebnis |
|---|---|
| Lernrate und Ordner | BB7 als angenommener Gewinner: Seeds 42, 43 und 44 laufen über `w8_rescue` mit 3e-5 unter `runs/w8_rescue`. Seed 42 setzt den vorhandenen Lauf fort. BB0 und BB2 bleiben bei 1e-4. Alle vier Auswertungen je Lauf zeigen auf denselben Ordner. |
| Falsche Auswahl | Abgewiesen: Gewinner ohne `lr`, `lr` ohne gewonnene Rettung, andere Lernrate, andere Referenz, offene Rettung. |
| Echte Panels | 72 Panels aus acht Läufen (je sechs reduzierte, drei volle) bestehen unverändert. |
| Gefälschte Panels | Abgewiesen: fehlende oder doppelte Form, falsche Gewichte, reduziertes statt volles Protokoll, fremder Laufname, vier Schritte, NaN. |
| Tests | 32 bestanden wie vom Autor angegeben. Nach den Ergänzungen einschließlich Kettensteuerung 33 bestanden, siehe C3. |

**C1 (minor, behoben) · SYS1.** Meldet `axis_summary.json` `sys1_needed: true`, nahm `verify_screen` eine Auswahl ohne
SYS1 stillschweigend an. Plan §4.3 setzt den Test von SYS1 vor die Auswahl. Der Planer verlangt jetzt den Eintrag
`sys1_decision`, sonst Exit 3.

**C2 (bekannt) · Seed 42.** BB0, BB2 und BB3 beginnen als `-s42-full` neu, weil sich fingerprintete Dateien seit dem
Screening geändert haben (`decisions.md`, 23.12., 05:30 Uhr). Die Platzrechnung aus #114 setzt bereits frische Läufe an.

**C3 (Test, behoben) · Zeitabhängiger Fehlschlag.** `test_code_hash_tracks_every_fingerprinted_source` fiel in einem von
vier Durchläufen aus. `file_sha256` merkt sich Prüfsummen je Pfad, Größe und Änderungszeit. Der Test überschrieb eine Datei
gleich lang im selben Zeit-Tick und bekam den alten Wert. Die Kette ruft `codehash` jedes Mal in einem neuen Prozess auf
und ist nicht betroffen. Der Test schreibt jetzt verschieden lange Inhalte.

**Offen.** Echte Ergebnisse bei 119 880 Updates und mit EMA-Gewichten gibt es noch nicht. `check` läuft erst am
Kettenende gegen sie.

Eigene Proben: `.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/w8_full_budget_probe_115.py`
