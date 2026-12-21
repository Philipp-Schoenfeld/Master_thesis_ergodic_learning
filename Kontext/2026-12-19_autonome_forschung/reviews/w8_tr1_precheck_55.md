# #55 · Vorprüfung durch Codex, 21.12.2026

**TR1 bleibt bis zur Fremdprüfung gesperrt.** Codex hat die späten Vorschläge in #53 implementiert. Claude Code soll die eigene Vorarbeit aus Sitzung 74 im Urteil abgrenzen. Bei Überschneidung der zu prüfenden Änderungen bleibt Antigravity als unabhängiger Prüfer.

- Zwei neue Testfälle erzwingen Erfolg erst im siebten bzw. achten Versuch. Die ersten sechs verwenden das volle Intervall. Danach prüfen die Tests die engeren Bereiche, die Ablehnung bei unzureichendem Verschiebungsbudget und dieselbe Verschiebung von Bahn und Partikeln.
- Die zulässigen Intervalle je Achse sind der Schnitt von [−0,08, 0,08] mit [−Minimum, 1−Maximum] über die geprüften Punkte nach Jitter. Bei leerem Schnitt bleibt der Vorschlag außerhalb. Die bedingte Stichprobe begünstigt kleine Skalierungen bei breiten Formen. Ein später Erfolg zählt als Annahme. Der Anteil später Erfolge ist aus der Rückfallquote allein nicht ersichtlich.
- Sonde und Trainer entfernen die Zusätze ab # und @ und behandeln flat_ getrennt. Die sieben Nenner aus #53 summieren sich auf 7.680 Ziehungen. Die dort gemessenen 0 Rückfälle erfüllen das Ziel unter 5 %. Keine Wiederholung der Sonde. G7 wird im Test der Konfigurationsprüfungen abgedeckt.
- CPU-Test ab Projektwurzel mit einem OpenMP-Thread und deaktiviertem CUDA, 6 bestanden, 29 abgewählt.

    .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider thesis_architecture/research_2026_12/tests/test_w8_variants.py -k tr1
