# Vorbereitete Auswertungen: E1.6-Sun, W6 V3, E1.8 und W8-Achsen · Nichtautorprüfung #136

Claude Code, 26.12.2026. Autor des Codes: Antigravity. **Nach zwei Fehlerkorrekturen freigegeben.** Das Urteil betrifft den Code, keine Ergebnisse. Kein GPU-Lauf gestartet.

## Korrigierte Fehler

1. **V3 und E1.8 (`analyze_v3_e18_report.py`).** Das Skript las `analysis/config.json`. Die Auswertung schreibt `analysis/analysis_config.json`. Beide Berichte wären auf echten Läufen sofort abgebrochen. Die Tests bemerkten es nicht, weil sie die Datei selbst unter dem falschen Namen anlegten. Skript und Testdaten sind korrigiert.
2. **E1.6-Sun (`analyze_e16_sun.py`).** Die Familie der analytischen Polygone hieß in der Liste `analytic_polygon`, die Zuordnung liefert `ana_poly`. Sieben der 25 Formen wären in `by_family.csv` ohne Meldung weggefallen. Die registrierten Tests waren nicht betroffen. Ein neuer Test verlangt alle vier Familien.
3. **W8-Achsen (`analyze_w8_axis_report.py`).** Die Legende verdeckte einen Messwert und ist verschoben. In [#141](leftovers_141_r1.md) mit fünf Kandidaten angesehen, die Legende verdeckt nichts mehr.

## Geprüft

- **E1.6-Sun.** Die Testfamilien (7, 4 und 4 Tests) und die Annahmeregeln entsprechen der Registrierung vom 25.12. Unvollständige Dichten erhalten p = 1. Mit denselben Funktionen ergeben die VAL-Daten aus E1.4 die erwarteten Richtungen, etwa −10,67 (RBF) und −4,67 (AK) für `dit630+S60` gegen `dit630@0`, hier über 25 Formnamen ohne Zusammenlegung. Der Trockenlauf des Runners nennt 450 Missionen, der Trockenlauf der Kette ist in Ordnung.
- **V3 und E1.8.** Nach der Korrektur lädt das Skript E1.1 und E1.4 vollständig, die Protokollprüfung besteht, und kein Verfahren kommt doppelt vor. Auf echten V3- und E1.8-Daten kann es erst nach den Läufen geprüft werden.
- **W8-Achsen.** Ein Durchlauf mit den vorhandenen Läufen (CE1, CE2, CE3, CE5, TR3a) endet ohne Fehler und meldet neun fehlende Kandidaten. TR3a ist ein einzelner zweiter Seed. Das graue Band zeigt eine beobachtete Abweichung, keine geschätzte Streuung.
- 13 Tests bestanden (`test_v3_e18_report`, `test_e16_sun`, `test_w8_axis_report`, `test_e14_e15_report`).

## Nicht geprüft

`analyze_e14_e15_report.py` habe ich nur über seine Tests geprüft. Das Ergebnis von E1.5 braucht nach der Auswertung ein eigenes Review.
