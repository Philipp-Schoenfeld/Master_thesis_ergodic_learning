# Review CONF25 (Bestätigungsformen) – Runde 1

20.12.2026, ca. 02:05–02:11 · Prüfer: Claude Code (Nichtautor; CONF25 stammt von Codex) · Subtask #23

**Urteil: freigegeben (approve), mit einer kleinen Korrektur im Runner.** CONF25 kann für die Bestätigungsläufe
E1.6/E2.5 verwendet werden.

## Geprüft

| Punkt | Ergebnis |
|---|---|
| Familienmix | 8 Glyphen, 2 gmm, 4 gmm_complex, 3 ana_poly, 4 ana_poly_complex, 4 organic. Das entspricht genau dem Mix der 25 VAL-Formen (8 Glyphen inkl. A/greek_upper_0, 6 GMM, 7 Polygone, 4 organisch). |
| Glyphen disjunkt | Verwendet werden die kyrillischen Zeichen Б Д Ж И Ф Ц Ш Я. `shape_library.py` enthält kein einziges kyrillisches Zeichen, also gibt es im Datensatz keine kyrillischen Glyphen. Bewusst fehlen die mit Latein identischen Zeichen (А, В, Е, Н, О, Р, С, Х …). Die nächsten Trainingsdichten liegen bei H = 0,29–0,55. |
| Seeds disjunkt | Die Trainings-Seeds sind `i + Offset` mit den Offsets 0/1000/5000/6000/7000 (`shape_library.py:1030–1037`), alle < 8000. CONF25 verwendet 900000–900016. `audit()` rechnet die Offsets aus den DB-Namen nach und bricht bei einer Kollision ab. |
| Hellinger | Implementiert als `H = sqrt(1 − BC)` auf normierten 64×64-Dichten. Das Minimum gegen alle 750 Trainingsdichten liegt bei 0,154 (`conf_gmm_900001`), > 0,1 auch mit α = 1e-3. Gegen VAL ist der Abstand ebenfalls > 0,1. Die Verteilung ist der von VAL ähnlich: CONF25 Quantile 0,154/0,255/0,387/0,464/0,632 gegen VAL 0,162/0,256/0,344/0,423/0,531. CONF25 ist also nicht leichter als VAL, eher etwas weiter vom Training entfernt. |
| Duplikat A/greek_upper_0 | Die Hashes beider Namen in nearest.csv sind identisch und wurden erkannt. P1 (Plan Z. 28) und die Statistikregel (Z. 383) fassen beide Namen vor Bootstrap und Tests als eine Einheit zusammen. Korrekt. |
| Tests | `tests/test_confirm_shapes.py`: 2 bestanden. Das schließt die Reproduktion der eingefrorenen SHA-256 aller 25 Ziele auf diesem Rechner ein. |
| Runner-Fingerprints | `run_blind_missions.py:664–667` und `run_prior_quality.py:464` schreiben Zielhashes in den Fingerprint. **Befund m1:** `as_reference.py` (E1.0 für CONF25) tat das nicht; der Fingerprint enthielt nur `shape_set='CONF25'`. Weder `confirm_shapes.py` noch `shape_library.py` stehen in den gehashten Code-Dateien. Die Glyphen hängen vom Font-Rendering ab, daher hätte ein geändertes Ziel ein inkompatibles Resume nicht ausgelöst. **Behoben:** Für CONF25 schreibt `as_reference.py` jetzt `truth_sha256` über alle 25 Ziele, wie `run_blind_missions`. VAL-Konfigurationen bleiben unverändert, also bleibt `e1_0_href_val` resume-kompatibel. Smoke in `%TEMP%`: 1 Zelle, Manifest mit 25 Hashes. `tests/test_as_reference.py`: 6 bestanden. |

## Hinweise (keine Änderung nötig)

- Die Hashes in nearest.csv beziehen sich auf das 64er-Gitter, die Runner-Hashes auf `truth_res` (96). Sie sind
  daher nicht direkt vergleichbar, aber jeweils in sich konsistent.
- Die Fonts für die Glyphen kommen vom lokalen System. Auf einem anderen Rechner (Cluster) zuerst
  `test_confirm_shapes.py` ausführen; die Hash-Prüfung schlägt an, falls das Rendering abweicht.
