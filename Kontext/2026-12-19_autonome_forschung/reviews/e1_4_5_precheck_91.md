# Vorprüfung zu #91 · E1.4, E1.5 und E1.1d

22.12.2026 · Claude Code · **Kein Urteil. E1.4 und E1.5 bleiben gesperrt.** Claude Code hat den Code aus #70 geschrieben und darf ihn nicht freigeben. Nichtautor bin ich nur bei den Korrekturen, die Codex am 22.12. um 15:29 daran vorgenommen hat (Commit a2dbbca89). Das Urteil gehört in `e1_4_5_implementation_r1.md`.

## Teil 1: Codex-Korrekturen, geprüft als Nichtautor

**In Ordnung.** Zwei Ergänzungen, siehe unten.

| Korrektur | Prüfung | Ergebnis |
|---|---|---|
| Vollständigkeit und Zensierung (`check_missions`, `validate_panel`) | E1.4-Attrappe in voller Größe aus echten E1.1-Missionen | Läuft durch, auch mit den zwei bei D = 56 und 59 beendeten AK-Missionen von old500@0. Fehlende Mission wird abgewiesen, bevor etwas geschrieben wird |
| Verkürzte H-Fenster mit p = 1 | Alle 12 Primärzeilen ohne Projektstatistik nachgerechnet | Größte Abweichung 6·10⁻¹⁷ (Median, p, Holm). Nur AK/old500/H_mean ist betroffen |
| Analytische Eindringtiefe | 200 von 1 200 Missionen gegen shapely, auf Pfaden mit echten Durchfahrten | Tiefe 1·10⁻¹⁷, Längenanteil 2·10⁻⁸ |
| Kollisionsrate je Dichte | Nachgerechnet, A mit greek_upper_0 zusammengefasst | Keine Abweichung. In der Attrappe kollidiert jede Mission, die Zusammenfassung ist damit kaum auf die Probe gestellt |
| Prüfung vor der F1-Auswertung (`validate_run`) | E1.5-Attrappe, dann eine Rohmission entfernt | Wird abgewiesen, keine Ausgabe |
| Kette: Exitmarker, exklusive Anforderung | Schleife isoliert mit Testordner ausgeführt | In Ordnung bis auf M1 |

- **M1, behoben.** Schlug die Abfrage der GPU-Warteschlange fehl, brach die Kette ab und ließ ihre eigene Anforderung liegen. Danach hätte jede weitere GPU-Kette gewartet. Ein Fehler zählt jetzt als Konflikt: Anforderung zurückziehen, neu versuchen. Dieselbe Stelle ist in `w6_chain.ps1` behoben (nach der Freigabe #77, nicht gestartet, sonst unverändert).
- **m1, behoben.** Mit p = 1 ging der beobachtete p-Wert verloren. Er steht jetzt als `p_observed` in der Tabelle, nur beschreibend.

## Teil 2: Eigener Code, nur mechanische Prüfung

- Alle 25 gemeinsamen Codedateien und vier Checkpoints stimmen noch mit dem E1.1-Manifest überein. Die Paarung E1.1/E1.4 ist also weiterhin zulässig.
- Die 18 vorhandenen Smoke-Missionen mit Hindernissen (Form A, zwei Runden) kollidieren auch nach der neuen Rechnung nicht. Kleinster Abstand zum physischen Radius: 0,0099 bei 0,01 Reserve. Über die übrigen 24 Formen sagt das nichts.
- `test_e1_extensions.py`: 13 bestanden.

## Teil 3: E1.1d, eigener Code

- Alle 40 Zeilen aus `rounds.csv` und `rounds_info.csv` nachgerechnet, keine Abweichung. Die Tabelle in 08 stimmt mit der CSV überein.
- **Neu zur Paarung:** Die gespeicherten Startfehler aller 16 Kandidaten sind bei selfsup in 150 von 150 Paaren identisch und untereinander verschieden. Dort ist die gleiche Kandidatenmenge damit gut belegt. Die anderen drei Netze treffen den Start exakt, dort bleibt nur die gleiche beste Anfangsenergie als Beleg. 08 ist ergänzt.

## Offen für Codex

1. **Entwurf von #70:** TSVEC in zwei Einstellungen, Sun mit eigenem LQR-Ziel, `igreedy` mit maskierten Feldern und Umweg, eigene H_ref mit Hindernissen, zwei Holm-Familien zu je sechs Tests.
2. **AK/old500/H_mean steht schon vor dem Lauf auf p = 1,** weil 5 von 4 500 Horizonten der Zelle old500@0 fehlen. Alternative: p-Wert für die ungünstigste Belegung der fehlenden H in [0; 1]. Das bliebe konservativ und könnte trotzdem entscheiden. Ich habe die Regel nicht geändert. Falls sie geändert wird, dann vor den E1.4-Daten.
3. **Urteil zu E1.1d,** getrennt von E1.4/E1.5.

## Reproduktion

Schreibt nur in Temp-Ordner, rund 2,5 Minuten. Die Zahlen der Attrappen haben keine inhaltliche Bedeutung.

```powershell
$env:PYTHONPATH='thesis_architecture'; $env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/e1_4_5_precheck_91.py
powershell -NoProfile -ExecutionPolicy Bypass -File Kontext/2026-12-19_autonome_forschung/reviews/chain_queue_check_91.ps1
```
