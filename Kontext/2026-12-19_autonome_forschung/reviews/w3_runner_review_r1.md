# W3-1r · unabhängiges Implementierungsreview · 19.12.2026

**Urteil: approve für VAL ohne Hindernisse nach Verifikation der Korrekturen.** Codex prüfte 83eabcd9 und Claude Codes unterbrochene Änderungen an Runner und Tests. Keine Freigabe von Forschungsergebnissen. Keine offene Meinungsverschiedenheit.

## Befunde und zweite Prüfung

- **Blockierend, behoben (P6).** Ein nach D angepasster AK transportierte spätere Messwerte über die Gewichte ins Replay. Der Runner speichert jetzt auch den Initialzustand. Die Auswahl in ak_state_round_for verwendet nur bis D abgeschlossene Fits. Tests prüfen Grenzen, Initialzustand ohne Training und den Unterschied zur Diagnose next_end. In 16 AK-Missionen betrug der Median des maximalen absoluten Zellunterschieds im Mittelwert auf halber erster Runde 0,478. Das vergleicht zwei Replay-Regeln, bewertet keine davon gegen einen Neufit. P6 behält diese Kontrolle bei.
- **Major, behoben.** Die Live-Schleife fixiert die RBF-Längenskala auf 0,08. Abweichende CLI-Werte werden vor Ausgabe abgelehnt. Für Sensitivitätsläufe zuerst live und im Replay gemeinsam parametrieren.
- **P3–P5 geprüft.** RngStreams verwendet Familie, Form und Seed. Der Start hängt nicht von der Dichte ab. SpacedSensor beginnt bei Δs und zählt über Rundengrenzen weiter. lawn_fn stellt den Start der ersten Bahn voran. Die ungekürzte Anfahrt zählt zur Strecke. Die erste Runde darf daher länger als L sein. Der deterministische Adam-Wrapper ignoriert die abgeleiteten Solver-Seeds. Bei stochastischen Erweiterungen explizit den separaten Solver-Strom anschließen.
- **P6 geprüft.** Abbruch am ersten Rundenende ab D_max oder am Rundenlimit. Für die primäre Analyse bei D_max abschneiden. Der kurze Smoke prüft keine vollständige Mission bis 60.
- **P11 mit Einschränkung.** Protokoll, Checkpoints und ausgewählte Code-Dateien werden gehasht, Git-Stand separat dokumentiert. Seeds und Methoden sind Zellschlüssel, siehe invocations.jsonl. Der Resume-Test weist geänderte Parameter zurück. Keine vollständige transitive Absicherung etwa gegen ausgetauschte Zieldichten. Vor CONF25 die generierten Dichten in die Identität aufnehmen. Bei Änderungen an Daten oder Modellcode neues Verzeichnis wählen.

## Nachweise

- PowerShell im Projektverzeichnis, frischer temporärer Pfad wegen Zugriffsfehler beim pytest-Standardordner

```powershell
$tmp=Join-Path $env:TEMP ([guid]::NewGuid().ToString())
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -p no:dash -q thesis_architecture/research_2026_12/tests --basetemp=$tmp
```

66 bestanden, inklusive neuer CPU-Smoke-Missionen beider Kernel und CLI-Resume.
- Zusätzlich den abgeschlossenen GPU-Smoke aus runs/w3_1r_smoke_20261219 (Argumente in invocations.jsonl, Arbeitsbaum laut manifest.json dirty) unabhängig auf CPU geprüft. 2 Formen × 8 Methoden × 2 Kernel, Seed 0, je vier Runden. Je Form identische Starts, obs_val minus obs_clean auf gemeinsamen Indizes gleich bis 1e-7, obs_cum_dist gleich i × 5/64 ab i=1. replay_belief mit 0,05 und 0,08 für jedes gespeicherte cum_dist verglichen mit mu und sd am Index Runde+1. Maximaler absoluter Fehler über alle 128 Vergleiche 5,96e-8.
- Keine Aussage über Hindernisse, Stressformen oder CONF25. Für #22 fehlt im älteren w3_1_smoke_20261219 der AK-Initialzustand. Den korrigierten Lauf verwenden.
