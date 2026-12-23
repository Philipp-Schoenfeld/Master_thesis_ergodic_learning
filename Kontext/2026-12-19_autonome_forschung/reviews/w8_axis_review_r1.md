# W8.3a · Prüfung der Achsenläufe vor dem Start (#113)

**23.12.2026 · Codex · Urteil nach Korrekturen freigegeben für 13 Läufe.** Grundlage sind
Claude Codes Stand 32cb06fc7, der gesicherte Zwischenstand b4fdde811 und der Nachtrag 7b738d5a7.
Ich habe als Nichtautor der ursprünglichen Skripte die Prüfung begonnen und die eigenen
Korrekturen mit Regressionstests kontrolliert. Dieses Urteil betrifft die Auswahl und
Ausführung. Es ersetzt weder das Architekturreview #111 noch die spätere Ergebnisprüfung.
TR1 bleibt gesperrt. Kein Start, keine Wahl von R, keine Änderung in `w8/*.py`.

## Auswahl und Messungen

| Prüfpunkt | Befund und Korrektur |
|---|---|
| R nach Plan §3 und §4.2 | Das geometrische Mittel der drei späten Q-Werte pro Form und die Zusammenfassung von A mit greek_upper_0 ergeben 24 Dichten. Unter allen Netzen mit Q ≤ 1,05 × Minimum entscheidet die kleinere warme Inferenzzeit. Fehlende Backbones oder unbrauchbare Zeitwerte sperren die Wahl. |
| Rettung nach §8, 20.12. Punkt 7 und 22.12. 17:25 | Für jeden Kandidaten gilt streng > 1,5 beim Verhältnis der Mediane von E_arclen nach 25 Adam-Schritten bei Update 3 996. Genau ein weiterer Versuch mit Seed 42 und lr 3e-5. Das kleinere Q zählt. Das gilt auch für CE, GF und TR. Ein geändertes R kann weitere Fälle auslösen. Bereits vorliegende zweite Versuche solcher Fälle wurden zuvor übergangen. Jetzt werden sie berücksichtigt. |
| Gepaarter Vergleich | Pro Dichte zuerst log(Q_Variante / Q_R), dann Median, Bootstrap über Dichten und Rücktransformation. Wilcoxon auf den 24 Log-Verhältnissen. Q_param wird separat ausgegeben. Der Quotient zweier über Dichten gebildeter Mediane dient nur der Rettungsregel. Ein Trainingsseed erlaubt keine Aussage zur Stabilität über Trainingsläufe. |
| SYS1 nach 23.12. 03:50 | Nur bei oberer KI-Grenze < 1. Je Achse bleibt das kleinste gepaarte Verhältnis. In aufsteigender Reihenfolge entfallen unverträgliche Kombinationen gemäß `variants.adapt` und `data.make_batch` (GF2 mit CE, GF mit dichtem CE oder TR2, dichtes CE mit TR1). SYS1 entsteht erst ab zwei kompatiblen Gewinnern. |
| Familien und Seeds | TR3b gehört zu TR. TR3a läuft zuerst mit Seed 43 und dient ausschließlich zur Einordnung der Seed-Streuung. Es zählt bei Rettung, SYS1 und auch beim Vorschlag für das Vollbudget nicht mit. Die anderen zwölf Läufe nutzen Seed 42. Der zusätzliche Schalter für TR1 wurde nur trocken geprüft. |

**Unabhängige Stichprobe aus den Laufdaten.** Ich habe die CSVs der sechs fertigen Backbones
und des zweiten BB7-Versuchs schreibgeschützt eingelesen und Q mit einer separaten Gruppierung
und `statistics.geometric_mean` berechnet. Alle sechs Werte stimmen bis auf relative Toleranz
10⁻¹² überein. BB0 hat Q = 0,10169, BB2 hat 0,10465 und ist schneller. Daher ergibt die
Regel derzeit BB2. Nur BB7 löst die Rettung aus (Faktor 1,9848). Sein zweiter Versuch
ersetzt den ersten nicht. Mit der erforderlichen Gesamtmenge sperrt `choose_reference`
korrekt wegen BB1, BB5 und BB8. Diese Kontrolle legt keine Rangfolge fest.

## Befunde zur Ausführung

1. **Blockierend, behoben.** Der normale Evaluator erlaubt abweichende Schrittzahlen nur
   für GF2. Der frühere direkte Aufruf für R wäre abgebrochen. Der Adapter
   `eval_w8_reference` setzt die Schrittzahl nur im eigenen Prozess und stellt die Vorgabe
   wieder her. Eigene Verzeichnisse und Fingerprints für 1, 2 und 4 Schritte schützen
   die reguläre 16-Schritt-Messung. Alle sechs Zusatzmessungen verwenden Update 13 320
   und gehen nicht in Q ein. Der CPU-Test prüft die tatsächliche Konfiguration bis vor
   dem Laden der Gewichte.
2. **Blockierend, behoben.** Die bereits laufenden Ketten E2.1-T und E1.6 erkennen
   `w8_rescue` nicht als Prozess und stellen ihre Anforderungen unabhängig voneinander.
   Eine weitere Rettung hätte mit ihnen konkurrieren können. Neue Rettungen warten daher
   auf die E1.6-Endmarke und belegen exklusiv eine Anforderung nach dem W6-Verfahren.
   Die Achsenkette prüft die Warteschlange erneut unmittelbar nach Wartezeit und Hashprüfung.
   Fehler der Prozessabfrage erlauben keinen Start. Keine der laufenden Ketten wurde geändert.
3. **Wesentlich, behoben.** Eine vorhandene Zusammenfassung genügte als erfolgreicher
   Kurztest und ein einzelner Snapshot als Trainingsabschluss. Beide Stufen prüfen jetzt auch
   Abschlussgrund und Schrittzahl. Beim Wiedereinstieg gilt `--resume` nur mit Checkpoint.
   Exit 75 und 130 erlauben die Fortsetzung. Ein Python-Fehler mit Exit 1 im Haupttraining
   wird nicht zwölfmal wiederholt. Ein fehlender Checkpoint bei bestehendem Manifest
   erfordert eine Diagnose, das Manifest bleibt geschützt.
4. **Wesentlich, behoben.** Ein erfolgreicher Evaluatorprozess garantierte keine vollständige
   Tabelle. `w8_axis check` prüft am Ende die 25 VAL-Formen, sechs reduzierte und drei volle
   Messstände sowie die sechs zusätzlichen Tabellen einschließlich der Snapshot-Kennung.
   Die Auswertung prüft Seed, Lernrate, Referenz, Schrittzahl und Paarung auch für
   Rettungsläufe. Eine volle Tabelle ohne reduzierte Messungen reicht nicht. Erst nach
   Abschluss der Kette `compare` aufrufen.
5. **Wesentlich, behoben.** `Get-PSDrive C` lieferte hier für Free einen leeren Wert.
   `DriveInfo.AvailableFreeSpace` meldete rund 61 GiB. Beide Ketten vergleichen damit
   ungerundet gegen 20 GiB. Der Codevergleich der Achsenkette beginnt vor der Wartezeit
   und umfasst nun zusätzlich den Adapter. Eine abweichende Referenzdatei ist nur im
   Trockenlauf erlaubt.

## Nachweise und Grenzen

45 CPU-Tests bestanden, einzeln je Datei ausgeführt. Beim ersten Versuch konnte pytest
seine Standardordner für temporäre Testdaten nicht verwenden. Mit einem frischen
Verzeichnis pro Aufruf liefen alle Tests durch. Aus dem Projektstamm in PowerShell

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($suite in 'axis','screen_summary','screen_sensitivity','full_budget') {
  $tmp=Join-Path $env:TEMP ('w813_'+[guid]::NewGuid().ToString('N').Substring(0,12))
  .venv/Scripts/python.exe -m pytest -p no:cacheprovider --basetemp=$tmp --tb=short -q "thesis_architecture/research_2026_12/tests/test_w8_$suite.py"
  if ($LASTEXITCODE -ne 0) { throw $suite }
}
```

| Trockenlauf unter `runs/logs` mit PowerShell | Ergebnis |
|---|---|
| `w8_axis_chain.ps1 -DryRun -ReferenceFile <temporäre JSON>` mit `{"reference":"BB2","frozen":true}` | Exit 0, 13 Kurztests, 13 Trainings und sechs Zusatzmessungen |
| Zusätzlich `-IncludeTR1` | Exit 0, 14 statt 13. Keine Freigabe für TR1 |
| Dieselbe JSON mit `frozen=false` | Exit 3 |
| `w8_rescue_chain.ps1 -DryRun -Candidate CE1 -Reference BB2` sowie `-DryRun -Candidate BB8` | Je Exit 0, Referenz nur bei CE1, korrekte Ausgabepfade und beide Auswertungen |
| `w8_rescue_chain.ps1 -DryRun -Candidate CE1` | Exit 4 wegen fehlender Referenz |

Isolierte PowerShell-Prüfungen erkannten den fertigen BB2- und den laufenden BB8-Stand,
simulierte Trainings- und Referenzprozesse, eine fehlgeschlagene Prozessabfrage und eine
erst während der Wartezeit eintreffende Anforderung. Die Abläufe mit tatsächlich konkurrierenden
GPU-Prozessen wurden nicht gestartet. Exit 0 der Achsenkette belegt vollständige Standardläufe.
Erst `compare` meldet die zusätzlich ausgelösten Rettungen. Bei numerischer Divergenz
ohne auswertbare Tabelle ist der zweite Versuch nach dokumentierter Diagnose manuell
einzuplanen. Bei einem siegreichen Rettungslauf als R sperrt das Skript die Wahl, bis die
Achsen dieselbe Lernrate beherrschen. Bei der Vollbudgetwahl auch mögliche Rettungen
aus `axis_summary.json` und `axis_reference.json` berücksichtigen. Der allgemeine
Vorschlag von `w8_screen_summary` allein enthält diese Ersetzungen nicht.
