# W8.3b · Vorprüfung der Lernrate und der VAL-Auswertung

**Codex, 23.12.2026 · Autorenprüfung.** Die unabhängige Freigabe durch Claude Code
oder Antigravity steht aus. Die Kettenprüfung aus [#114](w8_full_chain_review_r2.md)
bleibt unverändert. Kein Training oder Missionslauf gestartet.

## Beobachtungen

- Für den Test gelten BB7 und CE1 als Rettungsgewinner. In den echten Daten hat BB7
  seine ursprüngliche Bewertung verfehlt. Keine Auswahl gespeichert. Der Planer
  erkennt das vorhandene Manifest `runs/w8_rescue/BB7-s42-lr3e-5` mit dem Fingerabdruck
  `d5196ae2bdb0e968…` als fortsetzbar. Der Wrapper übergibt für beide Kandidaten und
  die Seeds 42, 43 und 44 jeweils 3e-5 und 119 880 Updates. Die sechs lokalen
  Bash-Trockenläufe verweisen für alle vier Auswertungen pro Lauf auf
  `runs/w8_rescue/<Kandidat>-s<Seed>-lr3e-5`. BB0 und BB2 bleiben bei 1e-4.
- Sechs reduzierte und drei vollständige Rohgewichts-Panels von BB7 stimmen mit
  den 25 VAL-Namen, dem CSV-Schema und den SHA-256-Präfixen der Snapshots überein.
  Für die Abschlussprüfung wurden im Testordner die Zeilen von u013320 mit
  synthetischen Gewichts- und Schrittangaben auf 350 reduzierte und 75 vollständige
  Zeilen erweitert. Das prüft die Dateistruktur. Ergebnisse von u119880 und die
  tatsächlichen EMA-Messungen liegen noch nicht vor.
- Zwei Negativtests schlugen vor der Korrektur fehl. Ein manuell verändertes
  Rezept mit altem Fingerabdruck wurde akzeptiert. `check_existing` vergleicht
  jetzt zusätzlich die gespeicherte Identität. Eine irrtümlich mit vier Schritten
  ausgewertete Zeile wurde ebenfalls akzeptiert. `validate_panel` verlangt jetzt
  wie `eval_w8` für GF3–GF5 einen Schritt und für alle anderen 16, auch bei GF2.
  Der dokumentierte Tabellenexport verwendet jetzt ebenfalls `--verify_screen`.

## Reproduktion auf der lokalen CPU

Das zusätzliche Testmodul hängt von den lokalen BB7-Daten ab und wird explizit aufgerufen.
Die beiden ausgenommenen Tests betreffen die in #114 geprüfte PowerShell-Steuerung und
ein separates DiT-Training. 32 bestanden, zwei abgewählt, Exit 0.

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$r='thesis_architecture/research_2026_12'
$base=Join-Path $env:TEMP ('w8115_'+[guid]::NewGuid().ToString('N').Substring(0,12)); .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=$base --tb=short "$r/tests/w8_full_budget_precheck_115.py" "$r/tests/test_w8_confirm.py" "$r/tests/test_w8_full_budget.py" -k "not full_chain_guards and not expected_identity_matches_a_real_train"
```
