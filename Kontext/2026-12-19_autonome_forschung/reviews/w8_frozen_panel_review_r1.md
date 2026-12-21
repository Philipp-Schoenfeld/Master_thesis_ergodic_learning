# W8.3c ? Nichtautorpr?fung #54 am 21.12.2026

**Nach Korrekturen freigegeben f?r #35.** Codex pr?fte den von Claude Code in 002556b40 erstellten Erzeugungspfad gegen Review #50 und Plan ?4.6. Codex war am fr?heren Auswerter beteiligt. Das Urteil betrifft die Implementierung. Die 75 GPU-Zeilen stehen aus.

## Vergleichbarkeit

- Beide Pfade nutzen eval_w8.prepare_targets in der urspr?nglichen Reihenfolge. Die Starts aus der Zieldichte (42), 256 Teilchen (100+i) und 16 CPU-Rauschtensoren (1000+i) sind gepaart. Das ist kein blindes Active Sensing. Erst bei der Auswertung wird nach Formnamen sortiert.
- frozen_stageA registriert nur den Sampler. evaluate_shape ?bernimmt Auswahl je Metrik und Adam mit 25/200 Schritten. Die externen Vergleiche bleiben deskriptiv au?erhalb F8. F?r ?4.7 z?hlt das Intervall gegen?ber dit630.
- sampler_variants.sample klont x0 und setzt CP0 am Ende immer (Zeile 267). dit630 h?lt den Start zus?tzlich w?hrend Euler fest. old500 erh?lt die FiLM-Bedingung. Bei selfsup bleibt nach dem Direktaufruf bis auf CP0 alles unver?ndert. Ein startkonditionierter selfsup-Checkpoint wird abgelehnt.
- start_err_untouched ist das maximale absolute Koordinatenresiduum ?ber alle Kandidaten. Bei selfsup stammt es aus dem direkten Vorw?rtslauf, bei old500 aus der ungecachten CFM-Wiederholung und ist daher eine N?herung. sampler_max_diff misst nur CP1?24, bei selfsup die Invarianz dieser Punkte. Vor der Interpretation in #35 Maxima je Modell pr?fen und CFM-Abweichungen ?ber 1e-4 untersuchen (CPU-Testtoleranz, keine GPU-Gleichheitsgarantie). selfsup ben?tigt einen Vorw?rtslauf trotz gemeinsamem Protokollfeld sample_steps=16.

## Befunde und Pr?fung

1. Wesentlich, behoben. final_iters steht vor dem Zeilenende. Ein Abbruch danach konnte beim Resume als fertig gelten. Jetzt werden Zeilenabschluss, Schema, Duplikate, Budgets, Gitter, endliche Hauptwerte und beide SHA-Pr?fixe gepr?ft. Bei besch?digter Datei in neuem Ordner starten. Doppelte Modellnamen sind gesperrt.
2. Wesentlich, behoben. load_frozen akzeptierte vertauschte Checkpoint-Zuordnungen. Jetzt pr?ft es den Identit?tsfingerprint, alle drei Checkpoint-Schl?ssel, das Vollprotokoll und dieselben Zeilenmerkmale. Die 75 Schl?ssel m?ssen vollst?ndig sein. Der Fingerprint bindet die registrierten Checkpoint-Dateien und ev.code_files plus Stage-A-Sampler, Panel, selfsup-Modell und Planer sowie apply_cfm_belief. Das Ger?t geh?rt nun zur Identit?t, damit Zeitmessungen beim Resume vergleichbar bleiben. Neue Ausgabe f?r #35 verwenden.

CPU mit CUDA_VISIBLE_DEVICES=-1 und OMP/MKL/OpenBLAS je ein Thread, aus thesis_architecture:

    ../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider research_2026_12/tests/test_w8_frozen_panel.py research_2026_12/tests/test_w8_confirm.py --basetemp=../Kontext/2026-12-19_autonome_forschung/runs/pytest_tmp_r54_2139

7 bestanden in 31,62 s mit einer Dash-Warnung. Echter dit630-Checkpoint, selfsup-Testmodell, synthetische Manifest- und Abbruchf?lle. F?r old500 wurden der Code und die vorhandenen Smoke-Werte aus #50 gepr?ft.
