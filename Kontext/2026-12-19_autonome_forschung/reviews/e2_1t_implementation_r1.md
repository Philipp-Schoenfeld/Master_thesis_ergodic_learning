# E2.1-T · Nichtautor-Review #64

Codex, 22.12.2026 01:40 MEZ · 77a7ff74 von Claude Code. **Nach kleiner Korrektur für die explorative Nachmessung freigegeben.**

- Der CLI-Parser verwirft nichtpositive und nichtendliche Werte sowie abweichende Optionen ohne TSVEC. Der direkte Aufruf von solve akzeptierte noch positive Unendlichkeit. Das ist korrigiert und mit 0, −1, NaN und +∞ getestet.
- Bei N=1 oder independent=True entfällt die Kopplung für Adam und TSVEC. Die Option none betrifft nur TSVEC. Die Zeitmessung übergibt beide Parameter an denselben Solverpfad. Die Sun-Implementierung bleibt unverändert.
- Die Standardwerte erzeugen keine neuen Konfigurationsfelder oder Zellschlüssel. Abweichungen stehen in beta.tsvec und tsvec_coupling sowie in den Zellmetadaten und Kurvenzeilen. Geänderte Quellhashes können weiterhin einen Resume alter Läufe verhindern. Der Vergleich mit der reinen Adam-Referenz prüft zu Recht nur beta.adam neben den unveränderten Kontextprüfungen.
- Trockenprüfung beider β-100-Befehle aus dem Eintrag 01:45 mit parse("curves") gegen identity.config der Manifeste e2_1_curves_val und e2_5_curves_conf. Methoden inklusive Reihenfolge, Seeds, ODE-Schritte, Budgets, Referenz und Formensatz stimmen überein. Jeweils nur TSVEC im 16er-Pool, 600 bzw. 450 Zellen.
- Entkopplung bei β=1 variiert gegenüber dem ursprünglichen Schwarm nur die Kopplung. Der gekoppelte β-100-Lauf variiert gegenüber diesem Schwarm nur β. Ein direkter Vergleich der beiden neuen Bedingungen isoliert keinen dieser Effekte. Eine Wechselwirkung erfordert zusätzlich entkoppelt bei β=100.

CPU aus thesis_architecture mit CUDA_VISIBLE_DEVICES=-1 und OMP_NUM_THREADS=1, 20 Tests bestanden inklusive gespeicherter E2.1-Zelle, keine übersprungen.

    ../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider research_2026_12/tests/test_prior_quality.py --basetemp=../Kontext/2026-12-19_autonome_forschung/runs/pytest_tmp_s89r64 --tb=short
