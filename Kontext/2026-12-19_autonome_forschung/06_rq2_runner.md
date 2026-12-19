# W4-0 · RQ2 technisch reproduzieren (19.12.2026)

Die kurzen Läufe prüfen ausschließlich die Implementierung. Vor großen Läufen muss ein anderer Agent #15 prüfen. Die Protokollentscheidungen stehen in [decisions.md](decisions.md), Abschnitt W4-0. Alle Befehle laufen lokal im Projektstamm in PowerShell. Für Wiederholungen neue IDs wählen. Ein bestehender Lauf akzeptiert bei gleicher Identität zusätzlich --resume.

```powershell
$p = '.venv/Scripts/python.exe'
$r = 'thesis_architecture/research_2026_12'
$filters = @('--shapes','A,rand_gmm_10','--seeds','0','--smoke')
& $p $r/build_reference.py --exp_id w4_ref_smoke @filters
& $p $r/run_prior_quality.py --exp_id w4_curves_smoke --reference_id w4_ref_smoke @filters
& $p $r/time_end_to_end.py --exp_id w4_time_smoke --reference_id w4_ref_smoke --methods old500,ray --repeats 1 @filters
```

- [Referenz](runs/w4_ref_smoke/best_known.csv) und [alle Neustarts](runs/w4_ref_smoke/reference.csv) mit [Manifest](runs/w4_ref_smoke/manifest.json). Zwei Iterationen je Lauf. Alle vier Minima stimmen mit dem kleinsten Wert der jeweiligen acht Neustarts überein.
- [Kurven](runs/w4_curves_smoke/curves.csv), [Schwellen](runs/w4_curves_smoke/thresholds.csv), [Lehrerabgleich](runs/w4_curves_smoke/teacher_matches.csv), [erweiterte Referenz](runs/w4_curves_smoke/extended_reference.csv) und [Manifest](runs/w4_curves_smoke/manifest.json). 160 Zeilen aus 32 Zellen. Keiner der beiden Lehrerstarts passte. Ein Vergleich mit diesen Lehrern wäre ungepaart. Die Gewinnerpfade für spätere Panels liegen lokal unter cells/ als winner_xy.
- [Messungen](runs/w4_time_smoke/timing.csv), [Schwellen](runs/w4_time_smoke/thresholds.csv) und [Manifest](runs/w4_time_smoke/manifest.json). 48 Messungen einschließlich der solverlosen Projektionen bei Budget 0. Die 576 Schwellenzeilen der Kurven und 144 der Messungen wurden separat gegen die CSV-Werte geprüft. Dieselben Gewinner bei allen 48 Vergleichen. Maximaler absoluter Unterschied in E_arclen zwischen Kurven und Zeitlauf bei Adam und TSVEC jeweils 0, bei Sun 1,041 × 10⁻⁵. Dieser kleine Test prüft keine numerische Äquivalenz bei langen Läufen.
- Vorprüfungen früherer Codefassungen auf A mit --seeds 0 --pools 1 --smoke. [Hindernis](runs/w4_obs_s2/curves.csv) mit --methods ray --obstacles dice6, [Piloten](runs/w4_pilot_s4/curves.csv) mit --methods unet2_s42_u13320,dit6_s42_u9990 --solvers adam. Der Strahl war nach der Politur weiterhin unzulässig. Diese Vorprüfungen bleiben getrennt von den gepaarten Smoke-Läufen.

## Nach Review

Ohne --smoke verwendet build_reference.py acht getrennte Ensembles pro Form, Start und Metrik mit 1000 Adam-Schritten. Für die Stabilität denselben Befehl mit neuer ID und --stability --reference_id <Basis-ID> ausführen. Standardmäßig sind das fünf Formen mit 16 Neustarts und 3000 Schritten. Der Runner meldet die Eskalationsregel in stability.csv. Bei Eskalation --stability mit expliziter vollständiger --shapes-Liste verwenden. Beim Hauptlauf die Zellenzahl in status.json vor der Auswertung prüfen. max_minutes begrenzt den Start neuer Zellen, eine laufende Zelle wird abgeschlossen. Ab 20 Minuten gilt der Relay-Detach-Ablauf.

run_prior_quality.py und time_end_to_end.py bekommen die gewählte Referenz über --reference_id. Standardmäßig verwenden beide alle vier Hauptnetze und vier Baselines. Der Zeitlauf verwendet zehn Formen und drei Wiederholungen mit einem Start. Für E2.6 zusätzlich --methods dit630,unet630,old500 --steps 4,8,16,32,100 --pools 1,4,16,64 --solvers adam --budgets 0,25 --seeds 0. Für die Piloten einen separaten Prozess mit obigen Methodennamen starten. Pro Hindernislayout eigene Referenz und eigene Kurven mit identischem --obstacles. Für OOD --shape_set stress --seeds 0, für die Bestätigung --shape_set CONF25 erst nach Freigabe und Einfrieren.

Zusätzliche technische Prüfungen mit verkürztem Budget (keine Entscheidung zur Eskalation aus diesen Daten).

```powershell
& $p $r/build_reference.py --exp_id w4_stability_smoke --reference_id w4_ref_smoke --smoke --stability --shapes rand_gmm_10 --seeds 0
if($LASTEXITCODE -eq 0){& $p $r/run_prior_quality.py --exp_id w4_steps_smoke --reference_id w4_ref_smoke --shapes A --seeds 0 --methods dit630 --solvers adam --pools 4,64 --steps 4,8 --budgets 0,5 --smoke}
```

[Stabilitätsprüfung](runs/w4_stability_smoke/stability.csv) mit 16 getrennten Neustarts und [ODE- und Poolprüfung](runs/w4_steps_smoke/curves.csv) für vier Kombinationen. Die große Stabilitätsprüfung mit 3000 Schritten bleibt bis nach dem Review offen.
