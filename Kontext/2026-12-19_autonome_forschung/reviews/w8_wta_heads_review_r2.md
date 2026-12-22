# GF4 · unabhängige Prüfung #67 vom 22.12.2026

**Freigegeben für das Achsen-Screening.** Codex prüfte Claude Codes Änderung 1ea405f20 gegen G1–G3 aus Review #48. Keine offenen Befunde zu #52.

**G1.** BB0, BB3–6 und BB8 verwenden `final_layer.linear`, BB1 nach der Permutation auf (B,L,D) die letzte Schicht von `flow_head.net`, BB2 `head`. Je Token gehören zwei aufeinanderfolgende Ausgänge zu einem Kopf. BB7 verwendet 50 Ausgänge je Kopf in `out_proj`. Beide Wege liefern (B,16,25,2). Die normale Rückgabe bleibt Kopf 0. Training und Sampling lesen alle Köpfe unmittelbar nach dem Aufruf aus und leeren den Speicher. Die Verlustfunktion gewichtet den besten Fehler mit 95 % und das Mittel mit 5 %, jeweils ohne Startpunkt.

Die Initialisierung mit Standardabweichung 0,02 und Bias null ist für die direkte Endpunktvorhersage plausibel. Nullgewichte würden beim ersten Minimum systematisch Kopf 0 bevorzugen. Der Rangtest nach Gewichtsperturbation auf BB3 und BB7 belegt zusätzliche Kapazität. Ob trainierte Köpfe unterschiedliche Modi nutzen, bleibt empirisch offen.

**G2.** Bei explizitem Generator bestimmt randperm die Reihenfolge. Stage A nutzt die Rangfolge der ersten 16 Gaußwerte aus dem ersten unveränderten x0-Sample. Der erste Kopf des Pools stimmt damit bei gleicher Quelle mit N=1 überein. Fehlende Starts werden abgewiesen.

**G3.** Die Schutzprüfungen schließen Shortcut mit anderem Encoder sowie dichte Encoder und TR2 mit Nicht-CFM aus. Diese Freigabe umfasst keine TR1-Prüfung.

**Nachweis.** Neuer Test `test_paired_head_layout` kodiert jeden Ausgang durch seinen Bias und prüft alle neun Backbones mit 256 Partikeln, Startprojektion, x0-Reihenfolge und geleertem Cache. Ab thesis_architecture mit CUDA_VISIBLE_DEVICES=-1, OMP_NUM_THREADS=1 und MKL_NUM_THREADS=1 bestanden 20 Tests in 11,46 s. Eine Dash-Warnung zur pytest-API.

`../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider research_2026_12/tests/test_w8_wta.py research_2026_12/tests/test_w8_system.py`
