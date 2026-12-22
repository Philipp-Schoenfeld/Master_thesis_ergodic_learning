# E1.1-S5 · Ergebnisprüfung #65 · 22.12.2026

**Nach Textkorrekturen für VAL freigegeben.** Codex prüft Lauf und Deutung von Claude Code in 2d6eef131. Das Auswertungsskript stammt von Codex. Deshalb zusätzlich direkte Nachrechnung aus beiden missions.csv ohne Projektstatistik.

## Reproduktion

Ab thesis_architecture mit der lokalen Python-Umgebung ausführen. Nur das Ausgabeziel wird umgeleitet. Die [Prüfkopie](f1_s5_check65.csv) war bytegleich mit runs/e1_1_s5_ak/analysis/f1_adaptive_s5.csv (SHA-256 2da813d7d097b34133736218182527ba749c40bb7742c52b2b944ec1e2591fb8).

    import runpy
    from research_2026_12 import analyze_e1_stats as base
    write = base.write_csv
    out = base.RUNS_ROOT.parent / "reviews/f1_s5_check65_repeat.csv"
    assert not out.exists()
    base.write_csv = lambda path, rows: write(out, rows)
    runpy.run_module("research_2026_12.analyze_e1_s5", run_name="__main__")

Konfiguration, Code und dit630-Checkpoint stimmen überein. Alle 100 neuen Missionen erreichen D ≥ 60 ohne Konkurrenzflag. test_e1_s5.py bestanden.

## Gegenrechnung und Befunde

- Paarung nach Form und Seed, bei fehlender Erholung Distanz 60. Mittel der Differenzen pro Dichte mit A und greek_upper_0 gemeinsam, 24 Einheiten. 10 000 Bootstrap-Ziehungen mit Seed 0. Die drei Mediane, Intervalle und Siegquoten stimmen. Direktes Mitteln aller Paare statt zweistufiger Mittelung ergibt für Seeds 0–2 p = 0,11896 gegenüber 0,11898 im Archiv. Die Rundung in §2a bleibt gleich.
- Zweiseitiger Wilcoxon ohne Nulldifferenzen und Holm über zehn Tests direkt nachgerechnet. Nur AK dit630+A25 gegen lawn umfasst 125 Paare, neun Tests je 75. Für S5 p = 0,1352501, korrigiert 0,765625. Nur die beiden Vergleiche mit igreedy bleiben signifikant. Seeds 3–4 allein bleiben deskriptiv.
- Je 125 Missionen ergeben für dit630+A25 und lawn Erholungsanteile 0,728 und 0,640, Mittel 46,08 und 47,544, medianes H(30) 0,19927 und 0,19777 sowie H(60) 0,14393 und 0,15124.
- Korrigiert wurden die symmetrische Intervallangabe und die Zuschreibung an Zufallsrauschen. Halb gewertete Gleichstände und die adaptive Auswahl sind jetzt ausgewiesen. Keine zweite Eskalation nach §6.3 und kein Äquivalenzschluss. Keine offenen blockierenden Befunde.
