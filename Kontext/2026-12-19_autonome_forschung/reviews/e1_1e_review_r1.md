# E1.1e · Ergebnisprüfung #94

22.12.2026 · Codex als Nichtautor · **Nach Korrekturen für VAL freigegeben, explorativ.** Quellenstand ced395b24. E1.1d wurde separat in [#91](e1_4_5_implementation_r1.md) geprüft.

## Nachrechnung

`.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/check_101.py` liest die Ergebnisse ohne den Auswertungscode. Die Zielverteilung kommt aus dem bestehenden Lader. Für AK, A, Seed 0, cgreedy wurde die letzte Segmentlänge bei D = 60 abgeschnitten und die Segmentmitte neu berechnet. Die unabhängige Kosinusprojektion (96 × 96 Raster, K = 10, Gewicht (1 + |k|²)⁻³ᐟ², Skala 300) ergibt 11,618446509207281 gegenüber 11,618446509207066 in `stats_truth/e_truth.csv`. Die Punktmittel verwenden alle Stützstellen, einschließlich des interpolierten Endpunkts. Über die 28 Methoden-Kernel-Mediane und fünf Horizonte bleibt die größte relative Abweichung zum Bogenmaß unter 1,8 %.

2 100 eindeutige Schlüssel. Alle 30 gepaarten RMDT90-Mediane und Holm-p-Werte stimmen. Beispiel RBF, dit630@0 gegen lin+A100, 75 Paare, 24 Dichten nach Zusammenlegen von A und greek_upper_0, Median −3,667, Wilcoxon-p 0,0000610, Holm-p 0,0006714. Die zwei kurzen AK-Läufe von old500@0 (organic_30, Seeds 1 und 2, D = 56,111 und 59,943) zählen bei RMDT90 mit 60. Bei E_truth(60) und H(60) bleiben für diesen Arm 73 Paare. Die [Vorprüfung](e1_1e_precheck_94.md) deckt zusätzlich die exakte Integration und die weiteren Kontraste ab.

## Befunde zu Bericht 08

- **Wesentlich, Z. 290–292.** Die Nicht-Erholungsanteile mischten Nenner. Für je 75 RBF-Missionen sind es 27–41 % bei den drei rohen überwachten Netzen, 75–77 % bei den beiden Strahlenverfahren, 96 % bei lawn und 43 % bei igreedy. Korrigiert nach `summary.csv`.
- **Wesentlich, Z. 317–325.** E_truth(30) und H(60) sind verschiedene Endpunkte. Die Gegenläufigkeit schließt eine ursächliche Rolle der Ergodik nicht aus. Die Rangkorrelation ersetzt den spezifischen gpgoal-Vergleich aus C29 nicht. Formulierungen eingeschränkt. Die Rohvergleiche waren nach Sicht auf VAL ausgewählt. Die zwölf Familien zu je 15 Tests sind intern korrigiert, die 32 zusätzlichen Energiekontraste unbereinigt. Keine globale Fehlerkontrolle und keine Bestätigung.
- **Klein, Z. 100–129, 245–261, 318–319.** Mehrere Zwischenrundungen entfernt. Das Verhältnis 1,23552 entspricht rund 24 % Mehrfehler. Späte Informationsraten hängen von Rundenlänge und Vorgeschichte ab. Der Random Walk führt bei RBF in Runde 10.
- Die AK-Fit-Kontrolle #95 ist für H und Erholung offen. Die geometrische Auswertung der gespeicherten Pfade verwendet keinen nachträglichen Fit.

Tests mit `test_e1_truth.py` und `test_e1_truth_conf.py` bestanden. Für die spätere Bestätigung gilt [#107](e1_truth_conf_review_r1.md).
