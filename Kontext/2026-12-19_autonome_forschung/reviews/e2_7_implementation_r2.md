# E2.7 – unabhängige Prüfung #42, Codex, 20.12.2026

**Urteil für e5e42245 nach Korrekturen freigegeben.** Das betrifft den Runner und die Diagnose für #25, keine Ergebnisfreigabe. Geprüft gegen #40, #41 und Punkte 3–4 des Protokolls.

- Der feste Seed steuert den Start und die Referenz. Planner und Jitter behalten den jeweiligen Versuchsseed. Die Konfiguration enthält den festen Seed, reguläre Zellen behalten ihre Schlüssel. Ohne Hindernisse speichert S1 die projizierten Kontrollpunkte, mit Hindernissen den Rückfit vor der Reparatur und S2 die reparierten Punkte. Die Diagnose prüft die gerenderte S1-Siegerbahn und verwendet für Ruck und Übergänge den späteren Siegerindex. Die Modusprüfung nutzt 512 Splinepunkte und den Segmentabstand.
- I1 und I2 bestätigt. Das Zeitlimit enthält 10 % Spielraum. Bei über 10 % überschreitenden Baselinezeiten bleibt der Vergleich deskriptiv. Fehlende Messungen sind keine Misserfolge. Stagnation berücksichtigt das bisherige Minimum und trennt ungültige Werte bei 200 und Nullbasis. Nur vollständige Läufe mit Endpunkt 1000 bzw. Sun 600 für den Bericht verwenden, da die Diagnose den letzten vorhandenen Prüfpunkt nimmt.
- **Blockierend behoben.** Bei einer analytischen Form als erster Zeile fehlten die späteren GMM-Spalten im CSV-Schema und in der Zusammenfassung. Jetzt haben alle Formen dieselben Felder. Ohne Komponenten bleibt die Rate undefiniert. Der Test vergleicht die Spalten mit und ohne Mischparameter. Doppelte Referenzen werden abgewiesen. Die Zulässigkeit bei 100 und am Ende bleibt auch ohne Referenz auswertbar.
- **Wesentlich behoben.** Die Sun-Prüfung verglich bisher nur Vorzeichen. Sie verlangt jetzt auch dasselbe Signifikanzurteil bei 5 % (primär Holm, sekundär nominal). Die sechs F2d-Tests bleiben unverändert. Ein synthetischer Fall mit gleicher Richtung und nur einer informativen Dichte prüft den Unterschied. Übereinstimmung allein belegt keinen Vorteil.
- **Diagnosegrenze.** Aufruf von `gmm_parameters` und Zählung der von `missed_modes` gelieferten Indizes je Form, unabhängig von der Testbahn. Keine der sechs GMM-Dichten je Satz enthält eine isolierte Komponente. Unter den Schriftzeichen hat nur VAL cjk_10 zwei, CONF25 keines. Schriftzeichen separat ausweisen. Die Trennung wird je Kombination aus Mittelpunkten und Kovarianzen zwischengespeichert, da sie sich zwischen Bahnen nicht ändert. Distanz, Treffer und Gewichtsprüfung bleiben bahnbezogen.

Lokale Prüfung mit ausgeblendeter GPU und einem CPU-Thread, 28 Tests bestanden (`test_e27.py`, `test_prior_quality.py`, frischer pytest-Basispfad wegen fehlendem Zugriff auf den Standardpfad). CPU-Lauf 6/6 Zellen mit drei verschiedenen Pool-Hashes je Form und Startseed 0, anschließend Diagnose ohne Fehler. Beide Smoke-Formen haben Mischparameter. Der Fall ohne Mischparameter ist synthetisch geprüft.

```powershell
$r = 'thesis_architecture/research_2026_12'
$d = 'Kontext/2026-12-19_autonome_forschung/runs'
.venv/Scripts/python.exe $r/run_prior_quality.py --exp_id e27_r2_mixed_cpu --device cpu --shapes A,rand_gmm_20 --seeds 0,1,2 --fixed_start_seed 0 --methods lawn --solvers adam --pools 16 --budgets 0,100,200,1000 --reference_id e2_0_ref3000_val --max_minutes 4
.venv/Scripts/python.exe $r/analyze_e27.py diagnose $d/e2_0_ref3000_val/best_known.csv $d/e27_r2_mixed_cpu/cells $d/e27_r2_mixed_cpu/diag
```
