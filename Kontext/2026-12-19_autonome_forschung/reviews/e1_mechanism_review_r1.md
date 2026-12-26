# RQ1-Mechanismus und räumliche Zerlegung (08 §16 und §17) · Nichtautorprüfung #136

**Nach Korrekturen explorativ freigegeben, als Beschreibung ohne Ursachenaussage.**

Claude Code, 26.12.2026. Autor der Auswertung: Antigravity. Claude Code hat weder Auswertung noch Ausgangstext geschrieben. Keine neuen Missionen oder GPU-Läufe. Die Tabellen wurden mit [repro_136.py](repro_136.py) neu erzeugt (`runs/review136_claude/`) und die Berichtswerte mit [check_136_claims.py](check_136_claims.py) sowie Einzelabfragen der CSVs verglichen. Geprüft sind die unten genannten Werte, nicht jede Zahl im Text.

- **§16.** Die vier Tabellenzeilen zu `dit630` stimmen. In den `old500`-Zeilen für CONF25 wichen Werte vom CSV ab (RBF: Wiederbesuch −4,45 statt −4,27, Neuabdeckung 0,039 statt 0,046, Informationsgewinn 0,763 statt 0,829, p = 1,2·10⁻⁵ statt 6,0·10⁻⁸, AK: Neuabdeckung 0,046 statt 0,052). Sie sind korrigiert.
- **Phase.** Der Bericht mittelte über alle Runden. In den Runden 9–12 kehrt sich die Neuabdeckung je Meter bei `dit630` in allen vier Zellen um, der Hellinger-Rückgang ist in drei von vier nicht unterscheidbar. Das ist ergänzt.
- **§17.** Zerlegung und geprüfte Kontraste stimmen. p = 0,33 und 0,53 beim Längenskalenverhältnis belegen keine Gleichheit. „Kausal abzuschließen“, „rein auf“ und „widerlegt“ sind ersetzt.
- H²_bg ist ein Summand von H². Die hohe Korrelation der beiden ist teilweise rechnerisch bedingt.
- Die Kennzahlen zu den Akquisitionsfunktionen habe ich nur über die Reproduktion geprüft, nicht einzeln mit dem Text verglichen. Nachgeholt mit Korrekturen in [#141](leftovers_141_r1.md).
