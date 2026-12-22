# E1.6 · Bestätigung der Rundenbefunde aus E1.1f · Review #112

23.12.2026 · Codex als Nichtautor · **Implementierung nach Korrekturen freigegeben.** Claude Code hat die Regel und die Auswertung in `b28617eb2` und `eda049195` festgelegt. Bei Abschluss der Prüfung existierte noch kein Hauptlauf `runs/e1_6_conf`. Die Freigabe betrifft die sekundäre Auswertung in #110. Die Ergebnisprüfung folgt nach dem Lauf.

## Befunde

- **Wesentlich, behoben.** In `analyze_e1_info_conf.py` prüfte `read_tables` die Eingabe-Hashes, aber keine Werte der VAL-Kontraste. Eine ausgetauschte CSV hätte die Richtung oder die Unterscheidung zwischen „bestätigt“ und „nur CONF25“ ändern können. Auf CONF25 prüfte die gemeinsame Routine nur Median und unbereinigten Test. Der Aufruf prüft jetzt auch Formsatz, Skript-Hash, Missionszahl und 10 000 Bootstrap-Ziehungen. `verify_contrasts` berechnet die ursprünglichen zweiseitigen Familien aus den Missionen erneut. Endpunkt, Positionen, Nenner, Familiengröße, Median, Intervall, p und Holm-p müssen übereinstimmen. Das gilt auch für die sechs nur auf VAL vorhandenen Vergleiche mit unet630@0.
- **Klein, behoben.** Ein exakter Gleichstand bei mittleren Rundenzahlen oder Anteilen konnte durch die Reihenfolge der Gleitkommaaddition als strikter Vorsprung erscheinen. Die diskreten Mittel werden für diese Rangvergleiche auf zwölf Nachkommastellen gerundet. Der kleinste mögliche positive Abstand ist auf VAL 1/144, auf CONF25 1/75. Bei Gleichstand gibt es keinen strikten Sieger.
- **Auslegung für den Bericht.** Bei der Belief-Änderung bedeutet das gespeicherte Kriterium lediglich, dass die untere Grenze des 95-%-Intervalls höchstens null ist. Ein positiver Zusammenhang ist damit nicht gesichert. Eine Abwesenheit des Zusammenhangs folgt daraus nicht. Für Varianz und Gesamtgewinn muss die untere Grenze positiv sein. Das Vorzeichen des Punktschätzers allein reicht nicht. Keine Änderung der Kriterien oder der 13 Kennungen.

## Gegenprüfung

1. R1 umfasst fünf Vergleiche pro Kernel, R2 zwei rohe Netze gegen je drei Baselines pro Kernel. Die Richtung stammt ausschließlich aus dem geprüften VAL-Median. Für die VAL-Signifikanz bleibt die zweiseitige Holm-Korrektur über zehn bzw. 18 Vergleiche erhalten. Auf CONF25 gelten zehn bzw. zwölf einseitige Tests. Sechs R1- und zwei R2-Mediane sind auf VAL null. Diese Positionen bleiben mit p = 1 im Nenner. Sie erlauben keine Bestätigung und keinen Widerspruch.
2. Der neue Test verwendet die geprüften VAL-Richtungen und 1 200 synthetische CONF25-Missionen. Die vorzeichenbehafteten Ränge aus ganzzahligen Summen über drei Seeds stimmen mit dem Test auf gerundeten Mitteln je Form überein. Die separat berechnete Holm-Korrektur stimmt an allen 22 Positionen. `confirmed` verlangt zusätzlich zur Zurückweisung auf CONF25 ein signifikantes VAL-Ergebnis. `conf_only` bezeichnet die alleinige Zurückweisung auf CONF25. `contradicted` bleibt ein Warnhinweis bei entgegengesetztem Median und unbereinigtem zweiseitigem p < 0,05. Sonst gilt `not_confirmed`. Bei weniger als zwölf Runden greift die Abbruchregel aus #110.
3. Für die acht gemeinsamen Verfahren wurden 1 200 VAL-Verläufe separat geprüft. Aus den ersten zwölf Hellinger-Werten und den beiden Referenzwerten wurde die letzte Schwellenverletzung bestimmt. Für die sechs Rangintervalle wurden die gespeicherten Standardabweichungen quadriert und summiert, die Belief-Änderungen aus `rounds_info.csv` addiert und der geprüfte Gesamtgewinn unter dem Kernel der zwölften Runde aus `mission_recovery.csv` übernommen. Nach Seed-Mittel und Zusammenfassung von A und greek_upper_0 wurden die acht Verfahren pro Dichte mit Spearman verglichen. Alle sechs Intervalle und alle 13 Entscheidungen stimmen. Zwölf Aussagen treffen auf VAL zu. Für den Gesamtgewinn mit AK beträgt die Korrelation +0,13 [−0,21 bis +0,38].
4. Der vollständige VAL-Durchlauf bestand die Kontrolle aller 28 Ausgangskontraste. `statements.csv` und `agreement_shared.csv` sind bytegleich mit [den eingefrorenen Tabellen](../e1_1f_conf_rule/). Die zweite Panelhälfte wurde ausschließlich mit synthetischen Daten geprüft.

## Reproduktion

In PowerShell ab Projektwurzel für beide Ausgaben neue Verzeichnisse wählen. Der erste Testversuch scheiterte beim Anlegen eines temporären Verzeichnisses im Windows-Profil. Mit projektlokalem Verzeichnis bestanden alle 28 Tests. Der VAL-Lauf endete mit Exitcode 0.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.venv/Scripts/python.exe -m pytest -p no:cacheprovider -q thesis_architecture/research_2026_12/tests/test_e1_info_conf.py thesis_architecture/research_2026_12/tests/test_directional.py thesis_architecture/research_2026_12/tests/test_e1_info.py --basetemp=Kontext/2026-12-19_autonome_forschung/runs/pytest112_final
.venv/Scripts/python.exe thesis_architecture/research_2026_12/analyze_e1_info_conf.py --val_only --out Kontext/2026-12-19_autonome_forschung/runs/review112_val
```
