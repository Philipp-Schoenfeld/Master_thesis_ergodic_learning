# E2.1-T und E1.6 · unabhängiges Implementierungsreview #68

Codex prüfte am 22.12.2026 Claude Codes Commit `4d6e6b029` vor Beginn beider Messreihen. **Nach Korrekturen freigegeben.** Kein offener blockierender Befund. Die Ergebnisse von #60 und #69 brauchen noch ihr eigenes Review.

## E2.1-T

**Wesentlich, behoben.** Die bisherige Paarprüfung verglich nur die Bogenlängenenergie des S1-Siegers. Bei einem gekoppelten Schwarm kann jeder andere Start den Sieger verändern. Für die registrierten Läufe liest die Analyse nun alle 16 × 25 × 2 Kontrollpunktkoordinaten pro Zelle aus den lokalen JSON-Dateien. Sie prüft Reihenfolge und Werte bis auf 10⁻⁶ absolut sowie weiterhin die Siegerenergie bis auf 10⁻³ relativ. Die Maxima je Panel und Einstellung stehen in `e21t_arms.json`. Die Zell-JSONs müssen dafür lokal vorliegen.

**Wesentlich, behoben.** Ein vollständiger Laufstatus allein deckte Lücken in der CSV oder in beiden Vergleichsarmen nicht ab. Die Prüfung umfasst jetzt die drei Seeds, Starts, Methoden, 25 Ziele je Panel, S1 und alle ausgewerteten S3-Budgets einschließlich Adam, endliche Energien und Logquotienten. Die Manifeste müssen zur Einstellung und innerhalb des Panels zu denselben Ziel-, Checkpoint- und Referenzhashes passen. Doppelte und unzulässige VAL-Referenzen werden abgewiesen.

**Auswahl und Lesart.** Wie in `analyze_e27.freeze` gilt bei 100 Schritten zuerst die über Dichten gemittelte Ausfallquote, dann der Median der Dichtemediane von E_arclen/R*, dann der Name. Die Reihenfolge der Aggregation entspricht jetzt auch bei umsortierten CSVs der Originalfunktion. A und greek_upper_0 bilden eine Dichte. Die Neuauswahl nutzt nur VAL, beschränkt konventionelle Starts auf ray und tsp_fill und dokumentiert zusätzlich den besten aller vier Starts. Die vier Netzarme sind auf beiden Panels vorhanden.

Der Vergleich mit Adam verwendet dessen gleichnamigen Arm aus dem Ursprungslauf mit β = 100. Der Faktor ist TSVEC/Adam beim gleichen Budget. Unter 1 bedeutet geringeren Restfehler für TSVEC. Die generischen Spalten `net_*` der Einstellungstabelle bezeichnen dabei die untersuchte TSVEC-Einstellung, auch für konventionelle Starts. Die Aussage zum Netzstart verlangt für dieselbe Metrik und dasselbe Budget auf beiden Panels ein vollständig unter 1 liegendes Intervall für dit630/tsp_fill bei β = 100. Ein Nachteil verlangt beide Intervalle über 1. Sonst bleibt der Unterschied unbestätigt. S1, Neuauswahl, Entkopplung und Anstieg von 100 auf 1000 separat ausweisen. Alle diese Vergleiche sind explorativ.

## E1.6

**Behoben.** Bei zwei signifikanten Tests mit jeweils Median null konnte `significant_in_both` trotz `direction=none` wahr sein. Jetzt sind zwei gleiche, von null verschiedene Vorzeichen nötig. Auf VAL sind vier RBF-Mediane und ein AK-Median null. Ein CONF25-Median im VAL-Intervall ist ein eigenes beschreibendes Kriterium. Die Prüfung verlangt nun die zehn verschiedenen F1-Schlüssel beider Panels, je 75 Paare, 24 bzw. 25 Dichten und zur Analyse passende Missionsdaten. Alle 1.200 CONF25-Zellen werden gegen die 25 Namen im Manifest geprüft.

Die registrierte Familie F1-raw vom 21.12. um 08:57 verwendet roh minus A25. Die Differenzen der drei gepaarten Seeds werden je Form gemittelt. Der einseitige Wilcoxon-Test prüft die Richtung kleiner null, verwirft Nulldifferenzen und setzt bei durchgehendem Gleichstand p = 1. Holm umfasst ausschließlich die vier Netz-Kernel-Kombinationen. Die Ausgabe benennt die zweiseitige Teststatistik ausdrücklich und zeigt die Anzahl der von null verschiedenen Differenzen. Fehlende anhaltende Erholung und vorzeitiges Missionsende tragen D = 60 bei. K1 und K2 bleiben sekundär.

## Ketten und Nachweise

- Die vier Aufrufe in `runs/logs/e2_1t_chain.ps1` entsprechen dem Eintrag vom 22.12. um 01:45. Zuerst β = 100 gekoppelt, dann β = 1 entkoppelt, jeweils 600 VAL- und 450 CONF25-Zellen mit den passenden R*-Läufen. Die E1.6-Kette berechnet zuerst H_ref. M1c plus zwei Roharme ergibt acht Methoden. Die fachlichen Parameter der CONF25-Smoke-Konfiguration stimmen mit dem E1.1-Manifest überein. Im Smoke unterscheiden sich Gerät und Formensatz, zusätzlich sind die Zielhashes hinterlegt. In der Kette ist die Gerätewahl automatisch. Beide Ketten warten auf ihren Vorgänger und prüfen die laufenden Forschungsprozesse. Keine Kette gestartet oder verändert.
- `.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/runs/logs/check_e21t_analysis.py` reproduzierte alle VAL-Ränge und 16 TSVEC-Faktoren einschließlich Intervallgrenzen. Alle 1.050 ursprünglichen Pool-16-Zellen ließen sich den Kontrollpunkten zuordnen. In allen vier verfügbaren β-100-Smoke-Zellen war die maximale Kontrollpunktabweichung null. Ein künstlich um 0,001 geänderter Kontrollpunkt von Kandidat 16 löste den Abbruch aus.
- Ein synthetischer Durchlauf mit 1.200 Missionen einschließlich administrativer Zensierung durchlief den CSV-Pfad gegen die echte VAL-Tabelle. Alle vier Mediane, einseitigen p-Werte und Holm-Werte stimmten mit einer getrennten Berechnung über 25 × 3 Matrizen überein. Zwei Nullmediane trotz gesetzter Signifikanz sowie doppelte F1-Schlüssel wurden zusätzlich geprüft. Die synthetischen Ausgaben unter `runs/review68_synthetic_31f15246` gehören zu keinem Ergebnis.
- Aus `thesis_architecture` mit deaktiviertem CUDA und einem CPU-Thread bestanden alle sieben Tests in 282,48 s. Das Windows-Standardverzeichnis für pytest war gesperrt. Der erfolgreiche Aufruf nutzte ein neues, zuvor nicht vorhandenes Verzeichnis. Bei Wiederholung einen frischen Namen wählen, da pytest ein bestehendes Basisverzeichnis leert. In den 420 synthetischen Einstellungszeilen wurden zusätzlich alle Faktoren für dit630 bei β = 100 relativ zu Adam und TSVEC bei β = 1 rechnerisch bestätigt.

```powershell
$tmp = "../Kontext/2026-12-19_autonome_forschung/runs/pytest_tmp_68_" + [guid]::NewGuid().ToString("N")
if (Test-Path -LiteralPath $tmp) { throw 'Temporary directory exists' }
../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -p no:dash --basetemp=$tmp --tb=short research_2026_12/tests/test_e21t.py research_2026_12/tests/test_e1_conf.py
```
