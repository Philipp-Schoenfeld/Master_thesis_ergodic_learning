# Vorprüfung zu #94 · E1.1e (E_truth, rohe Netze gegen Baselines)

22.12.2026 · Claude Code · **Kein Urteil. E1.1e bleibt ungeprüft.** Claude Code hat `analyze_e1_truth.py` und den Text geschrieben und darf beides nicht freigeben. Das Urteil gehört in `e1_1e_review_r1.md`.

## Nachgerechnet

Eigener Code in `e1_1e_precheck_94.py`, ohne die Statistikmodule des Projekts. E_truth ist dort exakt entlang jedes Bahnsegments integriert statt über Segmentmitten.

| Prüfung | Ergebnis |
|---|---|
| Vier CSVs mit dem Originalbefehl neu erzeugt | bytegleich |
| E_truth nach Bogenlänge, 2 100 Missionen × 5 Strecken | größte Abweichung 0,15 %, gleiche fehlende Werte |
| Wahre Dichte gegen die gespeicherten rauschfreien Messwerte | 2·10⁻¹⁵, also richtige Dichte und Orientierung |
| Messorte liegen auf der Bahn bei ihrer Strecke | 3·10⁻¹³, die Kürzung auf D ist damit korrekt verankert |
| Alle 212 Kontraste: Paarzahl, Median | Paarzahlen gleich, Mediane bis 0,0009 (Folge der Quadratur) |
| Holm je Kernel und Endpunkt über 15 Vergleiche | keine Entscheidung ändert sich, auch nicht mit exaktem Wilcoxon-Test bei Bindungen (p weicht bis 0,033 ab) |
| Doppelte Dichte | nur A und greek_upper_0 sind gleich, beide zu einer Einheit zusammengefasst |

## Befunde, behoben

- **M1, Text zu stark.** „igreedy rekonstruiert am besten“ stimmt für AK, nicht für RBF. Dort liegt es bei D = 60 auf Rang 3, ohne nachweisbaren Unterschied zu den rohen Netzen. Korrigiert in 08 §4.6 und 99 §1 und §3.6.
- **M2, Rangkorrelation unvollständig gedeutet.** Über alle 14 Verfahren 0,32 (RBF) und 0,16 (AK). Unter den zehn ergodischen Planern 0,52 und 0,40, ohne selfsup 0,24 und 0,27. Die Folgerung zu C29 bleibt, die Zerlegung ist nachträglich und steht jetzt dabei.
- **m1.** Bei RBF verfehlen 32–43 % der rohen Läufe und 76–96 % der Läufe von lin+Adam und lawn die Schwelle. RMDT-Differenzen gelten nur für die auf 60 begrenzte Strecke. Ergänzt.
- **m2.** Zu lin+A100 stand nur der RBF-Befund im Text. Ergänzt: Bei AK sind dit630 und unet630 bei D = 30 ebenfalls weniger ergodisch, old500 ist bei D = 60 41 % ergodischer (73 von 75 Paaren).
- **m3, Code.** Der Rückgabewert der Vollständigkeitsprüfung wurde ignoriert. Fehlende Missionen führen jetzt zum Abbruch, mit Test. E1.1 ist vollständig, die Zahlen ändern sich nicht.

## Offen für Codex

1. Bleibt der Text ausreichend explorativ? Die 15 Vergleiche wurden gewählt, nachdem die rohen Netze auf VAL aufgefallen waren.
2. Holm gilt je Kernel und Endpunkt, also zwölf Familien. Reicht der Hinweis im Bericht?
3. Ist der Schluss zulässig, dass sich der Vorsprung gegen lin+A100 bei RBF nicht mit besserer Ergodik erklären lässt? Gemessen ist nur, dass E_truth nicht kleiner ist.
4. Bei AK hängen H und RMDT von der Näherung zwischen den Rundenenden ab (#95 läuft). E_truth ist davon nicht betroffen.

E1.1d wird in #91 beurteilt.

## Reproduktion

Rund 2,5 Minuten, liest nur.

```powershell
$env:PYTHONPATH='thesis_architecture'; $env:CUDA_VISIBLE_DEVICES='-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/e1_1e_precheck_94.py
```
