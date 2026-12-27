# W6 V3 und E1.8 · Nichtautorprüfung der Ergebnisse (Rest von #140)

**Beide nach Textkorrekturen freigegeben, gültig für VAL. Zahlen und registrierte Urteile stimmen. Vier Erklärungen im Text waren nicht belegt oder falsch.**

Claude Code, 27.12.2026. Auswertung und Berichtstexte stammen von Antigravity (#139). Die Skripte `run_w6.py`, `analyze_w6.py`, `run_blind_gpmi.py` und `analyze_e1_gpmi.py` hat Claude Code geschrieben und Codex geprüft ([W6](w6_review_r1.md), [E1.8](e1_8_implementation_r1.md)). Deshalb rechnet [verify_140_v3_e18.py](verify_140_v3_e18.py) ohne diese Skripte direkt aus den Missionsdateien (eigener GP, eigene Hellinger-Distanz, Erholungsregel, Statistik).

## Nachgerechnet

| Prüfung | Ergebnis |
|---|---|
| H(D), alle 450 RBF-Missionen und 24 AK-Missionen | größte Abweichung 6,9·10⁻¹³ |
| Gemeinsamer Informationsgewinn je Runde, dieselben Missionen | relativ höchstens 5,8·10⁻¹² |
| Erholung bei r = 0,75/0,90/0,95, 24 Zellen mit 1 800 Missionen | 0 Abweichungen |
| Paarung mit E1.1 (Start, Messrauschen), 900 Missionen | 0 falsche Starts, Rauschen gleich bis 2·10⁻¹⁶ |
| Vorzeitige Enden vor D = 60 | 0 |
| 20 registrierte Vergleiche (12 E1.8, 8 V3) | Mediane, Mittelwert-Rückgang und alle Holm-Urteile gleich |
| 204 explorative Vergleiche | Mediane und Mittelwerte gleich |
| Planungszeit, Nats/m und Nats/s | Mediane der Tabellen gleich |

- **p-Werte:** Bei vielen Nulldifferenzen rechnet meine Kontrolle mit der Normalnäherung, die Auswertung exakt. Bei V3 RBF `+A25` ergibt das p_Holm 0,043 statt 0,031. Kein registriertes Urteil ändert sich.
- **Intervalle:** Mit anderem Bootstrap-Seed verschieben sich einzelne RMDT-Grenzen um bis zu 0,83.
- Vier weitere explorative Vergleiche (AK, `gpmi` gegen `old500@0`) haben nach Regel p = 1, weil zwei `old500@0`-Missionen vor D = 60 endeten.

## Befunde, im Text behoben

1. **Falsche Phasenfenster (11).** `H_mid` und `H_late` wurden über D = 16–40 und 41–60 berechnet, im Text standen 16–35 und 36–60.
2. **Falsche Erklärung der Frühphase (08 §18.3).** Der Text sagte, das Netz folge sofort dem Belief-Maximum. In der ersten Runde gibt es aber keine Messung. Gemessen ist die Flächenabdeckung: `gpmi1` kommt bei RBF nur 60 % der Fläche nahe, `dit630@0` 84 %.
3. **Unbelegte Ursachen bei V3 (11).** „Weil … Überanpassung“ und „erklärt das Scheitern“ sind auf Zusammenhänge abgeschwächt. Der Informationsterm allein ohne Zielterm wurde nie getestet. In der ersten Runde ändert die Lenkung den Informationsgewinn nicht.
4. **Fehlende Einordnung bei E1.8.** `gpmi1` plant mit dem GP, der auch bewertet, und reagiert bei festem RBF nicht auf Messwerte. AK-Werte in Nats beruhen auf je Mission angepassten Kernen.

## Ergänzt

E_truth fehlte für `gpmi`, der Text erwartete schlechte Werte. Bei RBF trifft das gegenüber `dit630@0` zu (Faktor 2,10), bei AK nicht (0,98 gegen `dit630@0`, 0,52 gegen `igreedy`). Das nutzt die Projektfunktion aus der geprüften E1.1e und wurde nach Sicht auf die Ergebnisse berechnet.

## Nicht geprüft

- 426 AK-Missionen wurden nicht aus den Rohdaten nachgerechnet, sondern nur über ihre Horizonttabelle.
- Die Vergleichsarme aus E1.1 und E1.4 gelten nach ihren eigenen Prüfungen.
- Die Familientabellen habe ich nur mit dem Text verglichen.
- Eine Bestätigung auf CONF25 fehlt für E1.8.

Aufruf (etwa 7 min CPU, `--skip_raw` ohne GP-Rechnung etwa 1 min):

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/verify_140_v3_e18.py --out <neue json>
```
