# Ergebnisreview E2.7 (#56), Runde 1

Datum: 22.12.2026, 00:45–01:30 MEZ. Prüfer: Claude Code.
Gegenstand: `09_e2_7.md`, `e2_7/{val,val_fixed,conf}_paired.csv`, `e2_7/{val,conf}_residual.csv`,
`e2_7/conf_confirm.json`, `research_2026_12/{analyze_e27,e27_pairs,e27_residual}.py`.

## Rolle und Unabhängigkeit

- **VAL-Teil** (Auswahl, Ausfalltabelle, Stagnation, Streuung, Ruck; `analyze_e27.py` Kern, `e27_pairs.py`):
  von Codex geschrieben, hier von einem anderen Modellagenten geprüft. **Unabhängiges Urteil.**
- **CONF25-Teil und `e27_residual.py`**: von Claude Code geschrieben (Sitzung 81). Für diesen Teil ist das
  hier nur eine **Mitautorprüfung**. Die Reproduktion ist objektiv (bitgleich), die Deutung braucht noch
  einen Nichtautor (neue Teilaufgabe für Codex, falls Antigravity nicht verfügbar ist). Bis dahin bleibt der
  CONF25-Teil „Zahlen reproduziert, Deutung pending review“.

## Reproduktion (alle bitgleich)

Neue Ausgaben unter `runs/e27r_review/` (Eingaben dorthin kopiert, weil `e27_pairs` in sein Eingabeverzeichnis schreibt):

| Artefakt | Befehl (aus `thesis_architecture`) | Abweichung |
|---|---|---|
| `val_paired.csv`, `val_fixed_paired.csv`, `conf_paired.csv` | `python -m research_2026_12.e27_pairs <kopie> {val,val_fixed,conf}` | 0 Zeilen |
| `val_residual.csv`, `conf_residual.csv` | `python -m research_2026_12.e27_residual <curves.csv> val_freeze.json <neu>.csv` | 0 Zeilen |
| `conf_confirm.json` (F2d primär + sekundär) | `python research_2026_12/analyze_e27.py runs/e2_0_ref3000_conf/best_known.csv runs/e2_5_curves_conf/curves.csv e2_7/conf_timing_merged.csv <neu>.json --frozen e2_7/val_freeze.json` | 0 Zeilen in allen 15 Kontrasten |

SHA-256 der Eingaben in `conf_confirm.json` passen zu den verwendeten Dateien. Tests:
`test_e27` 11, `test_e27_pairs` 2, `test_e27_residual` 2 bestanden (CPU, je Datei getrennt).

## Geprüfte Punkte

1. **F2d-Tabelle gegen `conf_confirm.json`**: alle sechs Zeilen stimmen (Zählungen, Risiken, Schätzer,
   KI, p, Holm-p). Holm über genau sechs Kontraste (`contrasts()`), Sekundärkontraste außerhalb. Richtig.
2. **Zusammenlegung A/greek_upper_0**: `e27_pairs.summarize` und `e27_residual.compare` mitteln je Dichte
   (`density()`), VAL hat 24 Einheiten, CONF25 25. `paired_contrast` gruppiert nach Formnamen, wird aber nur
   für CONF25 verwendet (keine Duplikate). In `e27_residual` liegen die Schlüssel bei (Dichte, Form, Seed),
   die Mittelung erfolgt über sechs Replikate für A. Richtig. Das Vorzeichen bei
   `paired_unit_differences(b, a)` ist Netz minus Baseline (stats.py:44). Richtig.
3. **VAL-Tabellen und Aufzählung** (Ausfälle, Stagnation, Streuung mit und ohne festen Start, Ruck): alle
   Zahlen stimmen mit `val_paired.csv` und `val_fixed_paired.csv` überein.
4. **Explorative CONF25-Tabelle** (Endbudget, Ruck, Streuung, Stagnation): alle neun Zeilen stimmen.
5. **Sättigung**: richtig gedeutet. Die Mediane nach 100 Schritten liegen bei Adam bei 5,05 und 3,84 × R*,
   bei TSVEC bei 7,5 und 13,2, bei Sun bei 28,6 und 21,5. Die 2-×-R*-Schwelle ist nach 100 Schritten fast
   unerreichbar, weil R* aus 16 × 3 000 Adam-Iterationen stammt. „Nicht bestätigt“ ist das korrekte Urteil.
   Gleichwertigkeit lässt sich daraus nicht ableiten, der Bericht behauptet sie auch nicht.

## Befunde

| # | Schwere | Befund | Korrektur |
|---|---|---|---|
| M1 | major | Unter „Zielkonflikte“ hieß es, der Prior ohne Optimierung sei bei E_param „auf beiden Sätzen besser“ und das sei der „deutlichste Nutzen“. Auf CONF25: Faktor 0,75 mit KI [0,53, 1,28] und p = 0,11. Das gilt nur für dit630, old500 liegt bei 1,34. Das widersprach auch Lesart 4. | Text korrigiert: auf VAL deutlich, auf CONF25 nicht gesichert. Als deutlichster replizierter Nutzen gilt jetzt der Adam-Restfehler nach 25–100 Schritten. |
| M2 | major | Einleitung und Lesart 1 nannten den Adam-Vorteil nach 25–100 Schritten „robust über beide Formsätze“. Auf CONF25 bei E_arclen gilt aber Wilcoxon p = 0,055 bzw. 0,063. Signifikant ist er nur bei E_param (0,012 bzw. 0,001). | Beide Stellen nennen jetzt p je Metrik. |
| M3 | major | Platz 1 der Rangfolge („TSVEC + Netzstart schadet“) beruht auf einem Solver, dessen Restfehler von 100 auf 1 000 Schritte in beiden Armen wächst (CONF25: 7,5 → 45,8 × R*). Solange nicht klar ist, was TSVEC hier optimiert (#57), kann der Kontrast ein Artefakt der Konfiguration sein. | In Rangfolge und Einleitung als vorläufig markiert, mit Verweis auf #57. |
| m1 | minor | `fixed` war als „feste Seed-Kontrolle“ bezeichnet. Tatsächlich ist es die Frist mit festem Budget, je Arm vorab aus den VAL-Medianzeiten bestimmt (`analyze_e27.freeze` 239–241, `deadline_failure`). | Umbenannt und erklärt. Die Werte sind bei allen Solvern identisch mit der Frist. |
| m2 | minor | Rundungsfehler in der Restfehlertabelle: VAL S1 0,51 → 0,50 (0,5048), CONF25 S1 untere KI-Grenze 0,52 → 0,51 (0,5145), TSVEC 100 auf CONF25 1,61 → 1,60 (1,6048), E_param 1,56 → 1,55 (1,5550). | Korrigiert, ebenso Lesart 4. |
| m3 | minor | Nicht angegeben war, dass der Gewinner immer nach E_arclen gewählt wird (`run_prior_quality.choose`, Standard `metric="E_arclen"`). Die E_param-Spalte zeigt also E_param des E_arclen-Gewinners. | Satz unter der Restfehlertabelle ergänzt. |
| m4 | minor | Der Zielkonflikt „Adam: mehr Ruckverlust“ gilt nur bei konstanter Geschwindigkeit. In Parameterzeit kehrt er sich auf CONF25 um (+5,3 Pp, KI [0, 14,7]). | Unter der explorativen Tabelle und bei den Zielkonflikten ergänzt. |
| m5 | minor | Auf CONF25 enden zwei Sun-Bahnen von tsp_fill unzulässig, keine von old500. Das fehlte im Bericht (auf VAL war es eine von old500). | Ergänzt. |

Ohne Befund: Rettung und Regression sind nicht vertauscht (2·b + n), fehlende Paare werden nicht
stillschweigend gefüllt (Gültigkeitsprüfung in `e27_pairs.build`), Bootstrap und Seeds sind fest (0), die
Fristen beruhen auf gemessener Zeit, Einheiten gemäß P8.

## Urteil

- **VAL-Teil: freigegeben** (unabhängig). Zahlen bitgleich reproduziert, keine Rechenfehler.
- **CONF25-Teil und `e27_residual.py`: Zahlen bitgleich reproduziert, Deutung nach M1–M3 korrigiert.**
  Freigabe durch einen Nichtautor steht aus (neue Teilaufgabe, Codex oder Antigravity). Das Urteil „F2d nicht
  bestätigt“ ist rein mechanisch und durch die Reproduktion gedeckt. Es darf in den Abschlussbericht.
  Die Restfehler- und Rangfolgeaussagen bleiben bis zur Nichtautorprüfung „pending review“.
