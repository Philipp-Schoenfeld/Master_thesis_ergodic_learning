# Unabhängiges Implementierungsreview E1.8-CONF (`gpmi1` auf CONF25)

- **Prüfer:** Claude Code. Autor von Regel, Auswertung und Kette ist Antigravity (Commit `cea7eaac0`). Der Läufer `run_blind_gpmi.py` und `analyze_e1_gpmi.py` stammen von Claude Code und wurden früher von Codex geprüft ([e1_8_implementation_r1.md](e1_8_implementation_r1.md)).
- **Datum:** 27.12.2026, vor der ersten CONF25-Mission von `gpmi1`.
- **Urteil:** nach einer kleinen Korrektur **freigegeben**.

## Geprüft

| Punkt | Ergebnis |
|---|---|
| Regel (decisions.md 27.12. 05:12) | deckt #150 ab: Richtung nur aus dem VAL-Median, zwei Familien zu je 6 Tests, Holm über die volle Familie, konservatives `p = 1` bei verkürzten Fenstern |
| Paarung mit E1.6 | alle Code-Prüfsummen aus dem E1.6-Manifest stimmen mit dem heutigen Code überein, die Auswertung bricht bei Abweichung ab |
| Auswertung im Ersatzlauf | `igreedy` aus E1.6 als `gpmi1` ausgegeben, gesamte Kommandozeile durchlaufen: gegen `igreedy` genau null, alle 12 Mediane und einseitigen p-Werte unabhängig nachgerechnet, Abweichung höchstens 4,2e-13 |
| `E_truth(60)` | Faktor `igreedy` zu `dit630@0` bei RBF 2,3098, unabhängig aus der geprüften E1.6-Tabelle identisch |
| Statusregel | gleich wie in `analyze_e1_truth_conf.py` |
| Kette | Trockenlauf bestanden. Erkennt alle W8-Befehle einschließlich der Referenzauswertung. Die Freigabe der GPU läuft auch bei `exit` innerhalb des `try`-Blocks |

## Befund

- **m1, behoben:** Der Schutz für verkürzte Missionen galt nur für `H_mean` und `H_60`, nicht für `H_late`. In E1.8 auf VAL gilt er für jedes Fenster. Betroffen war nur eine explorative Zeile (AK, `old500@0`). Der Schutz richtet sich jetzt nach dem Fensterende, ein Test sichert das ab. Die registrierten Familien ändern sich nicht.

## Grenzen der Aussage

- Bei AK waren auf VAL nur die beiden RMDT90-Vergleiche mit den Netzen signifikant. Die übrigen vier AK-Positionen können höchstens `conf_only` werden.
- Bei AK gegen `dit630@0` liegt der VAL-Median von `H_mean` mit −0,0003 praktisch bei null. Die Testrichtung ist dort formal, nicht inhaltlich begründet.

## Reproduktion

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'; $env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider thesis_architecture/research_2026_12/tests/test_e1_gpmi_conf.py thesis_architecture/research_2026_12/tests/test_gpmi.py   # 16 bestanden
.venv/Scripts/python.exe Kontext/2026-12-19_autonome_forschung/reviews/e1_8_conf_r1_probe.py
```