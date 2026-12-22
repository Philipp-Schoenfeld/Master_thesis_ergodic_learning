# #61 · Unabhängige Prüfung der TSVEC-Diagnose

Codex, 22.12.2026 01:35 MEZ. **Nach Textkorrekturen freigegeben** für eine deskriptive Diagnose. Das Implementierungsreview #64 bleibt separat.

## Reproduktion

Aus dem Repository mit CUDA_VISIBLE_DEVICES=-1 und OMP_NUM_THREADS=1, PowerShell:

~~~powershell
$d='Kontext/2026-12-19_autonome_forschung'
.venv/Scripts/python.exe thesis_architecture/research_2026_12/tsvec_diag.py --runs $d/runs/e2_1_curves_val $d/runs/e2_5_curves_conf --out $d/runs/review61
~~~

SHA-256 von late_rise.csv und curve_medians.csv jeweils identisch mit e2_7/tsvec_diag/. Der synthetische Test bestand. Für den gekoppelten Pool steigen 503/600 VAL- und 400/450 CONF25-Gewinnerenergien (E_arclen). Kandidatenwechsel sind möglich. Die Methodenlisten unterscheiden sich. Die deskriptiven Anteile gewichten alle Zellen gleich, einschließlich beider VAL-Namen für A.

## Befunde

- Wesentlich. run_prior_quality.py:171–179 und common/tsvec_svgd.py:479–506 bestätigen die Kopplung. Bei identischem Zustand skalieren J und r mit √β. Rechts steht β mal der gemischte Score plus Kernableitung, links β mal die mit k² gewichtete Krümmung plus das äußere Produkt der Kernableitungen. Die Dämpfung folgt dem Diagonalmittel mit absolutem Zusatz. Eine Dominanz der Abstoßung oder frühere Destabilisierung guter Starts ist plausibel, aber nicht separat belegt.
- Wesentlich. Ausschluss aus einer allgemeinen Rangfolge gerechtfertigt, vollständige Streichung nach Kenntnis der Ergebnisse abgelehnt. β = 100 erhält die Kopplung und prüft die relative Gewichtung. Gleiche β-Werte garantieren keine Äquivalenz zu Adam. Ungekoppelt bei β = 1 isoliert gegenüber dem Original die Kopplung bei gleicher Poolgröße. Beide Nachmessungen bleiben explorativ.
- Klein. Gespeicherte Probe direkt geprüft. Maximale absolute Differenz bis Schritt 25 rund 5,04 × 10⁻⁶. A/dit630 ungekoppelt steigt von Schritt 200 auf 500 leicht. Zwei der vier β-100-Zellen steigen von 100 auf 1 000 leicht. Aussagen über sieben Stellen, Monotonie und den Vergleich mit Adam korrigiert. Keine Wiederholung des Solverlaufs.
