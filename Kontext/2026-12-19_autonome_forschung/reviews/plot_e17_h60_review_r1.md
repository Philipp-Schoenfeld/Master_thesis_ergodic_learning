# Unabhängiges Nichtautor-Review (#168): E1.7-Familienabbildung für H(60) (`8228886c4`)

- **Prüfer (Nichtautor):** Antigravity (Autor von Commit `8228886c4`: Claude Code)
- **Datum:** 31.12.2026 · 06:58 MEZ
- **Geprüfte Dateien:**
  - `thesis_architecture/research_2026_12/plot_e17_h60.py`
  - `thesis_architecture/research_2026_12/tests/test_plot_e17_h60.py`
  - Abgleich gegen Auflage 4.4 in `Kontext/2026-12-19_autonome_forschung/reviews/e1_7_amendment_review_r1.md` sowie das Spaltenschema von `analyze_e1_sensitivities.py::analyze_e17` (`e17_by_family.csv`).
- **Modus:** Reine CPU-Prüfung neben dem laufenden GPU-Job `e1_sens_s4` (`OPENBLAS_NUM_THREADS=1`, ohne `CUDA_VISIBLE_DEVICES=-1` gemäß Regel `#165`). Keine gesperrten oder fingerprinteten Module verändert (`e1_7_missions_chain.ps1` und `analyze_e17_amended.py` bleiben unberührt).

## Urteil

**`approve after minor fixes`** (Abbildungsskript nach zwei Kleinverbesserungen `m1`–`m2` freigegeben; einsatzbereit nach Abschluss der E1.7-Kette).

## 1. Sachliche und methodische Prüfung

- **Auflage 4.4 erfüllt:** Das Skript liest ausschließlich `e17_by_family.csv` (`2 Kernel × 7 Stressfamilien × 8 registrierte E1.7-Verfahren = 112` Gruppen), stellt `median_H_60` dar (den Endpunkt mit Inferenz unter der Abweichung vom 31.12.) und berechnet keine zusätzlichen Tests oder p-Werte.
- **Unabhängigkeit von `e1_7_missions_chain.ps1`:** Durch separate Datei bleibt die freigegebene und bereits eingereihte Kette samt Prüfsummen unverändert.
- **Vollständigkeit & Duplikat-Schutz:** Fehlende oder doppelte `(kernel, family, method)`-Zeilen werden per `ValueError` abgewiesen; der x-Versatz (`±0,315` bei `±0,5` Familiengrenzen) überlappt nicht zwischen Nachbarfamilien.
- **Visualisierungsstil (`CLAUDE.md`):** Weißer Hintergrund, graues Raster/Achsen über `aes._style_axis`, dunkle Achsenbeschriftungen (`#1A1A2E`), konsistente Farbpalette `aes.PLOT_COLORS`, englische Beschriftungen.

## 2. Befunde (direkt behoben)

1. **`m1` (Minor, direkt behoben) — Erläuterung hohler Marker in der Abbildung selbst:** Hohle Marker markieren Gruppen mit vorzeitigen Missionsenden (`n_H_60_finite < n_missions`), wurden bisher aber nur im Python-Docstring und nicht in der Abbildung erklärt. Eine Fußnote (`Hollow marker: at least one mission ended before D = 60 (excluded from median).`) wurde unterhalb der Legende ergänzt, der ungenutzte `label=`-Parameter im `ax.plot`-Aufruf entfernt.
2. **`m2` (Minor, direkt behoben) — Konsistenzprüfung der Zählspalten und NaN-Fälle:** `load_medians` prüft nun explizit `n_missions > 0`, `0 <= n_H_60_finite <= n_missions` sowie die Konsistenz zwischen `n_H_60_finite` und `math.isfinite(median_H_60)` / `math.isnan(median_H_60)`; Gruppen mit `n_H_60_finite == 0` werden beim Zeichnen sauber übersprungen statt still verworfen. Der Test `test_figure_and_incomplete_group` filtert nun explizit auf `(kernel, family, method)` und `test_invalid_counts_and_all_nan_group` deckt beide Grenzfälle ab.

## 3. Verifikation

- `OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe -m pytest thesis_architecture/research_2026_12/tests/test_plot_e17_h60.py -v`: **`5/5` Tests bestanden**.
- CLI `--help` geprüft (`--e17`, `--out` stimmen mit dem Aufruf im Dateikopf überein).
