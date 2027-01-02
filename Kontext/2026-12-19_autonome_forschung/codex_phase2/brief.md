# Phase 2 · Codex · 02.01.2027

Explorative Auswertung auf bereits bekannten CONF25-Daten. Antigravity hat sowohl die [16 ursprünglichen Zählungen](../reviews/codex_phase2_check_r1.md) als auch den [explorative Nachtrag (Formebene, Dreierkriterien & Sensitivitäten)](../reviews/codex_phase2_addendum_review_r1.md) unabhängig geprüft und freigegeben ([Übersicht](../reviews/codex_phase2_review_r1.md)).

Vor der ersten Zählung wurden E2.5 mit einem Kandidaten, 25 und 1 000 Adam-Schritten und den vier Netzen gegen `ray` und `tsp_fill` festgelegt. Wir vergleichen `E_arclen` und `jerk_constant` gemeinsam und prüfen zusätzlich, ob die Bahn auch kürzer ist.

## Erste Auswertung

Nach 25 Adam-Schritten hat `dit630` gegenüber `ray` in 69 von 75 Paaren zugleich weniger Fehler und weniger Ruck. Gegenüber `tsp_fill` gelingt das in 27 Paaren. **In 23 dieser 27 Fälle ist der Weg länger.** Fordert man zusätzlich einen kürzeren Weg, bleiben vier Siege gegenüber sieben Niederlagen. Die [16 Vergleiche](joint.csv) gelten für je einen Kandidaten bei **gleicher Schrittzahl**. Die Kosten der Initialisierung und die Rechenzeit können sich unterscheiden.

## Unsicherheit auf Formebene · explorativer Nachtrag (unabhängig geprüft)

| Adam-Schritte | Gegner von dit630 | Kriterien | Siege / Niederlagen / gemischt | Nettovorteil [95-%-KI] | p nach Holm |
|---:|---|---|---:|---:|---:|
| 25 | ray | Fehler, Ruck | 69 / 0 / 6 | +0,920 [0,853 bis 0,973] | 0,00011 |
| 25 | ray | zusätzlich kürzer | 57 / 0 / 18 | +0,760 [0,627 bis 0,880] | 0,00042 |
| 25 | tsp_fill | Fehler, Ruck | 27 / 10 / 38 | +0,227 [0,040 bis 0,413] | 0,327 |
| 25 | tsp_fill | zusätzlich kürzer | 4 / 7 / 64 | −0,040 [−0,147 bis 0,067] | 1 |
| 1 000 | tsp_fill | Fehler, Ruck | 22 / 23 / 30 | −0,013 [−0,253 bis 0,213] | 1 |
| 1 000 | tsp_fill | zusätzlich kürzer | 6 / 19 / 50 | −0,173 [−0,347 bis −0,013] | 0,679 |

Ein Sieg setzt strikt kleinere Werte in allen genannten Größen voraus. Niederlagen sind umgekehrt definiert. Gemischte Paare einschließlich Gleichständen bleiben im Nenner. Alle 900 verwendeten Bahnen waren zulässig, der einzige Kandidat hatte Index 0. Unter den verglichenen Werten gab es keine exakten Gleichstände. Bei unzulässigen oder fehlenden Beobachtungen bricht die ergänzende Analyse ab.

Je Form mitteln wir die drei gepaarten Wertungen (+1, −1, 0). Der Nettovorteil ist das Mittel über 25 Formen. Die punktweisen Perzentilintervalle beruhen auf 10 000 Bootstrap-Stichproben ganzer Formen mit Seed 0. Die zweiseitigen Wilcoxon-Tests verwenden die von null verschiedenen Formmittel. Die nachträgliche Holm-Korrektur umfasst vier Netze, zwei Gegner, zwei Schrittzahlen und zwei Kriterienlisten. Die Intervalle und die korrigierten Tests beantworten daher unterschiedliche Fragen. Der unbereinigte Wert p = 0,030 gegen `tsp_fill` bei 25 Schritten reicht nach Korrektur für keinen belastbaren Vorteil.

Die [vollständige Tabelle](shape_intervals.csv) enthält auch die Gegenbefunde. Gegen `ray` liegen alle 16 Vergleiche nach Holm zugunsten der Netze. Gegen `tsp_fill` liegt kein korrigierter Test zugunsten eines Netzes unter 0,05. Bei 1 000 Schritten mit zusätzlicher Längenforderung sprechen drei Tests für die Tour, gegen `unet630`, `old500` und `selfsup`. Die Auswertung erlaubt keine Aussage zur Erholung beim Active Sensing.

**Was der Ruck misst.** `jerk_constant` verwendet 128 äquidistante Punkte entlang der Bahn und den quadratischen Mittelwert der Norm der dritten Differenz, skaliert mit 127³. Jede Fahrt dauert eine Zeiteinheit. Bei längeren Bahnen ist somit auch die Geschwindigkeit höher. Für gemeinsames Einheitstempo teilen wir den Ruck durch Länge³. Dann gewinnt `dit630` bei 25 Schritten und zwei Kriterien gegen `tsp_fill` in 36 Fällen, verliert in 9 und bleibt in 30 gemischt. Bei Austausch allein von `E_arclen` gegen `E_param` lauten die Zahlen 28 / 11 / 36. Beide Varianten sind deskriptiv.

**Reproduktion ab Projektwurzel** mit einem freien Ausgabepfad. Das Skript liest die Kurven und prüft alle Zählungen gegen das Original, bevor es eine neue Datei anlegt.

```powershell
.venv/Scripts/python.exe thesis_architecture/research_2026_12/phase2_joint.py --out Kontext/2026-12-19_autonome_forschung/codex_phase2/shape_intervals_check.csv
```

## Ergänzende Suche am 02.01.2027
Websuche nach learned warm starts trajectory optimization multimodal multiple initial guesses MISO transformer robotics und ergodic trajectory planning learned warm start diffusion ergodic control 2026 amortized. ArXiv-Abstracts geprüft, Volltexte offen. Schnittmenge mit 03 enthält 2605.13063. Keine Sättigung behauptet.

- [Sharony et al., Learning Multiple Initial Solutions to Optimization Problems](https://arxiv.org/abs/2411.02158), [Autorenrepo, ICRA 2026](https://github.com/EladSharony/miso). Vergleicht Auswahl vor Optimierung und parallele Optimierung mehrerer Starts. Für uns bei identischem Budget zusätzlich tsp_fill als festen Kandidaten einbeziehen, gegen reine Mehrfachstarts und reines tsp_fill vergleichen. Der hybride Pool kostet einen Netzplatz. Auswahl nur anhand verfügbarer Zielinformation.
- [Zheng et al., arXiv 2608.02304](https://arxiv.org/abs/2608.02304). Titel der geöffneten Fassung Ergodic Trajectory Optimization for Active Scene Reconstruction, im Suchindex auch TRACE, im Abstract PULSE. Kernel-Ergodizität auf Kameraposen, sechs Baselines und Rekonstruktionsqualität über Missionszeit. Einmal über ID zählen. Für RQ1 Güte des rekonstruierten Feldes entlang der gesamten Fahrt auswerten, zusätzlich zum Planungsziel. PSNR nicht direkt übertragen.
- [Celestini et al., Generalizable Spacecraft Trajectory Generation via Multimodal Learning with Transformers](https://arxiv.org/abs/2410.11723), Preprint 2024. Szenen und Randbedingungen variieren. Übertragbarer Test mit getrennt zurückgehaltenen Formfamilien und Startlagen. Kein direkter Ergodikvergleich.
- [Aghazadeh et al.](https://arxiv.org/abs/2605.13063), 2026. Abgrenzung in 03 beibehalten. Bei wechselnden Zieldichten die Kosten je neuer Dichte von einmaligem Training trennen.
