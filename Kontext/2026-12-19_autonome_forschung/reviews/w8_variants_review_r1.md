# W8.2r-b · Nichtautor-Review CE1–5, GF1–5, TR1–3b (Runde 1)

**Prüfer:** Claude Code. Nichtautor, denn CE/GF/TR stammen von Codex. Begonnen am 21.12.2026 um 17:30, abgeschlossen am 21.12.2026 gegen 18:00. Geprüft sind `w8/formulations.py`, `w8/variants.py`, `w8/data.py` und `w8/trainer.py` (TR2/TR3, `ArcLoss`). Außerdem liefen die Tests und zwei CPU-Sonden auf echten Trainingsdaten (DB nur lesend).

## Urteil: **freigegeben mit Auflagen**

| Kandidat | Status für das Achsen-Screening auf R |
|---|---|
| CE1, CE2, CE3, CE4, CE5 | freigegeben |
| GF1, GF2, GF3, GF5 | freigegeben (Hinweise G4 und GF2-CFG im Bericht nennen) |
| GF4 (WTA) | **erst nach Fix G1/G2** (Subtask #52). Ohne Fix ist ein schlechtes Ergebnis nicht interpretierbar. |
| TR1 (Rejection) | **erst nach Fix G5** (neuer Subtask). Ohne Fix wird das falsche Rezept getestet. |
| TR2 | freigegeben |
| TR3a | freigegeben, aber **mit Seed 43 statt 42** (G6). Sonst ist der Lauf ein bitgleiches Duplikat von R. |
| TR3b | freigegeben (G7 nur als Absicherung) |
| SYS-Kombinationen | erst nach G3 (Ausschluss per `ValueError` oder Fix) |

Tests: `tests/test_w8_variants.py` ergab **30 bestanden** (CPU, ein Thread, 16 s).

## Bisher geprüft und in Ordnung

- **GF1 (v-Prädiktion/DDIM):** x_t = a·x0 + b·x1 mit a = cos(πt/2), b = sin(πt/2). Das Ziel a·x1 − b·x0 ist dx_t/dt / (π/2). Der Endpunkt b·x_t + a·v = x1 ist algebraisch exakt. Der Sampler-Schritt cos δ·x + sin δ·v dreht exakt von θ nach θ + δ. CFG ist linear in v und damit zulässig.
- **GF2 (Shortcut):** Die Bootstrap-Kette ist geschlossen: 1/16 (FM-Ziel) → 1/8 → 1/4 → 1/2 → 1. Lehrerziel (v(x_t, t, d/2) + v(x_t + d/2·v, t + d/2, d/2))/2 entspricht Frans et al. Das t-Gitter ist auf Vielfache von d gerundet, also gilt t + d ≤ 1. Die Basisstufe ist d = 1/16 statt d = 0 (dokumentierte Abweichung). Die Lehrerziele entstehen ohne CFG, das Sampling wendet CFG auf schrittgemittelte Felder an. Das ist üblich, aber nicht identisch mit dem Mittel des geführten Feldes. Im Bericht nennen.
- **GF3/GF5:** Je ein direkter Vorwärtsaufruf. GF5 trainiert nur mit dem ergodischen Term bei t = 1. Der Start kommt aus der Lehrerbahn (dokumentierte Einschränkung).
- **CE1 (ISAB):** zwei ISAB = MAB(X, MAB(I, X)), danach Token + PMA-Vektor je Token. Kein GAP. Nulltoken nach dem Encoder.
- **CE2/CE3:** Die Kosinusmomente sind achsenkonsistent indiziert (k ↔ zweiter Bildindex, l ↔ erster). Sobolev-Gewicht (1 + |k|²)^−1,5. Achsen-Embedding gegen (x,y)/(y,x)-Verwechslung vorhanden. CE3 maskiert den adaLN-Zusatz bei weggelassener Bedingung auf 0.
- **CE5:** RFF-Neuziehung vor `adapt`, Skalierung 1/4/16 über Frequenzgruppen (W hat die Form (2, F)). Wird nicht überschrieben.

## Bisherige Befunde

**G1 (major, GF4 WTA):** `variants.adapt` legt die 16 Köpfe als `nn.Linear(50, 800)` auf die **Ausgabe** des Backbones (25 × 2). Alle 16 Hypothesen sind damit affine Funktionen desselben 50-dimensionalen Codes. Pro Bedingung haben die Hypothesen höchstens 50 Freiheitsgrade statt 16 × 48. Zwei Modi, die nicht linear aus einem gemeinsamen 50-d-Code folgen, lassen sich nicht gleichzeitig darstellen. Bei Nullinitialisierung des Final Layers ist z = 0 zu Beginn. Alle Köpfe sind dann gleich, und `argmin` bevorzugt bei Gleichstand Kopf 0. Ein schlechtes GF4-Ergebnis wäre so nicht von diesem Engpass zu trennen (H-GF: „GF4 erhält die Diversität“). **Vorschlag:** Köpfe auf die versteckten Merkmale legen, also den Ausgangslayer von R auf 16·nd Kanäle verbreitern. Bei Token-Backbones ist das `final_layer.linear` = Linear(D, 16·nd), null initialisiert. Bei BB7 `out_proj` mit 16·nxi·nd, bei U-Netzen die letzte Faltung. Erst umsetzen, wenn R feststeht, mit Test der Kopfunabhängigkeit.

**G2 (minor, GF4 N = 1):** `cfm_sample` liefert bei WTA und n = 1 immer Kopf 0. Für N = 1 entweder einen zufälligen Kopf aus dem Sampler-Generator wählen oder „Kopf 0“ im Bericht offenlegen. Bei `start=None` stürzt der WTA-Zweig mit TypeError ab. Alle Auswertungen übergeben einen Start.

**G3 (minor, nur für SYS-Kombinationen):** In `variants.adapt` ist die Shortcut-Hülle ein `elif` hinter den Encoder-Zweigen. Bei CE1/2/4/5 + GF2 fehlt die Schrittkonditionierung, `step=` führt dann zum Absturz. Bei CE3 + GF2 wird `step` stillschweigend ignoriert. `variant_loss` entpackt außerdem keine dichten Bedingungen für den ergodischen Term und behandelt kein `keep_weight` (TR2), anders als `cfm_loss`. Für die Einzelachsen-Kandidaten folgt daraus kein Fehler. Vor SYS1 beheben oder per `ValueError` ausschließen.

**G4 (Hinweis):** GF3–5 werden ohne CFG ausgewertet, GF0–2 mit cfg = 2. Trotzdem trainieren alle mit p_drop = 0,1. Das gleiche Rezept ist gewollt, im Bericht nennen.

## data.py und trainer.py (TR1–TR3b, CE4-Augmentierung)

**In Ordnung:**

- **CE4-Bildwarp:** Die Vorwärtsabbildung der Punkte ist p' = s·R(p − c) + c + t, danach optional die Spiegelung. Der Warp zieht Quellpunkte über die exakte Inverse: erst die Spiegelung, dann R^T((p' − c − t)/s) + c, als `bmm(v, rot)` = R^T. Die Gitterkonvention (x = innerer Index, y = äußerer Index) passt zu `sample_particles` (`sy, sx = idx // w, idx % w`) und zu `grid_sample`. `align_corners=True` passt zu px = sx/(w − 1). Außerhalb des Bilds wird mit 0 aufgefüllt. Der Pfad ohne Augmentierung nutzt dieselbe Konvention.
- **TR2:** `keep_weight` = keep·N/Σkeep über den **logischen** Batch. Mit t·√w und t-Potenz 2 ergibt sich der Term t²·w, über die Mikrobatches nach Größe gewichtet. Das ist exakt das Mittel über den logischen Batch, verworfene Zeilen haben im Hilfsterm das Gewicht 0. Der CFM-Term bleibt für alle Zeilen, wie vorgesehen. Die Prüfung auf `erg_t_power == 2` ist vorhanden.
- **TR3b (`ArcLoss`):** Die Trapezgewichte (ds_{i−1} + ds_i)/2 werden normiert und gehen in denselben debiasten Sinkhorn wie `sinkhorn_error`, mit derselben μ-Gewichtung des Ziels. Der Gradient fließt auch durch die Bogenlängengewichte, was der E_arclen-Definition als Maß entspricht.
- **Determinismus:** Alle Ziehungen kommen aus benannten Generatoren. TR1 zieht nur für noch offene Zeilen neu, deterministisch bei festem Seed.

**G5 (major, TR1 testet nicht das registrierte Rezept):** Die Gültigkeitsprüfung umfasst die **ganze** Partikelwolke einschließlich Jitter. `sample_particles` (Modus `uniform`, Schwelle 1e-5) klemmt die Partikel aber auf [0, 1]. **2107 von 2272** Trainingsdichten haben Träger > 1e-5 in der äußersten Gitterzeile oder -spalte, meist GMM-Ausläufer. Bei **83,8 %** der Beispiele liegt mindestens ein Partikel exakt auf 0 oder 1. Jeder nach außen gerichtete Versatz eines solchen Partikels mit μ ≈ 1e-5 verwirft den ganzen Vorschlag. Im Rückfall gilt dann margin = 0, also ratio = 0, und das Beispiel bleibt unverändert, auch ohne Jitter. Messung (Sonde [w8_variants_r1_probe.py](w8_variants_r1_probe.py), 30 Batches × 256, Seed 42, Rezeptwerte): **Rückfallquote 33,4 %**, im Mittel 5,0 Versuche je Beispiel. Bei 74,9 % der Rückfälle liegt die mittlere Verschiebung unter 1e-3. Etwa **25 % aller TR1-Beispiele sind damit unaugmentiert**, und zwar gezielt die randnahen Dichten. Zum Vergleich: In der Baseline wird bei 72,3 % der Beispiele mindestens eine Bahnkoordinate geklemmt. H-TR („ohne Clamping besser“) wäre so mit „ein Viertel ohne Augmentierung, formabhängig“ vermischt. Die Akzeptanzrate je Familie wird geloggt, die Verzerrung wäre also sichtbar, aber nicht vermeidbar. **Vorschlag:** Die Gültigkeit nur an den Kontrollpunkten der Bahn und an Partikeln mit nennenswerter Masse prüfen (z. B. μ ≥ 1e-3 relativ zum Maximum). Partikel mit vernachlässigbarer Masse, die das Gebiet verlassen, danach klemmen oder verwerfen und aus dem transformierten Gitter neu ziehen. Danach die Rückfallquote erneut messen (Ziel < 5 %). Alternativ den Jitter der Partikel erst nach der Prüfung anwenden und klemmen. Mit `p_flip = 0` im Rezept ist der Rückfall eine Ähnlichkeitsabbildung, die zur Identität hin abgeschwächt wird. Bei p_flip > 0 wäre die Interpolation (1 − r)·I + r·F keine Ähnlichkeit mehr und würde bei r = 0,5 die x-Achse kollabieren lassen. Deshalb eine Prüfung `p_flip == 0` für TR1 ergänzen.

**G6 (minor, Budget, TR3a):** Das W8-Rezept läuft durchgehend in FP32 (`trainer.py`, Zeile 9). `ErgodicLoss.coverage_error` rendert und rechnet ohnehin in float32. Mit `fp32_aux` wird nur `torch.autocast(enabled=False)` um einen Block gelegt, in dem kein Autocast aktiv ist. Bei gleichem Seed 42 wäre TR3a deshalb bis auf GPU-Nichtdeterminismus **identisch mit R**. Als „Negativkontrolle“ misst das nichts. **Vorschlag:** TR3a mit Seed 43 laufen lassen. Dann ist der Lauf eine echte Seed-Replikation von R und liefert den Rauschboden des Ein-Seed-Screenings. Daran lässt sich ablesen, ob ein Achsenunterschied über dem Seed-Rauschen liegt. Im Bericht als „R, Seed 43 (TR3a = No-op in FP32)“ führen.

**G7 (nit, TR3b):** `ArcLoss` gewichtet das Ziel immer mit μ und ignoriert `weighted_target`. Im Rezept (`sample_mode = 'uniform'`) ist das korrekt. Bei `importance` würde doppelt gewichtet. Eine Prüfung `sample_mode == 'uniform'` in `build_ergodic` für TR3b ergänzen.

**G3, Ergänzung:** Im TR1-Pfad von `make_batch` fehlt `grids=images` in den `augment_batch`-Aufrufen. TR1 + CE4 würde also ohne Dichtebild trainieren. Das betrifft nur SYS-Kombinationen und gehört zum selben Ausschluss bzw. Fix.

## Bedingungen für den Start des Achsen-Screenings

1. R ist eingefroren (#33, vorläufig bis zum Antigravity-Review #51).
2. CE1–5, GF1–3, GF5, TR2 und TR3b (Seed 42) sowie TR3a (Seed 43) dürfen sofort in die Kette.
3. GF4 erst nach #52 (G1/G2), TR1 erst nach dem G5-Fix mit neu gemessener Rückfallquote. Beides kann hinten an die Kette angehängt werden und blockiert die übrigen Achsen nicht.
4. SYS1 erst nach G3.

Runde 2 (Verifikation der Fixes G1/G2/G5) übernimmt Claude Code als Nichtautor.
