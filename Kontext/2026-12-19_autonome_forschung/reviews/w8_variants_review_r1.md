# W8.2r-b · Nichtautor-Review CE1–5, GF1–5, TR1–3b (Runde 1, **unvollständig**)

**Prüfer:** Claude Code. Nichtautor, denn CE/GF/TR stammen von Codex. Stand 21.12.2026, 17:50. Geprüft sind `w8/formulations.py` und `w8/variants.py`. **Noch offen:** `w8/data.py` (TR1 Rejection-Augmentierung, TR2 `keep_weight`, TR3a/b), `tests/test_w8_variants.py` ausführen, Urteil. Diese Datei setzt die nächste Sitzung fort. Bis dahin gibt es kein Urteil und das Achsen-Screening startet nicht.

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
