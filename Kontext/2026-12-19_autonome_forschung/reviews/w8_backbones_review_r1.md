# W8.2r-a · Review BB4–BB8 (Runde 1), 21.12.2026 abends

**Prüfer:** Claude Code. **Unabhängigkeit eingeschränkt:** Claude Code hat BB4–BB8 begonnen, Codex hat sie in #31 fertiggestellt (Nullinitialisierung in BB6/BB7, Testumfang). Dieses Review ist daher eine Mitautoren-Gegenprüfung der von Codex fertiggestellten Fassung, kein unabhängiges Nichtautor-Urteil im Sinne von decisions.md (21.12. 16:50). Das Antigravity-Review bleibt offen (neue Teilaufgabe).

**Urteil: freigegeben für das Screening (#33), keine Korrektur oder Neuberechnung eines Backbones nötig.** Ein Befund (M1) ist eine Nutzungsbedingung für BB5, kein Implementierungsfehler. Die übrigen Punkte sind dokumentierte Abweichungen von den Referenzen ohne Einfluss auf die Rangfolge.

Geprüft: `thesis_architecture/research_2026_12/w8/backbones_extra.py`, Einträge BB4–BB8 in `w8/candidates.py`, `tests/test_w8_backbones.py`, Vergleich mit `flow_matching_cond_particles_dit.py` (BB0/BB3) und dem Trainingsrezept `w8/trainer.py`.

## Prüfpunkte

| Punkt | Ergebnis |
|---|---|
| Nullinitialisierung, Gradientenfluss | In keinem Zweig sind Gate und Ausgangsprojektion zugleich null. BB4/BB8: adaLN-Gates null, ungegatete Cross-Attention-Projektion null (wie BB0). BB5: nur adaLN-Gates null. BB6: Encoder-Projektionen null (ungegatet), Decoder wie BB0. BB7: Block-Gates, PMA-Projektion, `out_mod` und `out_proj` null; `out_proj` erhält über `LN(z)` sofort einen Gradienten. Die Kette aus null initialisierten Faktoren (Final-Layer → Cross-Proj → Encoder-Proj) öffnet sich nacheinander. `test_cfm_overfits_a_tiny_batch` bestätigt für alle fünf: Verlust < 0,6 × Start nach 60 Schritten, jeder Parametertensor außer `null_particle_token` hat Gradient ≠ 0. |
| Kein GAP | Kein Mittelwert über Tokens. BB7 nutzt PMA mit 4 gelernten Queries. Der verschärfte Test (Mengen {e0, −e0} und {e1, −e1} mit gleichem Mittelwert nach LayerNorm) unterscheidet PMA von Mittelung. |
| CFG-Nulltoken | Alle fünf ersetzen alle Partikeltokens durch denselben Nulltoken, die Ausgabe hängt dann nicht mehr von den Partikeln ab (Test). Siehe M1 für BB5. |
| Batchunabhängigkeit | Keine BatchNorm, keine batchübergreifenden Reshapes. Test Zeile vs. Einzelaufruf bestanden für alle fünf. |
| Start-Inpainting | Flag über die gemeinsame Basisklasse; geteilte Verlust- und Sampler-Logik wie BB0. Test bestanden. |
| Parameterbudget | Messung (gestörte Gewichte, CPU): BB3 20,44 M; BB4 21,33; BB5 20,29; BB6 19,28; BB8 19,83 (alle ±6 % von BB3); BB7 12,38 M (−39 %, Kapazitätsunterschied im Bericht nennen); BB0 39,96 M. |
| BB8 Scan | Neuer Test vergleicht den sequentiellen Scan mit der geschlossenen Form h_t = Σ_s exp(A·Σ_{r=s+1..t} Δ_r) Δ_s u_s B_s, y_t = C_t h_t + D u_t: Übereinstimmung auf FP32-Genauigkeit bei nicht vernachlässigbarem Zustandsanteil. Kausalität und Bidirektionalität weiterhin getestet. dt-Initialisierung (log-uniform in [1e-3, 1e-1], inverse Softplus), A = −exp(A_log) mit S4D-real-Init und D = 1 entsprechen Mamba. |

## Befunde

**M1 (Nutzungsbedingung BB5, kein Fehler).** In MM-DiT teilen sich S Partikeltokens und 25 Trajektorientokens eine Softmax. Die Ausgabe hängt daher von der Partikelzahl ab. Duplizieren aller Partikel ändert v um 0,32 bei |v|max 2,7. Der unbedingte CFG-Zweig ändert sich zwischen S = 64 und S = 256 um 1,31. Die Cross-Attention-Backbones (BB0, BB3, BB4, BB6, BB8) und PMA (BB7) sind dagegen invariant (Abweichung ≤ 2·10⁻⁵). Training (`Recipe.n_particles = 256`), W8-Auswertung (`eval_w8.py:132`) und alle nachgelagerten Runner (`run_prior_quality.py:82`, Phase 0/1, Stage A, `bench_cells.py`) verwenden 256 Partikel. Das Screening ist deshalb nicht verzerrt. Wird BB5 R oder Teil eines Systems, muss jede weitere Nutzung genau 256 Partikel verwenden. Dieselbe Eigenschaft hat SD3 mit fester Tokenlänge. Festgehalten in `test_mmdit_depends_on_particle_count_usage_constraint`. Die Invarianz der übrigen Backbones prüft `test_cross_attention_backbones_ignore_particle_multiplicity`.

**m1 (BB4, dokumentierte Abweichung).** Der Long-Skip nutzt LayerNorm(2D) + Linear(2D→D). Die U-ViT-Referenzimplementierung verwendet nach meinem Kenntnisstand nur Linear(2D→D). Das ist nicht web-verifiziert. Die Zeitbedingung kommt wie in BB0 per adaLN statt per Token, und es gibt keinen Mittelblock (n_mid = 0). BB4 ist damit „DiT mit U-ViT-Long-Skips“, wie im Docstring beschrieben. Kein Einfluss auf die Korrektheit, im Bericht so benennen.

**m2 (BB7, Benennung).** Die PMA ist vereinfacht: q + MHA(q, LN(Z)) ohne das rFF und die LayerNorm des Set-Transformer-MAB. Im Bericht „PMA-artiges Attention-Pooling“ schreiben.

**m3 (BB8, Abweichungen ohne Wirkung).** `in_proj`/`out_proj` mit Bias (Mamba: ohne). `A_log` und `D` sind nicht von AdamW-Weight-Decay ausgenommen. Bei lr·wd = 10⁻⁸ pro Update beträgt die Wirkung über 119 880 Updates höchstens den Faktor e^(−0,0012). Der nicht deterministische native Absturz im CPU-Backward bleibt ungeklärt. Für das Screening zählt der GPU-Smoke der Kette, der den Spitzenspeicher protokolliert. Abschätzung bei Mikrobatch 64: etwa 2,4 GB für die gespeicherten Scan-Zwischenwerte über 5 Blöcke × 2 Richtungen. Das passt in 8 GB.

**m4 (BB6).** Der Encoder hängt nicht von t ab, wird aber in jedem Sampler-Schritt neu berechnet. Bei Inferenzzeitvergleichen deshalb angeben, dass ein Cache möglich wäre (Docstring nennt das bereits).

## Tests

Ab `thesis_architecture`, mit `CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1` und `MKL_NUM_THREADS=1`:

```powershell
../.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider research_2026_12/tests/test_w8_backbones.py --basetemp <tmp> --tb=short
```

Vor den Ergänzungen 19 + 4 (BB8 getrennt) = 23 bestanden. Ein erster Gesamtlauf endete mit Exit 5 und Faulthandler-Ausgabe, der identische Wiederholungslauf bestand. Das entspricht dem bekannten nativen Windows-Fehler. Die sechs neuen Testfälle (Scan geschlossene Form, Multiplizitätsinvarianz BB4/6/7/8, BB5-Bedingung) und der geänderte PMA-Test bestanden: 8 bestanden in 7,5 s. Prüfskript: `runs/pytest_tmp_r47_probe.py` (nicht versioniert).
