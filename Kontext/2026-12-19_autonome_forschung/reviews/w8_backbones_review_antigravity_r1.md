# W8.2r · Unabhängiges Nichtautor-Review BB4–BB8, TR1 und TR3b (#111)

**Datum:** 23.12.2026 · **Prüfer:** Antigravity (**echter Nichtautor**; `w8/backbones_extra.py`, `w8/candidates.py`, `w8/data.py` und `w8/trainer.py` wurden von Claude Code und Codex erstellt).  
**Modus:** ausschließlich CPU, nur lesender Zugriff auf Datenbanken und Laufdaten, keine Änderung an fingerprinteten Dateien und kein Eingriff in laufende oder wartende GPU-Ketten.

Geprüfte Dateien:
- `thesis_architecture/research_2026_12/w8/backbones_extra.py` (SHA-256 `3dbdaeb3…`)
- `thesis_architecture/research_2026_12/w8/candidates.py` (`8614a4dd…`)
- `thesis_architecture/research_2026_12/w8/data.py` (`495bda7c…`)
- `thesis_architecture/research_2026_12/w8/trainer.py` (`d932b952…`)
- `thesis_architecture/research_2026_12/w8/train_w8.py` (`19ea3747…`), `variants.py` (`8709360f…`), `formulations.py` (`73f9daa2…`)
- Vorarbeiten: [w8_backbones_review_r1.md](w8_backbones_review_r1.md) (Mitautor-Prüfung #47), [w8_tr1_precheck_55.md](w8_tr1_precheck_55.md) (Codex-Vorprüfung #55), [w8_variants_review_r1.md](w8_variants_review_r1.md) (#48), [w8_candidates_review_r1.md](w8_candidates_review_r1.md) (#32).

## Gesamturteil je Kandidat

**Kein blockierender Implementierungsfehler.** Kein bereits gelaufenes Backbone-Screening muss verworfen oder neu gerechnet werden; der Vorbehalt aus `decisions.md` (21.12.2026, 17:35 Uhr) für die Wahl des Referenz-Backbones `R` ist damit aufgehoben. **TR1 wird für das Achsen-Screening (`-IncludeTR1` / `--include_tr1`) unter einer verbindlichen Deutungs- und Berichtsauflage (`AG-M3`, `AG-m4`) freigegeben.**

| Kandidat | Urteil | Verbindliche Auflagen / Hinweise |
|---|---|---|
| **BB4 (`UViTNetwork`)** | **Freigegeben** | Dokumentationshinweis (`m1` bestätigt): DiT-Cross-Blöcke mit U-ViT-Long-Skips (`LayerNorm(2D)+Linear`), `n_mid=0`, Zeit/Start per adaLN statt Token. |
| **BB5 (`MMDiTNetwork`)** | **Freigegeben mit Nutzungsbedingung** | `M1` bestätigt: feste Partikelzahl `S = 256` verbindlich (bei `CE4` konsistent 64 Tokens). Neue Nebenbefunde `AG-m1` (147 840 tote Parameter in `blocks.3.c_stream.qkv[:384]`, effektiv 20,14 Mio. aktiv) und `AG-m2` (keine QK-Norm). |
| **BB6 (`PerceiverNetwork`)** | **Freigegeben** | Dokumentationshinweis (`m4` bestätigt): 4 `DiTCrossBlock`s als Decoder; Encoder zeitunabhängig, in `cfm_sample` ungecacht (171 ms = obere Schranke). |
| **BB7 (`ResMLPNetwork`)** | **Freigegeben mit Deutungsauflage** | `m2` bestätigt (vereinfachtes PMA-artiges Attention-Pooling, kein GAP). `AG-M1`: Kapazitätsunterschied (−38 % Parameter ggü. 20-Mio.-Klasse) und globaler 384-d-Engpass gekoppelt nennen. `AG-n1`: 2 Zeilen in `out_proj` durch Start-Inpainting unüberwacht. |
| **BB8 (`SSMNetwork`)** | **Freigegeben mit Laufzeitauflage** | S6-Mathematik und bidirektionaler Scan korrekt. `AG-M2`: gemessene Laufzeit (`3,57 s/Update`, `801 ms`) spiegelt reinen PyTorch-Schleifen-Overhead wider, nicht hardwarefusioniertes Mamba. CPU-Testabsturz nur bei `CUDA_VISIBLE_DEVICES=-1` (Treiberinteraktion, unmaskiert 29/29 grün). |
| **TR1 (Verwerfungs-Augmentierung)** | **Freigegeben mit Deutungsauflage** | Technisch korrekt, 0/7 680 Rückfälle (< 5 %), 0/6 816 unzulässige Trainingsbahnen. **Auflage `AG-M3`:** 39,9 % aller Beispiele (51,2–52,2 % bei `flat`, `gmm`, `gmm_complex`) landen im geschrumpften 7. Versuch (`scale ∈ [0,75; 0,80]`, `rot ∈ ±5°`), Median-Skalierung sinkt von ~1,00 auf 0,80–0,86. Keine isolierte Clamping-Ablation; Anteil `tries >= 7` je Familie aus `train_log.jsonl` berichten (`AG-m4`). |
| **TR3b (`ArcLoss`)** | **Freigegeben** | Trapezgewichtung, `sample_mode == 'uniform'`-Schutz (`G7`) und Gradientenstabilität (auch auf Null-Längen-Segmenten: 0 NaNs) unabhängig bestätigt. Hinweis `AG-m3` zu Quadratur-Unterschied gegen `eval_w8`. |

---

## 1. Systematische Prüfpunkte (BB4–BB8)

### 1.1 Architekturtreue zu den zitierten Papieren (web-verifiziert)

- **BB4 vs. Bao et al., CVPR 2023 (*All are Worth Words: A ViT Backbone for Diffusion Models*, U-ViT):**
  Symmetrische Long-Skip-Verbindungen zwischen `in_blocks[i]` und `out_blocks[n_in-1-i]` mit Konkatenation und `Linear(2D → D)` treffen das zentrale U-ViT-Prinzip. Dokumentierte Abweichungen (alle unkritisch, im Bericht als „DiT mit U-ViT-Long-Skips“ benennen): (1) Zeit und Start laufen über adaLN-Zero statt über vorangestellte Tokens; (2) gerade Tiefe `3 + 0 + 3` (`n_mid = 0`, tiefengleich zu DiT-6) ohne Mittelblock; (3) zusätzliches `LayerNorm(2D)` vor `Linear(2D → D)` (stabilisierend, in der Referenzimplementierung `baofff/U-ViT` ohne vorgeschaltete Norm); (4) `Conv1d(k=3)` als Trajektorien-Einbettung am Eingang statt 3×3-Faltung am Ausgang.
- **BB5 vs. Esser et al., ICML 2024 (*Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*, SD3 / MM-DiT):**
  Zwei Modalitätsströme (`x_stream`, `c_stream`) mit getrennten `adaLN_modulation`-, `qkv`-, `proj`- und `mlp`-Gewichten, gemeinsame Attention über `L + S` Tokens sowie Wegfall von `proj`/`mlp` im letzten Kontextblock (`last_context=True`) entsprechen MM-DiT. Zwei Abweichungen: `AG-m1` (überflüssige Query-Zeilen im letzten Kontextblock) und `AG-m2` (keine RMSNorm-QK-Norm wie in SD3).
- **BB6 vs. Jaegle et al., ICLR 2022 (*Perceiver IO*):**
  Gelerntes Latent-Array (`32 × 384`), asymmetrische Cross-Attention von den Latents auf die Partikel (`encoder[0]`) und anschließende Latent-Self-Attention (`n_latent_self = 2`) entkoppeln den Decoderaufwand sauber von der Partikelzahl `S`. Abweichung (bereits im Docstring genannt): Der Decoder nutzt 4 `DiTCrossBlock`s (Self-Attention + Cross-Attention auf die Latents + MLP mit adaLN-Zero) statt eines einzelnen Cross-Attention-Decoders; `encode(tokens)` wird in `cfm_sample` ungecacht in jedem der 16 ODE-Schritte neu berechnet (`m4`).
- **BB7 vs. Lee et al., ICML 2019 (*Set Transformer* PMA):**
  Flache Verarbeitung der `25 × 2 = 50` Kontrollpunkte durch einen Residual-MLP mit adaLN-Zero und `AttentionPool` (`k_seeds = 4` gelernte Queries). Abweichungen: `AttentionPool` lässt die Post-Attention-`LayerNorm` und das `rFF` aus `MAB(S, rFF(Z))` weg (`m2`), und `self.norm(tokens)` wiederholt die bereits am Ausgang von `ParticleTokenizer` liegende `LayerNorm` (harmlos).
- **BB8 vs. Gu & Dao (2023/2024, *Mamba*) und Zhu et al., ICML 2024 (*Vision Mamba*, Vim):**
  Der Kern `SelectiveScan` bildet S6 mathematisch getreu ab: kausale tiefenweise `Conv1d(k=4)` + SiLU, eingangsabhängige `dt`/`B`/`C`, `dt = softplus(dt_proj(dt))` mit inverser Softplus-Initialisierung in `[1e-3, 1e-1]` (nach `_base_init()` aufgerufen, wird also nicht überschrieben), `A = -exp(A_log)` mit S4D-Real-Init `log(1..16)`, `D = 1`, ZOH `dA = exp(dt * A)` und Mambas vereinfachtes Euler-`dBu = dt * u * B`. `BiMambaMixer` kombiniert Vorwärts- und geflippten Rückwärts-Scan mit separaten Gewichten und gemeinsamem SiLU-Gate `z` (algebraisch äquivalent zu Vim bis auf den von `out_proj` absorbierten Faktor `1/2`). Abweichungen (`m3` bestätigt): `bias=True` in `in_proj`/`out_proj`, AdamW-Weight-Decay auf `A_log`/`D` (über 119 880 Updates höchstens Faktor `e^-0,0012`, vernachlässigbar), DiT-Hybrid-Block mit zusätzlichem MLP und PixArt-Cross-Attention (gewollt für den Ein-Achsen-Vergleich mit `DiTCrossBlock`).

### 1.2 Nullinitialisierung und schrittweiser Gradientenfluss

Unabhängige Schritt-für-Schritt-Prüfung (Schritte 0 bis 4 mit `p_drop = 0,25`, gemischte gehaltene/verworfene Zeilen, Zeilen-Granularität auf allen Gewichten und Biases):

| Backbone | Trainierbare Tensoren | Erstaktivierung je Schritt `{0, 1, 2, 3, 4}` | Tote Tensoren | Zeilen-/Slice-Befund in Schritt 4 |
|---|---:|---|---|---|
| **BB4** | 141 | `{0: 2, 1: 40, 2: 99, 3: 0, 4: 0}` | keine | Alle Gewichtszeilen aktiv (1–5 Nullen nur in `kv`/`qkv`-Biases durch Softmax-Verschiebungsinvarianz der Keys) |
| **BB5** | 95 | `{0: 2, 1: 12, 2: 63, 3: 18, 4: 0}` | keine | **`blocks.3.c_stream.qkv.weight[:384]` und `.bias[:384]` (384 Zeilen = 147 840 Parameter) dauerhaft Gradient 0 (`AG-m1`)** |
| **BB6** | 136 | `{0: 2, 1: 20, 2: 91, 3: 23, 4: 0}` | keine | Alle Gewichtszeilen aktiv; 3-stufige Öffnung (`final_layer` → `blocks.cross_attn.proj` → `encoder.attn.proj` → `particle_tokenizer`) funktioniert sauber |
| **BB7** | 52 | `{0: 2, 1: 10, 2: 27, 3: 13, 4: 0}` | keine | 2 Zeilen in `out_proj` (1 538 Parameter) durch `start_inpaint` unüberwacht (`AG-n1`), alle übrigen aktiv |
| **BB8** | 181 | `{0: 2, 1: 24, 2: 155, 3: 0, 4: 0}` | keine | Alle Gewichtszeilen aktiv (1–2 Nullen nur in `cross_attn.kv.bias`) |

- In keinem Zweig liegen zwei null-initialisierte multiplikative Faktoren hintereinander (keine doppelte Null-Sperre).
- Alle fünf frisch initialisierten Netze liefern exakt `v = 0.0`. Kleine Docstring-Präzisierung für BB4: Die Xavier-initialisierten `skip_linears` lassen den Token-Strom am Start nicht als exakte Identität durchlaufen; die exakte Nullgeschwindigkeit kommt dennoch zuverlässig vom null-initialisierten `FinalLayer`.

### 1.3 Kein Global Average Pooling (GAP), CFG-Nulltoken, Start-Inpainting, Parameterbudgets

- **Kein GAP:** Statisch (`test_no_global_average_pooling_in_w8_models` bestanden) und funktional (`test_resmlp_pool_is_attention_not_average` bestanden) bestätigt.
- **CFG-Nulltoken:** Alle fünf Backbones ersetzen bei `cond_drop_mask=True` sämtliche Partikeltokens durch `null_particle_token`; die Ausgabe hängt dann nicht mehr von den Partikelwerten ab (`test_null_token_removes_particle_dependence` bestanden). Einschränkung `M1` bei BB5 (Abhängigkeit von der Partikelzahl `S`) bestätigt.
- **Start-Inpainting:** Einheitlicher Vertrag über `_ParticleFlowBase` (`start_inpaint_flag` + `_adopt_inpaint_flag`-Pre-Hook), identisch zu BB0/BB3. In den Screening-Auswertungen liegt `start_err_max` durchgehend bei `0.0`.
- **Parameterbudgets (unabhängig gezählt):**

| Modell | Gemessen | Plan (`params_plan`) | Abweichung | Einordnung |
|---|---:|---:|---:|---|
| BB0 (DiT-12) | 39 954 818 | 40,00 M | −0,11 % | Baseline (2× Klasse) |
| BB1 (altes U-Net) | 87 494 018 | 87,50 M | −0,01 % | Alt-Baseline (~4,4× Klasse) |
| BB2 (unet2) | 19 784 962 | 19,80 M | −0,08 % | 20-M-Klasse |
| BB3 (DiT-6) | 20 442 242 | 20,40 M | +0,21 % | 20-M-Klasse |
| **BB4 (U-ViT)** | **21 332 738** | 21,33 M | +0,01 % | 20-M-Klasse (+4,4 % ggü. BB3) |
| **BB5 (MM-DiT)** | **20 288 642** (20,14 M aktiv) | 20,29 M | −0,01 % | 20-M-Klasse (−0,8 % ggü. BB3) |
| **BB6 (Perceiver)** | **19 275 266** | 19,27 M | +0,03 % | 20-M-Klasse (−5,7 % ggü. BB3) |
| **BB7 (ResMLP)** | **12 377 138** | 12,38 M | −0,02 % | bewusst kleiner (~10 M geplant, −39,5 % ggü. BB3) |
| **BB8 (SSM)** | **19 826 306** | 19,83 M | −0,02 % | 20-M-Klasse (−3,0 % ggü. BB3) |

---

## 2. Unabhängige Prüfung von TR1 und TR3b

### 2.1 TR1 (`w8/data.py`, `w8/train_w8.py`) — Code- und Datenprüfung auf `ergodic_dataset_lm_nxi25.db`

- **Voraussetzungen & Guards:** Alle 6 816 Trainingsbahnen der schreibgeschützt geladenen LM-Datenbank liegen strikt im Einheitsquadrat (`min = 0,000980`, `max = 0,999901`, `0/6 816` außerhalb). `p_flip != 0` und dichte Encoder (`DENSE`) werden per `ValueError` abgewiesen (`test_tr1_and_tr3b_guards` bestanden). Ohne Spiegelung ist die Rückfall-Interpolation `(1 − r)·I + r·s·R` mathematisch eine exakte 2D-Ähnlichkeitsabbildung (nicht entartet für `|α| ≤ 5°`).
- **Geometrie von `_bounded_shift`:** Der zulässige Verschiebungsbereich wird je Achse nach dem Jitter über alle geprüften Punkte (alle `nxi = 25` Kontrollpunkte + alle Partikel mit `μ ≥ 1e-3 · μ_max`) als Schnitt mit `[−0,08; +0,08]` bestimmt und einheitlich auf Bahn und Partikel angewendet. Bei leerem Schnitt bleibt die Verschiebung `0` und der Versuch wird abgewiesen.
- **Unabhängige Sonde auf den echten LM-Daten** (30 × 256 = 7 680 Ziehungen, Index-Seed 7, Streams 42, read-only, Vergleich TR1 gegen Baseline-`make_batch` mit identischen Streams):
  - **Reproduktion #53:** `mean_tries = 4,463`, `fallback = 0 / 7 680 (0,00 %)` (Ziel `< 5 %` aus #48 G5 erfüllt), `light_clamped_particles = 633 / 1 966 080 (0,03 %)` aller Partikel.
  - **Neu gemessene Versuchsverteilung (Anteil früher vs. geschrumpfter später Vorschläge):**
    Histogramm `[Rückfall, Versuch 1..8]` = `[0, 1413, 990, 721, 579, 519, 395, 3063, 0]`.
    Insgesamt werden **60,1 % (4 617)** in den regulären Versuchen 1–6 angenommen, **39,9 % (3 063)** erst im **7. Versuch** mit verengter Verteilung (`scale ∈ [0,75; 0,80]`, `rot ∈ ±5°`, bedingte Verschiebung), `0` im 8. Versuch.

| Formfamilie | n | Versuche 1–6 (regulär) | Versuche 7–8 (geschrumpft) | Rückfall | Ø Versuche | Median-Skala TR1 | Median-Skala Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ana_poly` | 1 201 | 83,8 % | 16,2 % | 0,0 % | 3,05 | 0,857 | 1,002 |
| `ana_poly_complex` | 476 | 77,7 % | 22,3 % | 0,0 % | 3,37 | 0,840 | 0,988 |
| `flat` | 2 791 | 47,8 % | **52,2 %** | 0,0 % | 5,18 | **0,811** | 1,016 |
| `glyph` | 1 243 | 70,6 % | 29,4 % | 0,0 % | 3,90 | 0,829 | 0,998 |
| `gmm` | 1 209 | 48,8 % | **51,2 %** | 0,0 % | 5,12 | **0,800** | 0,993 |
| `gmm_complex` | 467 | 48,8 % | **51,2 %** | 0,0 % | 5,07 | **0,804** | 1,002 |
| `organic` | 293 | 72,4 % | 27,6 % | 0,0 % | 3,95 | 0,822 | 1,001 |
| **Gesamt** | **7 680** | **60,1 %** | **39,9 %** | **0,0 %** | **4,46** | – | – |

*(Skala = Bounding-Box-Diagonale der augmentierten Bahn geteilt durch die der Originalbahn.)*

### 2.2 TR3b (`ArcLoss` in `w8/trainer.py`)

- **Formulierung:** Trapezgewichte `(ds_{i-1} + ds_i)/2` (Faktor 2 kürzt sich durch Normierung), `+ 1e-10` gegen Division durch Null, Partikelmasse `clamp_min(0)` normiert durch `clamp_min(1e-8)`, übergeben an denselben debiasten Sinkhorn-Verlust (`diameter=2.0`, `blur=0.05`, `scaling=0.5`) mit `t ** t_power`-Rampe.
- **Guard `G7`:** `sample_mode != 'uniform'` wirft `ValueError` (verhindert doppelte Dichtegewichtung bei Importance Sampling; getestet).
- **Gradientenstabilität (unabhängig geprüft):** Sowohl auf zufälligen Bahnen (`loss = 0,0118`, `grad_finite = True`) als auch auf degenerierten Null-Längen-Segmenten (GF3-artiger Null-Schwanz mit gepinntem Start: `loss = 0,0469`, `0 NaNs`; vollständig konstante Kurve: `loss = 0,0360`, `0 NaNs`) liefert PyTorchs `norm`-Rückwärtspfad endliche Gradienten ohne NaN.

---

## 3. Kategorisierte Befunde

### Blockierend
Keine.

### Wesentlich (Nutzungs- und Deutungsauflagen, kein Neulauf erforderlich)

- **M1 (bestätigt aus #47, BB5):** Gemeinsame Softmax über `L + S` Tokens macht BB5 abhängig von der Partikelzahl `S` (auch im unbedingten CFG-Zweig). Nutzung von BB5 bleibt strikt auf `S = 256` beschränkt (alle Runner erfüllen dies). Bei einer Kombination mit `CE4` (64 Patch-Tokens) wären Training und Test intern konsistent bei 64 Tokens, allerdings mit geändertem Trajektorien-zu-Kontext-Verhältnis.
- **AG-M1 (BB7, Deutungsauflage):** BB7 hat mit 12,38 Mio. Parametern 39 % weniger Kapazität als die 20-Mio.-Klasse und komprimiert zugleich die gesamte Partikelwolke in einen einzigen 384-d-Vektor `c`. Ein schlechteres Q belegt daher nicht isoliert die Notwendigkeit von Token-Cross-Attention ohne Kapazitätsvorbehalt (in `07_architecture_study.md` bereits korrekt erwähnt, muss auch in der Endfassung erhalten bleiben).
- **AG-M2 (BB8, Laufzeit-Deutungsauflage):** Die beobachteten GPU-Kosten (`3,57 s/Update`, `801 ms` für 16 Pfade — rund 8× langsamer als geschätzt) sind Folge der 250 sequentiellen Python-Schleifen-Kernelstarts in reinem PyTorch unter Windows und **nicht** der intrinsischen Effizienz hardwarefusionierter Mamba-Kerne. Bei jedem Zeit- oder Pareto-Vergleich explizit trennen.
- **AG-M3 (TR1, verbindliche Deutungsauflage vor Freigabe):** Die Verwerfungs- und Schrumpfregel verändert die Augmentierungsverteilung massiv und formabhängig: **39,9 %** aller Beispiele — und **51–52 %** bei `flat`, `gmm` und `gmm_complex` — werden im 7. Versuch auf `scale ∈ [0,75; 0,80]` und `rot ∈ ±5°` verengt; die mediane Bahnskala sinkt in allen sieben Familien von ~1,00 auf `0,80–0,86`. Dadurch schrumpft TR1 gerade die randfüllenden `flat`- und Sockel-Dichten (die für frühe Active-Sensing-Runden geschaffen wurden) weg vom Quadratrand. TR1 darf daher **nicht** als isolierte „Ohne-Clamping“-Ablation gedeutet werden, sondern nur als Test des geänderten Gesamtrezepts (wie in `decisions.md` 21.12. 21:37 vorab notiert). Sollte TR1 auf VAL gewinnen und ins Vollbudget kommen, ist im Downstream-Check (RQ1) gezielt zu prüfen, ob die fehlende Randnähe frühe Explorationsrunden verschlechtert.

### Geringfügig / Hinweise (keine Codeänderung während laufender Ketten)

- **AG-m1 (BB5, neu):** In `MMDiTNetwork.blocks[-1].c_stream` bleibt `qkv` ein `Linear(384, 1152)`, obwohl `q[:, :, L:]` verworfen wird. Unabhängig gemessen: `blocks.3.c_stream.qkv.weight[:384]` und `.bias[:384]` (**147 840 Parameter**, 0,73 % von BB5) haben dauerhaft Gradient `0,000e+00` (unter AdamW reiner Decay gegen 0; `blocks.3.c_stream.qkv.weight[384:]` trainiert normal mit `max = 6,60e-2`). Kein Einfluss auf die Vorwärtsnumerik; effektive aktive Parameterzahl von BB5 beträgt `20,14 Mio.` statt `20,29 Mio.`. Nur bereinigen, falls BB5 nach Ende aller Fingerprints neu gebaut wird.
- **AG-m2 (BB5, neu):** Keine QK-Norm (RMSNorm auf Q und K) wie in Esser et al. (2024). In FP32 bei Tiefe 4 und `D = 384` ohne Instabilität bis 13 320 Updates trainiert (`last_loss = 0,725`, `clipped_fraction = 1,0` wie bei allen anderen Backbones). Im Bericht als Abweichung von SD3 vermerken.
- **AG-m3 (TR3b, neu):** `ArcLoss` nutzt Trapezgewichte an den 128 Kurvenpunkten im Sinkhorn-Abstand, während `eval_w8` / `solver_adapters.ergodic_arclen_batch` Mittelpunkt-Quadratur an 127 Segmenten in der Fourier-Basis (`K = 10`) berechnet. Bei glatten Grad-5-B-Splines mit 128 Punkten konvergieren beide gegen dasselbe Bogenlängenmaß; für genaue Methodenbeschreibung im Bericht nennen.
- **AG-m4 (TR1, neu):** `train_w8.augmentation_summary` fasst Versuche 1–6 und 7–8 zusammen (`success_within_eight = 100 %`) und verdeckt den 39,9-%-Anteil geschrumpfter Vorschläge. Da `train_log.jsonl` die genaue Versuchszahl `tries` je Beispiel protokolliert, ist bei der Auswertung eines TR1-Laufs der Anteil `tries >= 7` je Familie direkt aus `train_log.jsonl` mit auszuweisen. Operativer Hinweis: `log_every=1` erzeugt bei TR1 eine `train_log.jsonl` von rund 40 MB je Screening-Lauf (~360 MB bei 119 880 Updates).
- **AG-n1 (BB7, neu):** Unter `start_inpaint=True` erhalten die ersten beiden Ausgangszeilen von `ResMLPNetwork.out_proj` (1 538 Parameter) keinen Gradienten, weil `cfm_loss` Kontrollpunkt 0 ausklammert. Erwartetes Verhalten eines flachen Ausgangskopfes, unkritisch.
- **Bestätigte Hinweise aus #47:** `m1` (BB4 `LayerNorm(2D)` + `n_mid=0` + adaLN statt Zeit-Token), `m2` (BB7 vereinfachtes PMA), `m3` (BB8 Biases, vernachlässigbares Weight-Decay auf `A_log`/`D`), `m4` (BB6 ungecachter Encoder in `cfm_sample`).

---

## 4. Unabhängig ausgeführte Tests und Nachweise

Alle Tests auf CPU ohne Änderung an Projektdateien ausgeführt (frische `--basetemp`-Verzeichnisse unter `%TEMP%`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`):

| Testsuite | Umgebung | Ergebnis | Dauer |
|---|---|---|---|
| `test_w8_backbones.py` | `CUDA_VISIBLE_DEVICES=-1`, `PYTORCH_NVML_BASED_CUDA_CHECK=1` | 28 bestanden, dann bekannter Windows-Zugriffsfehler (`-1073741819`) in Test 29 (`BB8` backward) | – |
| `test_w8_backbones.py` | **unmaskiert, `device='cpu'` im Test** | **29 bestanden**, Exit 0 | 125,35 s |
| `test_w8_variants.py` | `CUDA_VISIBLE_DEVICES=-1`, `PYTORCH_NVML_BASED_CUDA_CHECK=1` | **35 bestanden**, Exit 0 | 17,43 s |
| `test_w8_system.py` | wie oben | **2 bestanden**, Exit 0 | 2,74 s |
| `test_w8_wta.py` | wie oben | **18 bestanden**, Exit 0 | 10,15 s |
| `test_w8_cli.py` | unmaskiert, `device='cpu'` | **15 bestanden**, Exit 0 | 128,78 s |
| `test_w8_harness.py` | unmaskiert, `device='cpu'` | **16 bestanden**, Exit 0 | 15,49 s |
| `test_w8_eval.py` | unmaskiert, `device='cpu'` | **5 bestanden**, Exit 0 | 81,89 s |
| `test_w8_axis.py` | unmaskiert, `device='cpu'` | **14 bestanden**, Exit 0 | 11,00 s |
| `test_w8_screen_summary.py` | unmaskiert, `device='cpu'` | **3 bestanden**, Exit 0 | 5,75 s |
| `test_w8_screen_sensitivity.py` | unmaskiert, `device='cpu'` | **5 bestanden**, Exit 0 | 3,71 s |
| `test_w8_intervals.py` | unmaskiert, `device='cpu'` | **2 bestanden**, Exit 0 | 4,97 s |
| **Gesamt (11 Testdateien)** | | **144 / 144 bestanden** | |

Unabhängige Sonden (nicht versionierte Einmalskripte im Scratch-Ordner, streng nur lesend auf `ergodic_dataset_lm_nxi25.db`):
1. Parameterzählung BB0–BB8, Schritt-0..4-Gradientenfluss und Zeilen-Audit BB4–BB8, explizite Prüfung von `BB5.blocks[-1].c_stream.qkv[:384]` sowie `ArcLoss`-Gradientenprüfung auf Null-Längen-Segmenten.
2. Vollständige TR1-Sonde (6 816 Trainingsbahnen + 30 × 256 Ziehungen mit Seed 7 / Streams 42) mit Messung des Anteils später geschrumpfter Vorschläge (`tries >= 7`) und der realisierten medianen Skalierung je Formfamilie gegenüber der Baseline.
