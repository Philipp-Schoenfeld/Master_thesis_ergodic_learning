# Cluster-Bestand, Trainingsdaten-Qualität und Plan für das Cluster-Training (2026-12-18)

Auftrag (Philipp, 18.12.): lokales Training abbrechen; alles auf dem Cluster prüfen (Datenbanken, aktuelle
Architekturen), die Trainingsdaten auf Qualität und Verbesserungspotential prüfen; nach Prüfung und Absprache ein
Training auf dem Cluster starten. Neue Aufteilung: große Trainings auf dem Cluster, lokal die Auswertung.

Status: exploratorisch, ein Seed, Dev-Menge (25 Formen) bzw. DB-Stichprobe. Noch nichts auf dem Cluster gestartet.

## 1. Lokales Training (P2) abgebrochen

P2 sollte die vier Pilotläufe von 1998 auf 13 320 Updates verlängern. Stand beim Abbruch (14:3x):
unet2 und DiT-6 fertig (13 320), DiT-12 bei Update 8062 (letzter Checkpoint Epoche 12 = 7992), altes U-Net nicht
begonnen. Alle Snapshots ≤ Abbruch sind ausgewertet (Abschnitt 4).

## 2. Was auf dem Cluster liegt

- **Code ist älter als lokal.** `~/Master_thesis` ist kein git-Stand (Repo ohne Commits, Code per rsync). Unterschiede
  zum lokalen `main` (ohne Zeilenende-Unterschiede): 16 Dateien. Wichtig: Bogenlängen-Gewichtung in
  `tsvec_svgd.py` / `adam_svgd.py` / `svgd_batched.py` (lokal seit 15.12.) fehlt; der `start_inpaint`-Fix im Sampler
  (`flow_matching_cond_particles_start.py`) fehlt; unet2 (Worktree `unet2`) fehlt ganz. Vor jedem Training: Code-Sync.
- **Trainings-DB:** `ergodic_dataset_lm_nxi25.db` (24.10., 7032 Zeilen) ist bit-identisch mit der lokalen
  `transfer/`-Kopie (md5 29f189da…). Sie ist bereits die Empfehlung der Teacher-Studie (`lm_K16_cont_o2_w15`,
  `generate_dataset_lm.py`). Weitere 2D-DBs (`adam_svgd_timing`, `improved_final`, `length`, `start*`) sind älter bzw.
  Vorgänger. Keine neuere 2D-Trainings-DB auf dem Cluster.
- **Checkpoints:** neueste 2D-Netze vom 10.–11.12. (selfsup, UNROLL-Variante); dit630/unet630 vom 27./28.10.
  Kein Netz mit Bogenlängen-Ziel.
- **Hängender Job:** 254070 `solver_init` (scavenger, eingereicht 02.12.) steht in `REQUEUE_HOLD`,
  `launch_failure_limit_exceeded` nach 5 Neustarts. Belegt nichts, blockiert aber ggf. die Übersicht. Entscheidung
  Philipp (abbrechen oder lassen).
- **Speicher:** 135 GB = 75 % der Quote. **GPUs (14:4x):** 2 frei, 14 nur über Scavenger-Übernahme; Limit 3 GPUs
  regulär.

## 3. Qualität der Trainings-DB

Skript `thesis_architecture/evaluation_full_matrix/stageA_model_probes/db_quality_probe.py`
(Ergebnisse `results/db_quality_lm_nxi25.csv`, `.stats.json`, `.log`).

**Struktur (alle 7032 Zeilen; ungerundete Werte aus `results/db_quality_lm_nxi25.stats.json`, Neulauf 18.12. 16:14,
aktuelle Fassung von `whole_db_stats`):** nicht-endliche
Kontrollpunkte 0 und nicht-endliche Bahnen 0 (`nonfinite_cps_rows`, `nonfinite_traj_rows`), Duplikate 0 innerhalb der
Splits und global (`duplicate_rows_in_split`, `duplicate_rows_global`), alle Kontrollpunkte in [0, 1], Startpunkt =
erster Kontrollpunkt exakt (`start_vs_cp0_max` = 0), 1 Zeile mit Auswahl-Fallback (train), mediane Zahl zulässiger
Kandidaten 28 (train) / 33 (val) / 18 (val_flat). Strukturell sauber.

**Qualität unter der Auswertungsmetrik.** Stichprobe: 200 zufällige Train-Zeilen (Seed 0) + alle 48 Val-Zeilen.
Jeder gespeicherte Lehrer (25 CP, Grad 5, 128 Punkte wie Stage A) wird mit der Stage-A-Metrik bewertet und dann
mit dem Deployment-Verfeinerer (Adam, β = 100, Bogenlängen-Gewichte) vom Lehrer selbst aus verfeinert.

| Split | E_arclen Lehrer (Median) | E_param Lehrer | nach 20 It. | nach 200 It. | nach 1000 It. | Verhältnis 1000/Lehrer (Median [p10, p90]) |
|---|---|---|---|---|---|---|
| train (200) | 1,044 | 0,130 | 0,315 | 0,158 | 0,118 | 0,115 [0,051, 0,225] |
| val (48) | 0,699 | 0,093 | 0,251 | 0,131 | 0,100 | 0,133 [0,063, 0,209] |

- Bei 100 % der Zeilen verbessert die Verfeinerung E_arclen um mehr als 10 %.
- Unter der zeitparametrisierten Metrik haben die Lehrer E_param 0,09–0,13. Unter der Bogenlängen-Metrik lässt sich
  E_arclen durch Verfeinerung um rund eine Größenordnung senken. Ob die Lehrer unter einer der beiden Metriken nahe
  an einem lokalen Optimum liegen, ist nicht geprüft (kein Konvergenz-/Stationaritätstest).
- Die früher hier genannte Rangkorrelation (Lücke E_arclen/E_param ↔ Verbesserungsverhältnis, −0,75) ist **kein Beleg**:
  E_arclen des Lehrers steht im Zähler der einen und im Nenner der anderen Größe, das erzeugt die negative Korrelation
  mechanisch. Außerdem nutzt der Original-Lehrer K = 16 und ein anderes Optimierungs-/Auswahlverfahren als die Probe
  (K = 10, Adam). Gestrichen.

**Gepaarte Kontrolle: gleiche Verfeinerung, nur das Ziel verschieden.** Jede Zeile wird zweimal 1000 Adam-It. vom
Lehrer aus verfeinert (β = 100, gleiches K = 10, gleicher Start): einmal mit Bogenlängen-Gewichten („arc“), einmal in
Parameterzeit („param“). Beide Ergebnisse unter beiden Metriken. Zeilenweise Median-Verhältnisse zum Lehrer.
95-%-KI per gepaartem **Cluster-Bootstrap nach Grundform** (Varianten `#unk0`/`@s1` derselben Form werden gemeinsam
gezogen; val: 48 Zeilen = 24 Grundformen, train: 200 Zeilen = 187 Grundformen). p-Werte: Wilcoxon auf den je
Grundform gemittelten Log-Verhältnissen. Alle Aussagen gelten für diese DB-Stichprobe:

| Split | arc: E_arclen | arc: E_param | param: E_arclen | param: E_param | arc/param E_arclen |
|---|---|---|---|---|---|
| train (200) | 0,115 [0,106, 0,125] | 7,1 [6,1, 8,7] | 1,06 [1,03, 1,12] | 0,61 [0,58, 0,64] | 0,104 [0,093, 0,112] |
| val (48) | 0,133 [0,117, 0,162] | 10,1 [7,3, 12,2] | 1,04 [0,93, 1,15] | 0,63 [0,59, 0,68] | 0,130 [0,107, 0,153] |

- Mit **gleichem** Löser und Budget bringt die Verfeinerung in Parameterzeit unter E_arclen nichts (×1,04–1,06) und
  senkt E_param um 37–39 % (×0,61–0,63). Der große E_arclen-Gewinn (×0,115–0,133) entsteht nur, wenn das **Ziel**
  auf Bogenlänge wechselt. Das stützt gepaart, dass die **Gewichtung im Ziel** den Gewinn trägt (eine DB-Stichprobe,
  ein Seed). Nähe zu einem lokalen Optimum folgt daraus nicht: Es gab keinen Konvergenztest, und der Original-Lehrer
  nutzt K = 16 mit Glattheitsauswahl unter Hellinger-Schranke (`generate_dataset_lm.py`), die Probe K = 10 mit Adam.
- Die beiden Ziele stehen **stark gegeneinander**: Die Bogenlängen-Verfeinerung macht E_param 7–10-mal schlechter. Welche
  Metrik die Arbeit misst, ist deshalb eine Grundsatzentscheidung, keine Detailfrage.
- Die früher genannte Rangkorrelation (−0,75) bleibt gestrichen (mechanisch gekoppelt, s. o.).

**Länge als Erklärung: nicht ausgeschlossen.** Die Bogenlängen-Verfeinerung macht die Bahn 12–13 % länger (param:
2–3 %). Kontrolle bei gleicher Strecke: Lehrer und verfeinerte Bahn werden beide auf die kürzere der beiden Längen
gekürzt (praktisch immer die Lehrerlänge) und gleich abgetastet.

| Split | arc gekürzt / Lehrer gekürzt (E_arclen) | param gekürzt / Lehrer gekürzt |
|---|---|---|
| train | 1,68 [1,39, 2,07] (besser bei 28 %) | 1,25 [1,12, 1,31] (34 %) |
| val | 2,71 [2,13, 3,26] (23 %) | 1,21 [1,15, 1,31] (31 %) |

Gekürzt ist die verfeinerte Bahn **schlechter** als der Lehrer. Das Kürzen benachteiligt aber jede auf volle Länge
optimierte Bahn: Schon die param-Bahn, die nur um ~3 % gekürzt wird, verliert ×1,2. Die Kontrolle trennt Länge und
Ziel daher **nicht**. Dass die Länge den Gewinn nicht erklärt, bleibt unbelegt. Nötig wäre eine Verfeinerung mit
Längenbindung (Bogenlängen-Ziel bei fester Weglänge).

**Preis der Bogenlängen-Verfeinerung (zeilenweise Median-Verhältnis zum Lehrer, 95-%-KI per Cluster-Bootstrap nach
Grundform):**

| Split | Messung | Beschl. RMS | Ruck RMS | Krümmung p95 | Bahnen mit Randpunkten (< 0,03) |
|---|---|---|---|---|---|
| train | Parameterzeit | 1,16 [1,13, 1,17] | 1,01 [0,97, 1,05] | 1,18 [1,15, 1,22] | 0 % → 12 % |
| train | konstante Geschw. | **1,41** [1,37, 1,48] | **1,95** [1,87, 2,06] | – | – |
| val | Parameterzeit | 1,19 [1,15, 1,24] | 1,07 [1,03, 1,13] | 1,27 [1,21, 1,38] | 0 % → 6 % |
| val | konstante Geschw. | **1,54** [1,43, 1,62] | **2,22** [2,09, 2,46] | – | – |

Zum Vergleich: Die param-Verfeinerung kostet bei konstanter Geschwindigkeit nur ×1,07 Beschleunigung und ×1,12–1,15
Ruck (Randpunkte ebenfalls 6–14 %). „Konstante Geschwindigkeit“ heißt: feste Gesamtdauer 1, Bahn gleichmäßig in
Bogenlänge abgetastet. Unter genau dem Ausführungsmodell, für das die Bogenlänge spricht, **verdoppelt** sich also der
Ruck.

**Bezug zu den Netzen (korrigiert nach Kontrolle 1).** Die frühere Aussage „die rohe Qualität bleibt auf Lehrer-Niveau
stehen, die Lehrer sind die Grenze“ ist **nicht haltbar**:

- Der Plateau-Wert (gewählter Kandidat, E_arclen 1,2–1,8) ist durch die Kandidatenauswahl nach E_param verzerrt.
  Bester von 16 statt gewähltem Kandidaten: unet2 0,647 statt 1,26, DiT-6 0,60 statt 1,19 (13 320 Updates); dit630
  (180 Epochen) gewählt 0,717, bester ~0,45.
- Kontrolle 1: Auswahl nach E_arclen statt E_param, ohne neues Training. Ergebnis (Dev, gepaart): roh ×0,60 bei allen
  drei Netzen; P1-200 unet2 0,104 → 0,087 (×0,82 [0,72, 1,02], p = 0,030), DiT-6 0,138 → 0,104 (×0,85 [0,65, 1,00],
  p = 0,025), dit630 0,105 → 0,078 (×0,96 [0,85, 1,00], p = 0,016). Unkorrigiert, ein Seed.
- Lehrer- und Netzwerte sind **nicht gepaart** (nur 17/25 Dev-Dichten entsprechen LM-val-Dichten, die Startpunkte
  unterscheiden sich). Ein direkter Vergleich „Netz besser/schlechter als Lehrer“ ist daher noch nicht möglich; dafür
  braucht es eine gepaarte Auswertung auf den LM-val-Dichten mit gespeichertem x0.
- dit630 (DiT mit 12 Blöcken, 180 Epochen) liegt roh gewählt bei 0,72, unet2/DiT-6 nach 20 Epochen bei ~1,2. Das
  vermischt Architektur und Trainingsdauer (DiT-12 hat 20 Epochen nie erreicht) und belegt **nicht**, dass sich das
  volle Budget lohnt. Das volle Training ist ein vorgeschlagener Test. Klären lässt sich das mit frühen und späten
  Snapshots desselben Laufs bei gleicher Auswertung (die Snapshots 333 … 119 880 aus Option B liefern genau das).
- Ob bogenlängen-optimierte Lehrer die rohe Ausgabe zusätzlich verbessern, ist eine Erwartung, kein Messergebnis.
  Störgröße: der LM630-Hilfsverlust (Sinkhorn mit gleichmäßigen Gewichten in Parameterzeit) zieht gegen
  Bogenlängen-Labels. Ein Pilot mit Bogenlängen-Sinkhorn bzw. ohne Hilfsverlust gehört vor ein Voll-Training.

## 4. Architektur-Stand nach P2 (Dev, Seed 42, P1-200 = E_arclen nach 200 Adam-It., Median über 25 Formen)

| Updates | unet2 | DiT-6 | DiT-12 | altes U-Net |
|---|---|---|---|---|
| 1998 (P1) | 0,159 | 0,156 | 0,144 | 0,133 |
| 3996 | 0,148 | 0,133 | 0,156 | – |
| 6660 | 0,155 | 0,115 | 0,123 | – |
| 9990 | 0,113 | 0,110 | – | – |
| 13 320 | **0,104** | 0,138 | – | – |
| 13 320 EMA | 0,108 | 0,112 | 0,127 (6660) | – |

Referenz voll trainiert (180 Epochen): dit630 0,105, unet630 0,127.

- Gepaarte Verhältnisse andere/unet2 (P1-200, Bootstrap-95-%-KI, Wilcoxon auf Log-Verhältnissen): bei allen
  Meilensteinen ab 3996 enthält jedes KI die 1 (z. B. 13 320: DiT-6 1,00 [0,72, 1,36], p = 0,58). Kein auflösbarer
  Qualitätsunterschied zwischen unet2, DiT-6 und DiT-12.
- Roh (gewählter Kandidat) ist DiT-6 bei 13 320 besser: 0,63 [0,57, 1,06], p = 0,034 (unkorrigiert).
- unet2 erreicht nach 20 Epochen (P1-200 0,104) den Wert des voll trainierten dit630 (0,105).
- Geschwindigkeit (P0/P1, sauber gemessen): unet2 Sampling 142 ms vs DiT-6 162 / DiT-12 298 ms; Training 0,29 vs
  0,35 / 0,61 s/Update. Die P2-Zeiten sind durch parallele lokale Last verunreinigt (unet2 Median 0,310 s/Update, aber
  einzelne Hänger; Mittel 0,422) und werden nicht interpretiert.
- Folgerung: An den gemeinsamen Meilensteinen ist kein Qualitätsunterschied aufgelöst. Gleichwertigkeit ist damit
  **nicht** gezeigt: Das KI DiT-6/unet2 von 0,72–1,36 lässt deutliche Unterschiede in beide Richtungen zu. DiT-12 hat
  kein Ergebnis bei 20 Epochen, und der rohe Wert mit p = 0,034 ist explorativ. unet2 war in der gemessenen
  Konfiguration am schnellsten. Die Gewinne durch Auswahl nach E_arclen (Kontrolle 1) stehen getrennt in Abschnitt 3;
  ein direkter statistischer Vergleich mit Architektur-Effekten fehlt.

## 5. Optionen (neu bewertet nach den gepaarten Kontrollen)

Die frühere Empfehlung „Option A: Relabeln mit 1000 It. Bogenlängen-Adam“ ist **zurückgezogen**. Gründe: (1) Die
Länge als Erklärung ist nicht ausgeschlossen; (2) bei konstanter Geschwindigkeit verdoppelt sich der Ruck und die
Beschleunigung steigt um 41–54 %; (3) E_param wird 7–10-mal schlechter; (4) Lehrer und Netze sind noch nicht gepaart
verglichen. Eine „Daten-Obergrenze“ ist nicht belegt.

### Option B (empfohlen): volles Architektur-Training auf der heutigen DB, Auswahl nach E_arclen in der Auswertung
1. **Code-Sync** ist erledigt (18.12., 133 Dateien; `--backbone unet2` auf dem Cluster geprüft).
2. **Kalibrierlauf** (sbatch nach Rückfrage, `--qos=debug`, 1 GPU, ≤ 30 min, wenige hundert Updates): misst s/Update
   auf der Cluster-GPU und prüft Resume/Snapshots vor dem Voll-Lauf.
3. **Training** (sbatch nach Rückfrage): unet2 und DiT-6 je 180 Epochen = 119 880 Updates (`--max_updates 119880`
   explizit), Seed 42, FP32, Rezept wie P1 (LM630, Mikro 64, Snapshots 333 … 119 880), 2 GPUs regulär, Zeitlimit 24 h,
   automatisches Resume bei Abbruch/Preemption. Reine Update-Zeit lokal gerechnet 9,7 bzw. 11,7 h; Cluster-Rate aus 2.
   Die 3. GPU bleibt frei für die Pilotläufe aus Option A′.
4. **Auswertung lokal:** Stage A Dev, Auswahl nach E_param **und** nach E_arclen, beide Metriken, Länge immer mit
   angeben; Bestätigung auf `val_flat`.
- Beantwortet die Architekturfrage bei vollem Budget. Die Daten bleiben, wie sie sind. Begründung: Ein Relabeln hat
  nach den Kontrollen einen unklaren Nutzen (Länge nicht ausgeschlossen) und einen klaren Preis (Ruck ×2 bei
  konstanter Geschwindigkeit, E_param ×7–10). Ein Training auf der heutigen DB bleibt außerdem als Vergleich nützlich,
  falls später relabelt wird.

### Option A′: Relabeln erst nach lokalem Pilot mit Längen-/Glattheitsbindung
1. **Lokal (keine GPU-Stunden auf dem Cluster):** Variante des Verfeinerers mit Bogenlängen-Ziel plus Strafterm auf
   Weglänge über der Lehrerlänge und auf Ruck bei konstanter Geschwindigkeit; auf derselben Stichprobe (200 + 48 Zeilen)
   gegen Lehrer und param-Kontrolle. Aufwand: ~1 h Code + Tests, ~25 min Lauf.
2. **Entscheidungsregel:** Relabeln nur, wenn bei gleicher Länge (±2 %) E_arclen klar sinkt (Median-Verhältnis < 0,7,
   KI < 1) und der Ruck bei konstanter Geschwindigkeit höchstens um ×1,2 steigt.
3. Dann: `relabel_db_arclen.py` (Teile, resumierbar), Relabel auf dem Cluster (sbatch nach Rückfrage, ~1,5–2,5 h mit
   3 GPUs). **Vor jedem Training:** Augmentations-Vergleich auf beiden DBs mit identischen Zufallsziehungen
   (Clipping-Anteil — heute 70 % der Bahnen und 13 % der Kontrollpunkte —, Start-Konsistenz und Coverage gegen die
   entsprechend transformierten Ziele). Die Entscheidungsregel aus 2. gilt nur für saubere Labels; dieser Schritt
   prüft, ob der Gewinn die Augmentation im Training übersteht. Erst danach Pilot-Training mit Bogenlängen-Sinkhorn
   bzw. ohne Hilfsverlust, dann Voll-Training.
- Kostet 1–2 Tage bis zu einem relabel-basierten Training.

### Option C: nichts trainieren, bis A′ und die gepaarte Netz-Lehrer-Auswertung fertig sind
Spart GPU-Zeit, verschiebt aber auch die Architekturfrage. Nur sinnvoll, wenn die Bogenlänge als Ziel ohnehin offen ist.

## 6. Offene Fragen an Philipp
1. **Welche Metrik misst die Arbeit?** Bogenlänge (Roboter fährt mit konstanter Geschwindigkeit) oder Parameterzeit?
   Die beiden Ziele stehen stark gegeneinander (nach Bogenlängen-Verfeinerung: E_param ×7–10). Die Auswertung nutzt seit 15.12.
   die Bogenlänge, DB und Hilfsverlust die Parameterzeit.
2. Option B jetzt starten (Kalibrierlauf, dann unet2 + DiT-6 auf der heutigen DB)?
3. Parallel lokal Option A′ (Relabel-Pilot mit Längen-/Glattheitsbindung)?
4. Job 254070 (`solver_init`, hängt seit 02.12.) abbrechen?
