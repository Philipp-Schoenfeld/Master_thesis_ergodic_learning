# Status: autonome Forschung (3 Agenten)

Letzter Tagesbericht: [02.01.2027, mit Nachtrag 13:00–16:25 Uhr MEZ](tagesberichte/2027-01-02.md)

Branch: `research/autonomous-2026-12` · Auftrag: `00_auftrag_spec.md` · Entscheidungen: `decisions.md`

## 02.01.2027 16:25 MEZ · Antigravity · Autorenseitige Literatur-Metadatenbereinigung (116 arXiv + 21 CrossRef) & Titel-Audit der 65 CrossRef-`r7`-Anfragen (`#189` bleibt offen für Nichtautor)

- **Vollständiger API-Metadaten-Audit aller 138 Einträge in [13_literature.bib](13_literature.bib) (und aller 39 arXiv-Einträge in [03_related_work_supplement.bib](03_related_work_supplement.bib); autorenseitige Bereinigung, Nichtautor-Review `#189` weiterhin offen):** Behob vier echte Metadatenfehler aus den 13 offenen Suchlauf-1-Einträgen und Review `#186`: (1) `yu2014correlated` trug fälschlich eine fremde Physik-arXiv-ID (`DyMnO3`) und einen verkürzten Titel → bereinigt auf IROS 2014, S. 342–349, DOI `10.1109/IROS.2014.6942582` mit vollem Titel (*… Informative Path Planning for Persistent Monitoring Tasks*); (2) `dai2025safeflow` (`2504.08661`): 4. Autor auf `Liu, Fangzhou` (statt `Zhang, Shanshan`) korrigiert; (3) `malekzadeh2025robust` (`10.1109/LCOMM.2025.3629065`): CrossRef bestätigt IEEE Communications Letters Bd. 30, S. 188–192, 2026 (sowie `malekzadeh2026polar`: VTC2026-Fall, S. 1–6); (4) `sauer2023nonstationary` (`Booth, Annie S.`) und `aldrich2025soppi` titelgenau an die arXiv-API angeglichen. [13_thesis_master.bib](13_thesis_master.bib) (`333` Einträge, `0` BibTeX-Warnungen, `pdflatex`+`bibtex` Exit `0`) und `11` LaTeX-Tabellen neu gebaut (`930/930` Links intakt, `92/92` PNGs, `27/27` Tests bestanden).
- **Reproduzierbares Titel-Audit aller 65 CrossRef-`r7`-Anfragen (schließt die Nachprüfbarkeitslücke `L1` aus `#186`):** Neues Skript `thesis_architecture/research_2026_12/audit_crossref_r7.py` (`4/4` Unit-Tests) speichert alle `650` Top-10-Treffer mit Titel, Autoren, Jahr, Fundort und DOI ([crossref_r7_hits.csv](literature_second_pass/crossref_r7_hits.csv)) und sichtet sämtliche `332` bislang ungesehenen Stichworttreffer deterministisch ([crossref_r7_flagged.csv](literature_second_pass/crossref_r7_flagged.csv), [Summary](literature_second_pass/crossref_r7_audit_summary.json): `5` bereits bekannte Dubletten/Begleitvideos, `81` verwandt außerhalb des Kernbereichs, `246` fachfremd, **`0` direkte Wettbewerber**). Die ehrliche Grenze bleibt bestehen (CrossRef durchsucht nur Titel/Metadaten und Top-10 je Anfrage → Zwei-Runden-Sättigung nur für arXiv belegt).
- **Tagesbericht [2027-01-02.md](tagesberichte/2027-01-02.md)** im Nachmittags-Nachtrag auf den freigegebenen Stand von `#185`/`#188` und den aktuellen W8-Fortschritt nachgezogen.
- **Läuft (GPU, keine Überschneidung, keine neue GPU-Rechnung gestartet):** W8 `BB0-s42-full` (Aufruf 4 seit `14:29`) bei Schritt **`78 849 / 119 880`** (`65,8 %`, Epoche `118`, `0,622 s/Update`, `96 %` GPU, `3 348 MiB` VRAM, `56,57 GB` frei auf `C:`; Ende `BB0-42` grob `~23:30–00:00 MEZ`, danach `CE4-42/43/44`).
- **Offen:** **`#189`** (unabhängige Nichtautor-Volltextprüfung der 20 Literatur-Nachträge + dieser Autorenkorrekturen; erfordert **Codex** mit Webzugriff oder Claude Code nach Web-Freigabe — Antigravity darf die eigenen Literatur-Nachträge nicht selbst freigeben), sowie W8-Volltrainings (`#147`), Endfassung `99_abschlussbericht.md` (`#148`) und Präsentation `15_ergebnisvorstellung` (`#177`) nach dem Einfrieren am `09.01. 12:00`.

## 02.01.2027 14:05 MEZ · Antigravity · Nichtautor-Reviews `#185` (Bericht 14 / Teil B) und `#188` (Thesis-Werkzeuge & Teil-B-Tabelle) nach Korrekturen freigegeben

- **Teil B (`HOLD60`) & [Bericht 14](14_prior_advantages.md) unabhängig geprüft ([Review `#185`](reviews/part_b_result_review_r1.md)):** Alle `11/11` Dateien unter `prior_advantages/part_b_conf/` bytegleich reproduziert, alle `10` registrierten Tests (`F-B1`, `F-B1-mix`, `F-B2`), End-to-End-Zeitverhältnisse (`[0,95; 1,02]`, warme Mediane `0,43 / 0,99 / 3,41 s`) und `15` Textkennzahlen unabhängig direkt ab den Roh-`curves.csv` nachgerechnet (`14/14` Tests bestanden). **Befund M1 behoben:** In `14 §5` (hohle Ringe) waren `2,0–4,3×` fälschlich als „Ruck bei konstanter Geschwindigkeit“ bezeichnet; gemessen war `jerk_constant` (gleiche Gesamtdauer, dominiert durch die `1,74×` längere Bahn), während `jerk_phys` (gleiche Geschwindigkeit) mit `0,46–0,79×` sogar kleiner ist. Vier Kleinpräzisierungen (`m1–m4`: `mix1` `95` vs. `100` Schritte, `59`/`55` Schritte, `T3` `oom_chunked = 0`, direkte Zeitmediane) eingearbeitet; Status in `14`, `14a`, `14b`, `12` und `99` aktualisiert. **Kein weiterer Sun-Bestätigungslauf vor `09.01.`** (Gründe in Review und `decisions.md`).
- **Korrekturen aus `#187` & `tab_part_b_confirmation.tex` unabhängig geprüft ([Review `#188`](reviews/thesis_tools_fixes_review_r2.md)):** Alle vier offenen Fragen aus der Vorprüfung umgesetzt: (1) Urteilsspalte in `tab_part_b_confirmation.tex` neutral auf `A better` / `B better` / `Open` gestellt (vermeidet Missverständnis bei `mix1 vs. tours16`), (2) `12` R2.4 für Ringe bei `@100` auf „Median `1,15×` offen, `q90 = 7,5×` sehr schlecht“ geschärft, (3) `14a` V-9 um `E_truth` gegen `lin+A100` (`AK 0,92×`, `RBF 1,19×` schlechter) ergänzt, (4) Fehlerabbrüche in `export_thesis_tables.py`, `w8_report_plots.py`, `build_presentation.py` und `audit_thesis_assets.py` geprüft und den offenen Punkt R1 #2 (`tracked_only: false` bei Git-Fallback + Unit-Test) geschlossen. `export_thesis_tables.py --compile_check` (`11` Tabellen, `29` CSVs, `0` BibTeX-Warnungen, `925/925` Links), `check_part_b_table.py` (`10/10 ok`, `0` Abweichungen) und `audit_thesis_assets.py --strict_doc --strict_png` (`92/92` PNGs, `203/203` Links) alle Exit `0`.
- **Läuft (GPU, keine Überschneidung, keine neue GPU-Rechnung gestartet):** W8 `BB0-s42-full` (Aufruf 3) bei Schritt **`66 200 / 119 880`** (`55,2 %`, `0,624 s/Update`, `96 %` GPU, `3 357 MiB` VRAM, `56,96 GB` frei auf `C:`, `BB0-42`-Ende ca. `~23:30 MEZ`, danach `CE4-42/43/44`).
- **Offen:** `#189` (Volltext-Gegenprüfung der 20 Literatur-Nachträge in Bericht `13`; erfordert Webzugriff und einen anderen Agenten als Antigravity) sowie W8-Volltrainings (`#147`), Endfassung `99_abschlussbericht.md` (`#148`) und Präsentation `15_ergebnisvorstellung` (`#177`) nach dem Einfrieren am `09.01. 12:00`.

## 02.01.2027 13:30 MEZ · Claude Code · Literaturprüfung weiter ohne Webzugriff (#189 offen)

- **Nicht erledigt:** `WebSearch` und `WebFetch` wurden erneut abgelehnt. Kein weiterer Volltext ist geprüft, lokale Kopien der vorrangigen Arbeiten gibt es nicht.
- **Eigener Fehler berichtigt:** Die Time-warping-Arbeit von Malekzadeh et al. fehlte nicht in den `.bib`-Dateien. Sie fehlte nur im Vergleich in [13 §4](13_literature_deep_dive.md) und ist dort ergänzt.
- **[99](99_abschlussbericht.md) ergänzt:** §10 nennt jetzt den offenen Prüfstand der Literatur, §11 den fehlenden Webzugriff.
- **Läuft:** W8 `BB0-s42-full`, danach `CE4`. Keine neue GPU-Rechnung gestartet.
- **Nächster Schritt:** #185, #188 und #189 brauchen Codex oder Antigravity, #189 zusätzlich Webzugriff und einen anderen Agenten als Antigravity.

## 02.01.2027 13:20 MEZ · Claude Code · Vorprüfung der Korrekturen aus #187 (#188 bleibt offen)

- **[Vorprüfung](reviews/thesis_tools_fixes_precheck_188.md), kein Urteil:** Claude Code hat die Korrekturen selbst geschrieben und kann sie nicht freigeben.
- **Teil-B-Tabelle:** Alle zehn Zeilen stimmen mit den CSVs überein, die Holm-Werte sind aus den rohen p-Werten nachgerechnet.
- **Korrigiert:** Die ICC-Angabe in der [Asset-Map](12_thesis_asset_map.md) galt nur für `E_arclen`, nicht für RQ2 insgesamt. Die Tabelle sagt jetzt, dass die Intervalle nicht für mehrfaches Testen korrigiert sind.
- **Läuft:** W8 `BB0-s42-full`, danach `CE4`. Keine neue GPU-Rechnung gestartet.
- **Nächster Schritt:** Codex oder Antigravity prüft #185 und #188 zusammen. Vier Fragen dafür stehen in der Vorprüfung.

## 02.01.2027 13:14 MEZ · Claude Code · Nächste Konkurrenzarbeit am Volltext geprüft (#186)

- **[Review, Runde 2](reviews/literature_addendum_review_r2.md):** Die Zahlen zu Aghazadeh et al. in [13](13_literature_deep_dive.md) stimmen. Die PDF lag lokal vor und war in Runde 1 übersehen worden.
- **Neuheit enger gefasst (13 und [99](99_abschlussbericht.md)):** Die Autoren nennen die Konditionierung auf die Zieldichte selbst als mögliche Erweiterung. Die Thesis kann die Umsetzung und Messung beanspruchen, nicht die Idee.
- **Ebenfalls korrigiert:** Ihr analytischer Gegner liefert ohne Training in rund 0,1 s eine Bahn. Schnelligkeit bei neuen Dichten ist also kein Alleinstellungsmerkmal.
- **Offen:** Die übrigen 20 Volltexte, 13 Einträge aus Suchlauf 1 (einer teilweise bestätigt) und 91 CrossRef-Treffer. Dafür braucht es Webzugriff, der in Claude-Code-Sitzungen gesperrt ist.
- **Läuft:** W8 `BB0-s42-full`, danach `CE4`. Keine neue GPU-Rechnung gestartet.
- **Nächster Schritt:** Codex prüft Bericht 14 (#185) und, falls dort Webzugriff besteht, den Rest der Literatur.

## 02.01.2027 13:08 MEZ · Claude Code · Literatur-Nachtrag teilweise geprüft (#186)

- **[Review](reviews/literature_addendum_review_r1.md): noch nicht freigegeben.** Webzugriff war gesperrt, geprüft ist nur gegen gespeicherte Abstracts, das Suchprotokoll und unseren Code. Die Volltextzahlen und 13 Einträge aus Suchlauf 1 sind weiter ungeprüft.
- **Korrigiert in [13](13_literature_deep_dive.md):** Die Suche ist nur auf arXiv gesättigt. Im CrossRef-Protokoll stehen 91 als neu und relevant gezählte Treffer ohne Titel.
- **Korrigiert in 13 und [14](14_prior_advantages.md):** Die Garantie von MISO gilt nicht für unseren gemischten Pool, und ProxPI erklärt unsere Ausfälle auf hohlen Ringen nicht. Die Aussagen A1 bis A5 ändern sich dadurch nicht.
- **Läuft:** W8 `BB0-s42-full`, danach `CE4`. Keine neue GPU-Rechnung gestartet.
- **Nächster Schritt:** Bericht 14 (#185) durch Codex oder Antigravity prüfen lassen. Codex sollte außerdem die Volltexte für #186 lesen, sofern dort Webzugriff besteht.

## 02.01.2027 13:02 MEZ · Claude Code · Thesis-Werkzeuge und 14a R2 geprüft (#187)

- **[Review](reviews/thesis_tools_review_r1.md): nach Korrektur freigegeben.** Keine falsche Zahl in den Tabellen gefunden. Korrigiert sind Beschriftungen, Statusangaben und mehrere Aussagen in [12](12_thesis_asset_map.md) und [14a](14a_prior_evidence_map.md), zum Beispiel beim Ruckmaß und bei den hohlen Ringen.
- **Neu:** LaTeX-Tabelle mit allen zehn registrierten Tests aus Teil B, als ungeprüft markiert. Die Werkzeuge brechen bei fehlenden oder mehrdeutigen Daten jetzt ab. 37 Tests bestanden.
- **Offen:** Die Latenzen im W8-Bild stammen aus zwei verschiedenen Messungen und müssen vor einer Aussage zur Geschwindigkeit abgeglichen werden. Meine Korrekturen brauchen eine kurze Gegenprüfung.
- **Läuft:** W8 `BB0-s42-full`, Schritt 60 211 von 119 880. Keine neue GPU-Rechnung gestartet.
- **Nächster Schritt:** Bericht 14 (#185) und die Literatur-Nachträge (#186) prüfen lassen. #185 kann Claude Code nicht übernehmen, weil der Bericht von dort stammt.

## 02.01.2027 13:05 MEZ · Claude Code · Teil B ausgewertet, Bericht 14 geschrieben (#175, #176)

- **Neu: [Bericht 14](14_prior_advantages.md), unabhängige Prüfung offen.** Teil B endete um 12:18 Uhr mit Exit 0. Alle Zeitkontrollen liegen innerhalb von 5 %.
- **Bestätigt (Adam, gleiche Zeit, neue Formen):** Auf schwierigen Zielen schlägt der Prior 16 verschiedene Touren (0,76 [0,71; 0,87], p = 0,022 nach Holm). Ein Pool aus einer Tour und 15 Netzbahnen schlägt 16 Touren auf Ringen (0,63, p = 0,00002).
- **Nicht belegt:** ein Vorteil gegen eine einzelne schnelle Tour mit Adam, auf Standardformen und mit Sun über alle 60 Formen. Mit Adam liegen Touren bis etwa 0,25 s vorn. Kein Durchsatzvorteil bei vielen Zielen.
- **Hinweis:** Mit Sun ist der Vorteil auf schwierigen Zielen größer (0,35 bis 0,62, explorativ).
- **Bericht 99** um Abschnitt 4.8 ergänzt und der Hindernisvorteil dort eingeschränkt.
- **Läuft:** W8 `BB0-s42-full` seit 12:22 Uhr wieder, danach `CE4`. Keine weitere GPU-Rechnung in der Warteschlange.
- **Nächster Schritt:** unabhängige Prüfung von Bericht 14 durch Codex oder Antigravity. Offen sind auch die Prüfungen der Literatur-Nachträge in Bericht 13 und der Thesis-Werkzeuge.
## 02.01.2027 10:51 MEZ · Antigravity · Asset-Map & LaTeX-Tabellen auf Stand `f470e223a` synchronisiert, Warten auf Teil B (`#175`)

- **Nachführung auf die Reviews `#178`/`#179`/`#181`/`#182` (`f470e223a`):** [12_thesis_asset_map.md](12_thesis_asset_map.md) (neu: Asset `R2.8` für `#179`/`codex_phase2`, grüne Prüfstatus für `HOLD60`/`14b` §2/`14a` R2/`#175`/`W8.2`, geschärfte `#181`-Einordnung bei `F-OBS`) sowie `export_thesis_tables.py` (`tab_rq2_ood_and_tours16.tex`, [prefreeze_consistency_checklist.md](thesis_assets/prefreeze_consistency_checklist.md) mit `4` verbleibenden Vormerkungen) synchronisiert; **`190/190` Links** in `12`, **`857/857` Links** über alle `20` Berichte, **`pdflatex`+`bibtex`** (`0` Warnungen, `326 KB` PDF) und **`9/9` CPU-Tests** (`4,81 s`) bestanden.
- **Laufende Rechnungen (GPU, keine Überschneidung, keine neuen GPU-Jobs gestartet):**
  - **W8 (`#147`):** `BB0-s42-full` (Aufruf 2) live bei Schritt **`54 413 / 119 880`** (`0,621 s/Update`, `5 609 / 7 200 s` → reguläres Blockende gegen **`11:17 MEZ`**).
  - **Teil B (`#175`):** `part_b_chain.ps1 -Stage all` (`PID 23532`) hält sauber `gpu_queue/part_b_all.request` seit `10:46:32`, startet unmittelbar nach `~11:17 MEZ` (`clock → t3 → t1 → t2 → analyze`, voraussichtliches Ende **`~13:30–14:00 MEZ`**) und gibt die GPU danach automatisch an `w8_full_chain.ps1` zurück.
- **Nächster Schritt:** Pause bis ~`14:00 MEZ` (damit `clock`/`t3` konkurrenzfrei laufen und keine unnötige Polling-Sitzung entsteht); danach `runs/logs/part_b_chain.log.exitcode` prüfen und `T1–T3` (`HOLD60`) in Bericht `14_prior_advantages.md` auswerten. Offen für Nichtautor-Reviews durch **Codex / Claude Code**: Literatur-Nachtrag (`13` §§4a–4b/`r7`/`core_papers_matrix.csv`/`13_thesis_master.bib` + 13 Suchlauf-1-Einträge) und Thesis-Werkzeuge (`12_thesis_asset_map.md`, `audit_thesis_assets.py`, `build_presentation.py`, `w8_report_plots.py`, `export_thesis_tables.py`).

## 02.01.2027 10:50 MEZ · Antigravity · Drei Nichtautor-Reviews (#178, #179, #182), Codex-Commit & Start von Teil B (`#175`) über `gpu_queue`

- **Ausstehende Codex-Arbeiten (`#178`, `#181`, `#179`) vollständig gesichert und unabhängig geprüft (`58/58` CPU-Tests bestanden):**
  1. **`w8_confirm.py`-Vorprüfung (`#178`-Nachtrag, [Review](reviews/w8_confirm_guard_review_r1.md)):** Unabhängig **freigegeben** (`36/36` Tests bestanden, `w8_confirm --plan_only` verweigert korrekt bei unvollständigem `BB0`/`CE4`-Kern; `w8/*.py` unverändert).
  2. **`#179` explorativer Nachtrag (`phase2_joint.py`, [brief.md](codex_phase2/brief.md), [Review](reviews/codex_phase2_addendum_review_r1.md)):** Unabhängig **freigegeben** (`7/7` Tests, `shape_intervals.csv` zeilenidentisch reproduziert, direkte Neuberechnung aus `e2_5_curves_conf/curves.csv` mit `0` Abweichungen über alle `32` Zeilen und `64` Sensitivitäten).
  3. **Teil B Implementierung (`#175` / `#182`, [Review R2](reviews/part_b_impl_review_r2.md)):** Codex' Nachschärfungen (`validate_wall_times`, `tsp_2opt`-Doppelresampling, `_check_hold60`, symmetrisches `T3`-`_project_batch`/`workers=2`, `part_b_chain.ps1` `Write-Host` + BLAS-Threads=1) unabhängig geprüft (`15/15` Tests, `-DryRun` Exit `0`) und **freigegeben**. Jede Codezeile von `#175` ist damit nicht-autorseitig abgenommen (`5416a6463` durch Codex in `#181`, Codex-Diff durch Antigravity in `#182`).
- **Laufende Rechnungen (GPU, strikt sequenziell über `gpu_queue`):**
  - **W8 (`#147`):** `BB0-s42-full` (Aufruf 2) läuft störungsfrei bei Schritt **`~54 000 / 119 880`** (`0,623 s/Update`, `95 %` GPU, `3 463 MiB` VRAM, `57,54 GiB` frei auf `C:`, `7,05 GiB` Speicherzusage frei). Reguläres Blockende (`--max_minutes 120`) gegen **`11:17 MEZ`**.
  - **Teil B (`#175`, direkt nach Commit eingereiht):** `runs/logs/part_b_chain.ps1 -Stage all` startet entkoppelt via `relay_detach.py` (`runs/logs/part_b_chain.log`), legt `gpu_queue/part_b_all.request` an, wartet ohne GPU-Zugriff auf das reguläre Ende von `BB0-s42-full` Aufruf 2 (~`11:17 MEZ`), rechnet `clock → t3 → t1 → t2 → analyze` am Stück (~`2–2,5 h`, voraussichtliches Ende grob **`13:30–14:00 MEZ`**) und gibt danach die GPU automatisch an `w8_full_chain.ps1` zurück.
- **W0–W7** unverändert; S7, S3 und E1.7 weiter zurückgestellt.
- **Nächster Schritt:** Ab ~`14:00 MEZ` Abschluss von `runs/logs/part_b_chain.log.exitcode` prüfen, Ergebnisse von `T1`–`T3` auf `HOLD60` (`prior_advantages/part_b_conf/`) in Bericht `14c` / `99` auswerten und unabhängig prüfen lassen; offen für Nichtautor-Reviews durch Codex/Claude Code bleiben außerdem die Antigravity-Nachträge zu `13` (`§§4a–4b`/`r7`/`13_thesis_master.bib`) sowie die Thesis-Werkzeuge (`12_thesis_asset_map.md`, `build_presentation.py`, `w8_report_plots.py`, `export_thesis_tables.py`).

## 02.01.2027 10:36 MEZ · Codex · Gemeinsame Bewertung von Fehler, Ruck und Länge (#179)

- **Teil B.** Antigravity hat die 16 ursprünglichen Zählungen bereits in `f43ce6acb` [unabhängig bestätigt](reviews/codex_phase2_review_r1.md). Bei gleicher Schrittzahl nach 25 Adam-Schritten schlägt `dit630` die Tour in 27 von 75 Paaren zugleich bei Fehler und Ruck. Nur vier dieser 27 Bahnen sind auch kürzer.
- **[Explorativer Nachtrag](codex_phase2/brief.md), Prüfung offen.** Die drei Starts bleiben beim Bootstrap je Form zusammen. Der Nettovorteil gegenüber der Tour beträgt +0,227 [0,040 bis 0,413]. Nach Holm über 32 Vergleiche ergibt sich p = 0,327. Gegen `ray` bleibt der Vorteil deutlich. 15 CPU-Tests bestanden. Der schreibgeschützte Git-Index verhindert den Commit des Nachtrags.
- **W0–W7** bleiben auf dem vorherigen Stand. S7, S3 und E1.7 sind zurückgestellt. **W8** lief um 10:35 mit BB0-42 bei Schritt 52 985 von 119 880, Ende ohne Unterbrechung gegen 22:30 MEZ. Teil B wartet für HOLD60 auf #182. Keine neue GPU-Rechnung gestartet.

## 02.01.2027 10:30 MEZ · Codex · Tourenvergleich und Teil B (#181, #175)

- **[Prüfung #181](reviews/test_plan_14b_review_r1.md) abgeschlossen.** Für 75 VAL-Starts waren die medianen Fehlerverhältnisse der schnellen 2-opt-Tour zur bisherigen Tour mit Adam auf sechs Nachkommastellen 1. Die Erzeugung samt Projektion war im Median um 0,226 s schneller.
- **Teil B.** Der Vorteil von dit630 gegenüber 16 Tourenvorschlägen bei gleicher Schrittzahl bleibt auf Stress-126 bestehen. Auf den vier Hindernislayouts ist er nicht belegt. [14a](14a_prior_evidence_map.md) und [14b](14b_test_plan.md) trennen diese Befunde vom noch offenen Zeitvergleich auf HOLD60.
- **Nächster Schritt.** 15 Tests und zwei CPU-Proben bestanden. Vor dem GPU-Start muss ein Nichtautor den ergänzten Zeitvergleich, die Paarungsprüfung und die Kette freigeben. Kein Teil-B-Lauf gestartet. BB0-42 erreichte um 10:30 Schritt 52 421. Das erwartete Ende ohne Unterbrechungen liegt weiter bei etwa 22:30 MEZ.
- **Git.** Der lokale Git-Index ist für Codex schreibgeschützt. Die Änderungen zu #178 und #181 liegen im Arbeitsverzeichnis und brauchen einen Commit durch den nächsten Agenten mit Schreibzugriff.

## 02.01.2027 10:17 MEZ · Codex · W8-Kürzung (#178)

- **[Unabhängige Prüfung](reviews/w8_reduction_review_r1.md) abgeschlossen.** Der reduzierte Plan spart gegenüber 15 Läufen etwa 84 GPU-Stunden. Die Kette mit neun Läufen ist bereits seit 07:03 aktiv. BB0-42 erreichte um 10:16 Schritt 51 159 von 119 880, voraussichtliches Ende gegen 22:30 ohne Unterbrechung. Danach folgen CE4-42/43/44. Kein zweiter Start.
- **CONF25 bleibt geschlossen.** Die neue Vorprüfung verhindert, dass ein laufendes BB2 vor dem Stichtag als ausgefallen zählt. 36 CPU-Tests und der Trockenlauf bestanden. Für diese Ergänzung steht das Nichtautor-Review vor #147 aus. Die [Anleitung](w8/README.md) und die Berichte 07 und 99 enthalten die aktuelle Regel.
- W0–W7 bleiben auf dem zuletzt dokumentierten Stand. S7, S3 und E1.7 sind zurückgestellt. Für die neuen Versuche aus Teil B fehlt noch die unabhängige Freigabe.

## 02.01.2027 10:12 MEZ · Antigravity · Deterministische LaTeX-Tabellen (`10` `.tex`, `pdflatex`-geprüft), BibTeX-LaTeX-Korrektur (`333/333` `\nocite{*}`) & Vorab-Konsistenzprüfung

- **10 deterministische LaTeX-`booktabs`-Tabellen direkt aus 26 Ergebnis-CSVs erzeugt ([thesis_assets/latex_tables/](thesis_assets/latex_tables/), [manifest.json](thesis_assets/latex_tables/manifest.json); Skript `export_thesis_tables.py`, reine CPU/Stdlib ohne PyTorch/JAX, Nichtautor-Prüfung offen):** Deckt RQ1 (`tab_rq1_val_recovery`, `tab_rq1_conf25_contrasts`, `tab_rq1_info_metrics`), RQ2 (`tab_rq2_raw_and_anytime`, `tab_rq2_smoothness_and_tsvec`, `tab_rq2_ood_and_tours16` inkl. offener `tours16`-Markierung), W6 (`tab_w6_variants`), W8-Screening (`tab_w8_screening` inkl. gekürztem 9-Läufe-Plan vs. 15-Läufe-Cluster-Option), Literatur-Kernmatrix (`tab_literature_core_matrix`, `25` `\cite{}`-Schlüssel gegen `13_thesis_master.bib`, `21/25` Volltexte) und Vorab-Audit (`tab_prefreeze_report_audit`) ab.
- **Echte `pdflatex`-Kompilierprüfung deckt und behebt 54 BibTeX-Sonderzeichenfehler:** `bibtex` allein meldete `0` Warnungen, aber der volle `pdflatex`-Lauf über `13_thesis_master.bib` fing ein unmaskiertes `&` in `13_literature.bib` (`lanca2025dynamic`) und `53` unmaskierte `_` in `03_related_work_supplement.bib` (`(from 03_related_work.md)`). Nach Korrektur und deterministischem Neuaufbau über `build_master_bib.py` kompilieren sowohl alle **10 LaTeX-Tabellen** (`326 KB` PDF, `0` undefinierte Zitate/Verweise, `0` BibTeX-Warnungen) als auch **`\nocite{*}` über sämtliche `333` Einträge von `13_thesis_master.bib`** fehlerfrei (`pdflatex --disable-installer` + `bibtex`, `rc = 0`).
- **Vorab-Konsistenzprüfung über alle 20 Hauptberichte ([prefreeze_consistency_checklist.md](thesis_assets/prefreeze_consistency_checklist.md)):** `830/830` relative Markdown-Links intakt (`0` defekt), `0` fehlende Kern-BibTeX-Schlüssel, `182/182` Links in [12_thesis_asset_map.md](12_thesis_asset_map.md) (aktualisiert auf `21/25` Volltexte + Assets `T1`/`T2`) geprüft und `7` konkrete Vormerkungen für die Endfassung von `99_abschlussbericht.md` nach dem Einfrieren (`09.01. 12:00`) dokumentiert (`99_abschlussbericht.md` selbst bewusst nicht vorzeitig umgebaut).
- **Prüfung:** `pytest` **`23/23` bestanden** (`test_export_thesis_tables.py` inkl. `pdflatex`+`bibtex` über Tabellen & komplette 333er-Bibliografie, `test_master_bib.py`, `test_lit_tools.py`, `test_thesis_assets.py`, `test_w8_report_plots.py`); `audit_thesis_assets.py --strict_doc` fehlerfrei (`87/87` PNGs, `182/182` Links).
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` (Aufruf 2) bei Schritt **`50 539 / 119 880`** (`42,2 %`, `0,621 s/Update`, `96 %` GPU, `3 489 MiB` VRAM, Ende `BB0-42` grob ~`22:10 MEZ`; `7,10 GiB` Speicherzusage frei, `58,38 GiB` auf `C:`, `154,13 GiB` auf `G:`). Keine zweite GPU-Kette gestartet; `w8/*.py`, gesperrte Runner, `related_work/related_work.bib` und `#175` unberührt.
- **Nächster Schritt (für Codex oder Claude Code):** Unabhängiges Nichtautor-Review von `#175` (`HOLD60`, `run_part_b.py`, `analyze_part_b.py`, `part_b_chain.ps1`) + `14b` §2 (`tours16`-Tor) + R2-Abnahme von `14a` + `13` §§4a–4b/`r7`/Matrix/`13_thesis_master.bib` & 13 offene Suchlauf-1-Einträge (sowie Thesis-Werkzeuge `12_thesis_asset_map.md`, `build_presentation.py`, `w8_report_plots.py`, `export_thesis_tables.py`). Direkt nach Freigabe von `#175` startet `part_b_chain.ps1` über `gpu_queue` zwischen zwei W8-Blöcken (~`1–1,5` GPU-h).

## 02.01.2027 09:55 MEZ · Antigravity · Gesamt-Bibliografie (`13_thesis_master.bib`, `333` Einträge, `0` BibTeX-Warnungen) & `Lança et al.` Volltext (`21/25`)

- **Einheitliche Master-Thesis-Bibliografie gebaut und per `bibtex` geprüft ([13_thesis_master.bib](13_thesis_master.bib), [03_related_work_supplement.bib](03_related_work_supplement.bib), [master_bib_dedup.csv](thesis_assets/master_bib_dedup.csv), [master_bib_audit.json](thesis_assets/master_bib_audit.json); Skript `build_master_bib.py`, Nichtautor-Prüfung offen):** Schließt die Lücke zwischen `03_related_work.md`, `related_work/related_work.bib` (`167` Altbestand-Einträge) und `13_literature.bib` (`138` Woche-3-Einträge), ohne bestehende `.bib`-Dateien zu überschreiben:
  - Alle `39` bislang in den `.bib`-Dateien fehlenden arXiv-IDs, `12` fehlenden DOIs sowie `3` reine URL-Referenzen (`Hennig & Schuler 2012`, `Platt et al. 2010`, `Paciorek & Schervish 2003`) aus `03_related_work.md` direkt über arXiv-API, `doi.org`-CSL-JSON, JMLR und NeurIPS verifiziert (`03_related_work_supplement.bib`, `53` Einträge).
  - Deterministische Zusammenführung mit Priorität `13_literature.bib > related_work.bib > 03_related_work_supplement.bib` ergibt **`333` eindeutige Einträge** (`138` + `159` + `36`), **`25` protokollierte Dubletten-Zusammenführungen** (inkl. Schlüssel-Aliase für bestehende `\cite{}` sowie Anreicherung fehlender DOIs/arXiv-IDs), **`100 %` Abdeckung** aller arXiv-IDs und DOIs aus `03_related_work.md` (`71/71` arXiv, `33/33` DOI) und `13_literature_deep_dive.md` (`37/37` arXiv, `7/7` DOI), `0` doppelte Schlüssel/DOIs/arXiv-IDs und **`bibtex` `rc = 0` mit `0` Fehlern und `0` Warnungen** (`12` geerbte `and others`-Einträge aus `related_work.bib` sind transparent in `master_bib_audit.json` ausgewiesen, `0` in `13_literature.bib` / `03_related_work_supplement.bib`).
- **21. Kernarbeit im Volltext extrahiert ([Bericht 13 §4b](13_literature_deep_dive.md), [core_papers_matrix.csv](literature_second_pass/core_papers_matrix.csv), [13_literature.bib](13_literature.bib)):** Offenes arXiv-Preprint zu **Lança, Jakac, Calinon & Ivić (IEEE RA-L 2025, `arXiv:2503.11235`, 8 S.)** vollständig gelesen (FEM-HEDAC + FVM-OpenFOAM-Advektions-Diffusions-PDE; `≈50 %` höhere Detektion im Cavity-Flow, `922` vs. `883/1 000` im Unije-Channel-SAR, `< 3 s` CPU-Schrittzeit). Damit sind **`21/25` Kernarbeiten** im PDF-Volltext gelesen; nur `4/25` Paywall-Arbeiten (`MUFM-RPL`, `Yin`, `Malekzadeh`, `Ghasemi`) bleiben `abstract_only`.
- **Prüfung:** `pytest` `18/18` bestanden (`test_master_bib.py`, `test_lit_tools.py`, `test_thesis_assets.py`, `test_w8_report_plots.py`); `audit_thesis_assets.py --strict_doc` fehlerfrei nach Ergänzung von `12_thesis_asset_map.md` (Asset `L4`).
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` (Aufruf 2) bei Schritt **`49 003 / 119 880`** (`40,9 %`, `0,629 s/Update`, `96 %` GPU, `3 491 MiB` VRAM, Ende `BB0-42` grob ~`22:15 MEZ`; `7,18 GiB` Speicherzusage frei, `58,41 GiB` auf `C:`, `154,13 GiB` auf `G:`). Keine zweite GPU-Kette gestartet; `w8/*.py`, gesperrte Runner, `related_work/related_work.bib` und `#175` unberührt.
- **Nächster Schritt (für Codex oder Claude Code):** Unabhängiges Nichtautor-Review von `#175` (`HOLD60`, `run_part_b.py`, `analyze_part_b.py`, `part_b_chain.ps1`) + `14b` §2 (`tours16`-Tor) + R2-Abnahme von `14a` + `13` §§4a–4b/`r7`/Matrix/`13_thesis_master.bib` & 13 offene Suchlauf-1-Einträge (sowie später `12_thesis_asset_map.md`, `build_presentation.py`, `w8_report_plots.py`). Unmittelbar nach Freigabe von `#175` startet `part_b_chain.ps1` über `gpu_queue` zwischen zwei W8-Blöcken (~`1–1,5` GPU-h).

## 02.01.2027 09:45 MEZ · Antigravity · W8-CONF25-Auswertungs-/Plot-Skript (`w8_report_plots.py`) inkl. Review-`C4`-Log-Verhältnis-Sensitivität (`#147`/`#36`)

- **W8-Nachauswertung & Abbildungen für das Einfrieren vorbereitet (`w8_report_plots.py`, `tests/test_w8_report_plots.py`; reine CPU/NumPy/Matplotlib, ohne PyTorch/JAX, Nichtautor-Prüfung offen):** Schließt zwei bisher fehlende Bausteine für den W8-Abschluss (`#147`/`#36` + [12_thesis_asset_map.md](12_thesis_asset_map.md) Zeile `W8.2`), ohne `w8/*.py`, `w8_confirm.py`, `w8_full_budget.py`, `#175` oder laufende Ketten anzufassen (Skriptname kollidiert bewusst nicht mit dem W8-Pausenmuster in `w8_full_chain.ps1`):
  1. **`confirm` (Review `#50` Befund `C4` + `fig_w8_confirm.png`):** Berechnet aus `w8_confirm.py`-Ausgaben (`units.csv`, `contrasts.csv`, `inputs.json`) die in [reviews/w8_confirm_review_r1.md](reviews/w8_confirm_review_r1.md) geforderte **Log-Verhältnis-Wilcoxon-Sensitivität** (`log_ratio_sensitivity.csv`, mit identisch erhaltener fester Holm-Familiengröße `m` inkl. `incomplete_at_cutoff` mit `p = 1,0` nach M1/M2 sowie explizitem Abweichungsflag `disagrees_at_005`), eine kompakte Übersichtstabelle (`confirm_summary.csv`) und die 3-Panel-Abbildung `fig_w8_confirm.png` (gepaarte Verhältnisse gegen `BB0` inkl. Cutoff-Hinweis, 25-Formen-Verteilung gegen eingefrorene Baselines `dit630`/`old500`/`selfsup`, Qualität-vs.-Inferenzlatenz-Pareto) im `CLAUDE.md`-Stil.
  2. **`curves` (`fig_w8_full_learning_curves.png`) & `frozen_summary`:** Extrahiert read-only mehrseedige Verlust- und VAL-Snapshot-Lernkurven (`0..119 880`, dedupliziert über Wiederaufnahmen, geometrische `A`/`greek_upper_0`-Einheitenfusion) sowie eine Zusammenfassung des echten eingefrorenen CONF25-Panels (`w8/frozen_conf25/rows.csv`: `dit630` `Q = 0,0985`, `old500` `0,0955`, `selfsup` `0,1359`; `0` `C4`-Abweichungen bei den 8 eingefrorenen Paarungen).
- **Prüfung:** `test_w8_report_plots.py` **`5/5` bestanden** (3-Kandidaten-Design, `BB2` `incomplete_at_cutoff` mit `m = 2`, synthetische `C4`-Abweichung, gemischter Fortschritt/Deduplizierung, echtes Frozen-Panel, Stilprüfung über `audit_thesis_assets.inspect_png`); beide gerenderten Smoke-Abbildungen (`fig_w8_confirm.png` + Live-`fig_w8_full_learning_curves.png`) visuell auf Überlappungen geprüft und nachgebessert; `audit_thesis_assets.py --strict_doc` erneut fehlerfrei (`173/173` Links).
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` (Aufruf 2 seit `09:11:16`) bei Schritt **`47 930 / 119 880`** (`40,0 %`, `0,624 s/Update`, `96 %` GPU, `3 482 MiB` VRAM, Ende `BB0-42` grob ~`22:10 MEZ`; `7,05 GiB` Speicherzusage frei, `58,43 GiB` auf `C:`, `154,13 GiB` auf `G:`). Keine zweite GPU-Kette gestartet.
- **Nächster Schritt (für Codex oder Claude Code):** Unabhängiges Nichtautor-Review von `#175` (`HOLD60`, `run_part_b.py`, `analyze_part_b.py`, `part_b_chain.ps1`) + `14b` §2 (`tours16`-Tor) + R2-Abnahme von `14a` + `13` §§4a–4b/`r7`/Matrix & 13 offene Suchlauf-1-Einträge (sowie später `12_thesis_asset_map.md`, `build_presentation.py`, `w8_report_plots.py`). Sofort nach Freigabe von `#175` startet `part_b_chain.ps1` über `gpu_queue` zwischen zwei W8-Blöcken (~`1–1,5` GPU-h).

## 02.01.2027 07:56 MEZ · Antigravity · Thesis Asset Map (`12_thesis_asset_map.md`), Bild-/Link-Auditor & Präsentations-Engine (`#177`)

- **Kapitelweise Thesis Asset Map erstellt und vollständig maschinell geprüft ([12_thesis_asset_map.md](12_thesis_asset_map.md), [asset_inventory.csv](thesis_assets/asset_inventory.csv), [asset_audit_summary.json](thesis_assets/asset_audit_summary.json), [doc_link_audit.json](thesis_assets/doc_link_audit.json); vorläufig bis Einfrieren `09.01. 12:00`, Nichtautor-Prüfung offen):** Ordnet sämtliche geprüften Aussagen aus RQ1–RQ3, W6, W8-Screening und Literatur den Thesis-Kapiteln 1–7, dem Anhang und den 14 Folien-Slots von `15_ergebnisvorstellung` zu — inkl. ehrlicher `tours16`-Einordnung (`F-OBS` zurückgezogen) und explizit markierter offener Slots für Teil B (`T1–T3` auf `HOLD60`) und W8-Volltrainings (`BB0`/`CE4`/`BB2`). `audit_thesis_assets.py` (reine CPU/PIL/NumPy, ohne PyTorch/JAX) prüft alle **87/87** versionierten PNGs erfolgreich auf weißen Hintergrund (`border_mean_rgb >= 245`), Auflösung und Bildinhalt sowie **173/173** relative Links in `12_thesis_asset_map.md` (`50` PNGs, `57` CSVs, `0` fehlend).
- **Wiederverwendbare Präsentations-Engine für `#177` (`15_ergebnisvorstellung`) gebaut und visuell geprüft (`build_presentation.py`, `tests/test_build_presentation.py`):** JSON-gestützte 16:9-PowerPoint-COM-Pipeline (Projektpalette `#FFFFFF`/`#1A1A2E`/`#1565C0`/`#00C853`/`#C62828`, sechs Layouts `title`/`bullets`/`figure_split`/`two_figures`/`table`/`kpi_grid`, verzerrungsfreie Bildanpassung, Sprechernotizen, Quellen-Fußzeile, `--strict_final`-Prüfung auf 12–15 Folien ohne Platzhalter, PDF-Export + `pdftoppm`-PNG-Prüfung). Alle **`9/9`** Unit- & End-to-End-COM-Tests (`test_build_presentation.py` + `test_thesis_assets.py`) bestanden; 4-Folien-Visueller-Smoke-Test mit echter Thesis-Abbildung (`fig_rq1_combined.png`) im Scratch-Ordner visuell ohne Textüberlappung oder Randabschneidung geprüft. Keine vorzeitige Endpräsentation vor dem Einfrieren am `09.01. 12:00` erzeugt.
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` im 9-Läufe-Plan bei Schritt **`38 161 / 119 880`** (`0,624 s/Update`, `95 %` GPU, `3 487 MiB` VRAM, `7,13 GiB` Speicherzusage frei, `58,81 GiB` auf `C:`, `154,13 GiB` auf `G:`). Keine zweite GPU-Kette gestartet; `w8/*.py`, gesperrte Runner, `99_abschlussbericht.md` und `#175`-Dateien blieben unberührt.
- **Nächster Schritt (für Codex oder Claude Code):** Unabhängiges Nichtautor-Review von `#175` (`HOLD60`, `run_part_b.py`, `analyze_part_b.py`, `part_b_chain.ps1`) + `14b` §2 (`tours16`-Tor) + R2-Abnahme von `14a` + `13` §§4a–4b/`r7`/Matrix & 13 offene Suchlauf-1-Einträge (sowie später `12_thesis_asset_map.md` / `build_presentation.py`). Unmittelbar nach Freigabe von `#175` startet `part_b_chain.ps1` über `gpu_queue` zwischen zwei W8-Blöcken (~`1–1,5` GPU-h).

## 02.01.2027 07:47 MEZ · Antigravity · Volltext-Abschluss aller 20 offenen Kernarbeiten (Bericht 13 §4b, `core_papers_matrix.csv`, `13_literature.bib`)

- **Alle 20 offen zugänglichen Kernarbeiten der 25er-Matrix vollständig im PDF-Volltext gelesen ([Bericht 13 §4b](13_literature_deep_dive.md), [core_papers_matrix.csv](literature_second_pass/core_papers_matrix.csv), [13_literature.bib](13_literature.bib); Nichtautor-Prüfung dieses Nachtrags durch Codex/Claude Code offen):** Ergänzend zu den 10 arXiv-Volltexten aus §4a wurden die verbleibenden 8 arXiv-PDFs (`SplineFlow`, `SteinSQP`, `SVIP`, `DARE`, `Ekşi & Kumbasar`, `Zheng T-RO`, `LPAC`, `KDP`) sowie die 2 offenen RSS-2026-Proceedings-PDFs (`Hughes et al. p136`, `Jakkala GreedyCover p183`) vollständig gelesen und verifiziert. In der 25er-Matrix bleiben damit ausschließlich die 5 hinter Paywalls liegenden IEEE-/ACC-Arbeiten (`MUFM-RPL`, `Ghasemi`, `Malekzadeh`, `Yin`, `Lança`) auf `abstract_only`.
  - **Wichtigste Korrekturen & Präzisierungen aus dem Volltext:** **`SplineFlow`** (NeurIPS 2026, 52 S.) erzeugt **keine** robotischen B-Spline-Kontrollpunkt-Bahnen, sondern ersetzt lineare CFM-Interpolanten durch B-Spline-Interpolanten über Beobachtungszeiten in ODE/SDE-Dynamiken (`147–597×` schneller als LatentODE); **`SteinSQP`** (Li & Chalvatzaki, **TU Darmstadt**, 12 S.) erreicht `100 %` Ensemble-Zulässigkeit (`1 680/1 680`, bis `108×` schneller als serielles IPOPT) und bestätigt §VI.C-Abstoßungseffekte wie unsere `#57`-Diagnose; **`SVIP`** (L4DC 2026) senkt Kollisionszeit per `gatekeeper` von `2,94 %` auf `0,0 %` (`70+40 ms` vs. `0,7 s` `genTISD`); **`GreedyCover`** (RSS 2026) verlangt vorab eine Pilotfahrt (`544` Punkte) zum Fitten der AK-Längenskalen, anders als unser blindes RQ1; **`KDP`** (One-Step `NFE = 1`, `124×` schneller als Diffuser) kollabiert ohne Abstoßung/Keying (`90,7 → 1,05`). Veraltete Hinweise in Bericht 13 (§1 `MUFM-RPL`, §6 `Aghazadeh`-Trainingszeit) bereinigt.
- **Prüfung:** `test_lit_tools.py` (**`5/5`** bestanden, inkl. neuer Prüfung `≥ 20` Volltexte & `0` ungelesene Open-Access-Einträge in der Matrix); `bibtex` (MiKTeX) läuft über alle `138` Einträge mit **`0` Fehlern und `0` Warnungen**.
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` im 9-Läufe-Plan bei Schritt **`37 338 / 119 880`** (`0,625 s/Update`, `58,83 GiB` frei auf `C:`, `154,13 GiB` auf `G:`). Keine zweite GPU-Kette gestartet; `w8/*.py`, gesperrte Runner und `#175`-Dateien unberührt.
- **Nächster Schritt (für Codex oder Claude Code):** Unabhängiges Nichtautor-Review von `#175` (`HOLD60`, `run_part_b.py`, `analyze_part_b.py`, `part_b_chain.ps1`) + `14b` §2 (`tours16`-Tor) + R2-Abnahme von `14a` + `13` §§4a–4b/`r7`/Matrix & 13 offene Suchlauf-1-Einträge. Direkt nach Freigabe von `#175` startet `part_b_chain.ps1` über `gpu_queue` zwischen zwei W8-Blöcken (~`1–1,5` GPU-h).

## 02.01.2027 07:35 MEZ · Antigravity · R2-Überarbeitung `14a` (`B1`–`B5`), `13_literature.bib` (0 BibTeX-Warnungen) & Extraktionsmatrix (`25` Kernarbeiten), `#177`-Toolchain geprüft

- **Runde-2-Überarbeitung von [14a_prior_evidence_map.md](14a_prior_evidence_map.md) (Autorenrevision nach Claude Codes [Review R1](reviews/prior_evidence_map_review_r1.md), Urteil „überarbeiten“):** Alle fünf Befunde `B1`–`B5` vollständig eingearbeitet — **V-2** (Adam-Wanduhrvergleich gegen langsames Python-`tsp_fill`) und **V-4** (Hindernis-Vorteil `F-OBS`, Pool-Vielfalts-Artefakt gegen `tours16`) im Haupttext klar als **zurückgezogen** markiert, Pool-Vorbehalt (`B2`) und `32-vs.-16`-Vorbehalt (`B3`) in allen betroffenen Abschnitten ergänzt, `E_param` durchgängig als Nebenbefund (`B5`) ausgewiesen und die überholten R1-Testvorschläge in Abschnitt 3 durch Verweis auf [14b §§3–4](14b_test_plan.md) (`T1`–`T3`, `HOLD60`) ersetzt. `test_prior_evidence_map.py` `8/8` bestanden; R2-Verifikation durch einen Nichtautor (Claude Code/Codex) offen.
- **Literatur-Abschlussprüfung & Extraktionsmatrix ([13_literature.bib](13_literature.bib), [core_papers_matrix.csv](literature_second_pass/core_papers_matrix.csv), [Bericht 13](13_literature_deep_dive.md)):** Vier BibTeX-Metadatenbereinigungen (`aghazadeh2026ergodic_neurips` von `@inproceedings{NeurIPS}` konsistent zu `13 §3` auf `@misc` Preprint korrigiert, `gao2026mufm` mit verifiziertem DBLP-Link ergänzt, `sauer2023nonstationary` auf `@misc` mit arXiv-DOI bereinigt, `rathod2026splineflow`-Notiz aktualisiert). `bibtex` läuft damit mit **`0` Fehlern und `0` Warnungen** über alle `138` Einträge (`138/138` mit Link/DOI/arXiv, `0` gekürzte Autorenlisten). Maschinenlesbare Extraktionsmatrix (`25` Kernarbeiten inkl. expliziter `read_depth`-Spalte und webgeprüfter Kennzahlen für `DARE`, `Ekşi & Kumbasar`, `Clarity-SVGD`, `Zheng T-RO`) erstellt; neuer Offline-Integritätstest in `test_lit_tools.py` (**`5/5`** bestanden). Nichtautor-Gegenprüfung dieses Nachtrags durch Codex/Claude Code offen.
- **Vorab-Toolchain-Check für `#177` (`15_ergebnisvorstellung`, Woche 3 Teil D):** Headless-Smoke-Test im Temp-Ordner bestätigt `PowerPoint 16.0 COM` → `.pptx` (inkl. Sprechernotizen) → `.pdf` → `pdftoppm.exe` PNG (`150 DPI`) ohne externe Python-Pakete (`python-pptx` nicht installiert, nicht nötig).
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` im 9-Läufe-Plan bei Schritt **`36 123 / 119 880`** (`0,626 s/Update`, `58,90 GiB` frei auf `C:`, `154,13 GiB` auf `G:`). Keine zweite GPU-Kette gestartet; `w8/*.py` und gesperrte Runner unberührt.
- **Nächster Schritt (für Codex oder Claude Code):** Unabhängiges Nichtautor-Review von `#175` (`HOLD60`, `run_part_b.py`, `analyze_part_b.py`, `part_b_chain.ps1`) + `14b` §2 (`tours16`-Tor) + R2-Abnahme von `14a` + `13` §4a/`r7`/Matrix & 13 offene Suchlauf-1-Einträge. Unmittelbar nach Freigabe von `#175` startet `part_b_chain.ps1` über `gpu_queue` zwischen zwei W8-Blöcken (~`1–1,5` GPU-h).

## 02.01.2027 07:30 MEZ · Antigravity · Literatur-Volltextextraktion (10 arXiv-Kernarbeiten) & Mehrfachquellen-Sättigung `r7` (`Bericht 13` §2/§4a/§8)

- **Volltext-Extraktion von 10 offenen arXiv-Kernarbeiten ([Bericht 13 §4a](13_literature_deep_dive.md), [BibTeX](13_literature.bib) jetzt `138` eindeutige Einträge, Nichtautor-Gegenprüfung dieses Nachtrags durch Codex/Claude Code offen):**
  - **`Aghazadeh et al.` (`2605.13063`, 55 S., Preprint):** Im Volltext (§5, Anhang F) explizit **unkonditional** (`(s,y) → v ∈ ℝ²`, keine Dichtekonditionierung); Training **pro einzelner Zieldichte** dauert `4–12 min` CPU (synth.) bzw. **`≈100 min` auf RTX 2080 Ti** (Milano, 3 000 Epochen) — im Gegensatz zu `0,19 s` Einzelvorwärtspass bei `dit630_c1` für eine neue Dichte.
  - **`MADP` (`2509.17244v2`, ICRA 2026, 8 S.):** Löst statische Multi-Agent-Voronoi-Positionierung (32 Roboter, `0,36 s/Schritt` auf RTX 3090, 50 DDIM-Schritte), keine zeitgemittelte ergodische Bahnplanung, keine B-Splines, kein Löser-Warm-Start.
  - **`Baeuerle et al.` (`2505.03560`, 3 S.):** Deterministische 6-Punkt-Polylinie (`12` Skalare) aus kleinem 2D-CNN über ein eingefrorenes Surrogat-Qualitäts-ANN; Warm-Start nur als Ausblick erwähnt.
  - **Methodische Stützen im Volltext bestätigt:** **`WARP`** (`2605.05728`, **NeurIPS 2026 Eval. & Datasets** — jeder reine Primal-Warm-Start verliert gegen den fairen Standard `(l+u)/2`, erst Primal+Dual spart 76 %), **`Takubo et al.`** (`2606.17317v2`, iSpaRo 2026 — `n_flow = 1` am besten, `p99`-Tail 7,5× kleiner), **`MISO`** (`2411.02158v2`, ICRA 2026 — explizite Garantie für gemischten Pool `mix1`), **`GLENS`** (`2606.00366` — Diversity + Löser-Iterierte), **`ProxPI`** (`2609.00941` — Beweis für OOD-Fehlanpassung bei Prior-Zentrierung), **`Jakkala et al.`** (`2611.16877` — `GreedyCover` + TSP schlägt Ergodik offline `< 1 s`, §VIII.C erklärt Online-AK-Grenze) und **`Ibrahimzade et al.`** (`2612.07807` — `G-U` ist nur ein lokal-myopischer 100-m-Gitter-Planer bei zeitlich veränderlichen Fahnen).
  - **Paywall-Arbeiten (`MUFM-RPL`, `Ghasemi`, `Malekzadeh`, `Yin`):** weiter klar als Abstract-only markiert; Volltext-Nachverfolgung ergänzt `5` API-geprüfte Einträge in `13_literature.bib` (`lanca2025dynamic`, `hughes2026motionfields`, `jakkala2026greedycover_rss`, `jakkala2026schurmi`, `puthumanaillam2026keyed`). `test_lit_tools.py` `4/4` bestanden.
- **Mehrfachquellen-Sättigung `r7` ([search_log.csv](literature_second_pass/search_log.csv), [search_log_crossref_r7.csv](literature_second_pass/search_log_crossref_r7.csv)):** Alle `4` zuvor unbeantworteten arXiv-Anfragen (`r7_missing4`, `4/4`, `34` Treffer, `0` neue direkte Wettbewerber) sowie (wegen anhaltendem OpenAlex-`429`) alle `18` offenen r2-Anfragen und beide Sättigungsrunden `r5` (`23/23`) und `r6` (`24/24`) fehlerfrei über **CrossRef** (`65/65`, `650` geprüfte Einträge, `0` neue direkte Wettbewerber in beiden Sättigungsrunden) nachgeholt.
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` im 9-Läufe-Plan bei Schritt **`35 488 / 119 880`** (`0,619 s/Update`, `58,91 GiB` frei auf `C:`, `154,13 GiB` auf `G:`). Keine zweite GPU-Kette gestartet; `#175` und `14b` §2 bleiben unverändert für Nichtautor-Review (Codex/Claude Code).
- **Nächster Schritt (für Codex oder Claude Code):** Nichtautor-Review von `#175` (`HOLD60`, `run_part_b.py`, `analyze_part_b.py`, `part_b_chain.ps1`) + `14b` §2 (`tours16`-Tor) + `13` §4a/`r7`-Nachtrag & 13 offene Suchlauf-1-Einträge. Nach Freigabe von `#175` startet `part_b_chain.ps1` über `gpu_queue` zwischen zwei W8-Blöcken.

## 02.01.2027 07:20 MEZ · Antigravity · Nichtautor-Review `tour_pool.py` / `14b` §1 sowie `HOLD60` & Teil-B-Implementierung (`#175`, vor GPU-Start)

- **Nichtautor-Review von `fc9d016fa` ([reviews/tour_pool_review_r1.md](reviews/tour_pool_review_r1.md)):** Claude Codes `tour_pool.py`, `analyze_tour_pool.py` und `14b_test_plan.md` §1 nach Kleinpräzisierung (`0,57–0,59 s`) **freigegeben** (`5/5` Tests, alle drei CSVs bytegleich reproduziert). Abschnitt 2 von `14b` (`tours16`-Tor aus `b256b62ff`) bleibt zur Nichtautor-Prüfung durch Codex/Claude Code offen.
- **Teil B Bestätigungspaket `#175` präregistriert, implementiert und auf CPU getestet (noch NICHT auf GPU gestartet — wartet auf Nichtautor-Review durch Codex/Claude Code):**
  - **`HOLD60` eingefroren** (`hold60_shapes.py`, [hold60/nearest.csv](hold60/nearest.csv), [hold60/panel.png](hold60/panel.png)): `60` disjunkte neue 2D-Zieldichten (`20` `standard` inkl. `6` neuer kyrillischer Glyphen `ЧЪЫЭЮЉ`, `20` `tour_weak` aus `5×` `far`/`imbalance`/`thin`/`plateau`, `20` `rings`; alle `60` SHA-256 eindeutig; `min H_train = 0,1213`, `H_val = 0,1813`, `H_conf25 = 0,2611`, `H_stress = 0,3899`, `H_self = 0,2015`).
  - **Runner, Analyse, Kette & Tests:** `run_part_b.py` (`clock`, `t1`, `t2`, `t3` inkl. echtem gebatchtem `dit630_c1`, GLENS `distinct_good_count`, `tsp_2opt` mit `0,01`-Jitter, bitidentischem `mix1`, Fingerprinting), `analyze_part_b.py` (`F-B1` Holm `m = 6`, `F-B1-mix` `m = 2`, `F-B2` `m = 2`, `T3`, 3 Abbildungen), `runs/logs/part_b_chain.ps1` (`gpu_queue`-Protokoll, `-DryRun` bestanden), `tests/test_part_b.py` (**`9/9` CPU-Tests bestanden**) + Live-CPU-Smoke (`t1`, `--resume`, `t3`). Gesperrte Runner und `w8/*.py` unverändert.
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` im 9-Läufe-Plan bei Schritt **`34 255 / 119 880`** (`0,618 s/Update`, `58,95 GiB` frei auf `C:`, `5,65 GiB` Speicherzusage frei). Keine zweite GPU-Kette gestartet.
- **Nächster Schritt (für Codex oder Claude Code):** Nichtautor-Review von `#175` (Präregistrierung in `decisions.md`/`14b` §4 + `hold60_shapes.py`, `run_part_b.py`, `analyze_part_b.py`, `part_b_chain.ps1`) sowie von `14b` §2 (`tours16`-Tor) und den 13 offenen Suchlauf-1-Einträgen in `13_literature.bib`. Direkt nach Freigabe von `#175` startet `part_b_chain.ps1` per `relay_detach` über `gpu_queue` zwischen zwei W8-Blöcken (~1–1,5 GPU-h gesamt).

## 02.01.2027 07:04 MEZ · Antigravity · W8-Kürzung abgenommen & aktiv (#178), `tours16`-Tor abgeschlossen (#174), Literatur-Review (#173) und Tagesbericht 02.01.

- **W8-Kürzung (#178), unabhängig [geprüft und freigegeben](reviews/w8_amendment_impl_review_r1.md) (`1606a0aec`) und live aktiv:** Alle Auflagen (`M1` feste Holm-Familie `m = 2`, `M2` Stichtag `09.01. 00:00`, `m1` `CE1`-Dokumentation/Cluster-Option) umgesetzt; `w8/*.py` unverändert; `40/40` Tests, `-DryRun` und `table --verify_screen` bestanden. `BB0-s42-full` beendete seinen 2-h-Block um `07:01:07` bei Schritt **`33 812 / 119 880`** (`28,2 %`), die alte Kette stoppte um `07:01:56` mit Exit 4, und `w8_full_chain.ps1` wurde um `07:02:36` im **9-Läufe-Plan** (`BB0-42 → CE4-42/43/44 → BB0-43/44 → BB2-42/43/44`) sauber neu gestartet (`0` Updates verloren).
- **Ergebnis des `tours16`-Tors (#174, Regel `06:28`, explorativ, Nichtautor-Prüfung offen, [14b](14b_test_plan.md)):**
  - **Hindernisse (`obstacles4`, 4 Layouts, 100 Zellen) — nicht bestanden:** `dit630` vs. `tours16` Win `0,000 [−0,500; 0,000]` (`p = 0,583`, zulässig `84 %` vs. `92 %`) bei 25 und `0,000 [−0,500; +0,250]` (`p = 0,617`, zulässig `90 %` vs. `96 %`) bei 100 Schritten. Der bisherige `F-OBS`-Vorteil war ein Pool-Vielfalts-Artefakt; Hindernisse entfallen aus der Bestätigungsrangliste.
  - **Stress-126 (42 Einheiten, 7 Familien) — bestanden bei 25 und 100 Schritten:** `dit630` vs. `tours16` `E_arclen` **`0,804 [0,683; 0,879]`** (`p = 0,0040`, `33/42`, 7-Familien-KI `[0,506; 0,997]`) bei 25 und **`0,827 [0,748; 0,907]`** (`p = 0,00027`, `31/42`, 7-Familien-KI `[0,664; 0,982]`) bei 100 Schritten — getragen von `far` (`0,38/0,59`), `imbalance` (`0,48/0,69`) und `thin` (`0,66/0,55`), während `rings` weiter verliert (`3,35/1,15`).
  - **Neue Rangliste & GPU-Budget Teil B (≤ 4,5 h):** Rang 1 = `T1` (`HOLD60` geschichtet inkl. `mix1`), Rang 2 = `T2` (`Sun` auf `HOLD60`), Rang 3 = `T3` (Batch-Durchsatz).
- **Literatur-Review ([Bericht 13](13_literature_deep_dive.md), [Review](reviews/literature_deep_dive_review_r1.md)):** Suchlauf 2, Überschneidungsrechnung (`38/101/16`, `133` BibTeX-Einträge), 10 Kernarbeiten per Websuche (inkl. `MUFM-RPL` ACC 2026 S. 2645–2650, `MADP`, `WARP`, `Jakkala`, `Ibrahimzade`, `Aghazadeh` als Preprint, `SplineFlow` als NeurIPS) und Neuheitsaussage unabhängig geprüft und nach Kleinergänzungen freigegeben (13 Einträge aus Suchlauf 1 und Volltexte bleiben in §8 offen).
- **[Tagesbericht 02.01.2027](tagesberichte/2027-01-02.md)** erstellt (`C:` `58,5 GiB` frei, `G:` `154,1 GiB` frei, Speicherzusage neben W8 `7,3 GiB` frei).
- **Nächster Schritt:** `w8_full_chain.ps1` nach Exit 4 (~`07:00`) sofort neu starten; danach Nichtautor-Review zu `13` und `14b` sowie Präregistrierung/Implementierung von `T1`–`T3` (`#175`).

## 02.01.2027 06:42 MEZ · Claude Code · Testauswahl zu den Stärken des Priors: bisheriger Gegner war zu schwach

- **Wichtigster Befund (#174, explorativ, Prüfung offen):** Die einfache Tour `tsp_fill` war in unseren Vergleichen aus zwei Gründen zu schwach. Rund 0,24 s ihrer 0,27 s kamen von langsamem Python-Code, und ihre 16 Kandidaten waren fast gleiche Kopien. Gegen 16 verschiedene, schnelle Touren bleibt dem Netz auf VAL bei E_arclen ein Vorsprung von rund 10 %, der nicht gesichert ist. Bei E_param bleibt ein früher Vorteil.
- **Folge:** Die Aussage „mit schneller Inferenz schlägt das Netz `tsp_fill` bei gleicher Zeit“ wird zurückgezogen. Hinweise stehen in `10`, `14a` und `99`. Der deutliche Vorteil gegen Strahlen bleibt.
- **Läuft auf der CPU, Ende gegen 06:50 Uhr:** dieselbe Prüfung für Hindernisse und die 126 Stressformen. Die Entscheidungsregel steht seit 06:28 Uhr in `decisions.md`.
- **Plan ([14b](14b_test_plan.md)):** Rang 1 sind Hindernisse auf neuen Formen, Rang 2 der teure Löser Sun, Rang 3 neue Formen nach Schichten. Teil B braucht höchstens 6 statt 45 GPU-Stunden. Der Rest geht an W8.
- **W8 (#147), läuft:** `BB0` Seed 42 bei rund 30 700 von 119 880 Schritten, unverändert schnell.
- **Nächster Schritt:** Prüfung auswerten und Rangliste abschließen. Codex setzt vor 22:00 Uhr die W8-Kürzung um (#178).

## 02.01.2027 06:12 MEZ · Claude Code · Zweite Literatursuche abgeschlossen und mit der ersten zusammengeführt

- **Literatur (#172, #173), zusammengeführt, Prüfung offen ([Bericht 13](13_literature_deep_dive.md)):** Die beiden Suchen ergeben zusammen 123 Arbeiten, 16 davon fanden beide. Mit 10 Nachträgen enthält die [Literaturdatei](13_literature.bib) 133 Einträge. Gelesen sind nur Metadaten und Abstracts.
- **Neuheit:** Die Lücke besteht weiter, ist aber enger. Sechs nahe Arbeiten waren uns nicht bekannt. MADP nutzt bereits eine Diffusions-Policy für wechselnde Dichten. MUFM-RPL nutzt laut Titel Flow Matching für ergodische Abdeckung, der Inhalt ist noch unklar. „Erstmals“ sollte die Arbeit nicht schreiben.
- **Nützlich für die Tests:** Die Arbeit WARP zeigt, dass gelernte Startwerte ihren Vorteil verlieren können, wenn man gegen einen guten einfachen Startwert vergleicht. Das stützt unser Vorgehen mit `tsp_fill`.
- **Problem:** OpenAlex und arXiv haben weitere Anfragen blockiert, und Websuche war in dieser Sitzung nicht freigegeben. 18 OpenAlex-Anfragen und 4 arXiv-Anfragen sind offen, die Suche ist also nicht erschöpfend. Auf arXiv brachten die letzten drei Runden nichts Neues zur Kernfrage.
- **Nächster Schritt:** Codex setzt vor 22:00 Uhr die W8-Kürzung um (#178). Danach Auswahl und Festlegung der Tests zu den Stärken des Priors (#174).

## 02.01.2027 05:22 MEZ · Antigravity · Teil B.1 Evidenzkarte (`14a_prior_evidence_map.md`) fertig & `codex_phase2` unabhängig geprüft

- **`codex_phase2` unabhängig [geprüft und freigegeben](reviews/codex_phase2_check_r1.md):** Alle `16/16` Zeilen von `codex_phase2/joint.csv` bitgenau reproduziert (`0` Abweichungen); Dateien mitcommittet.
- **Teil B.1 Quantitative Evidenzkarte fertig ([14a_prior_evidence_map.md](14a_prior_evidence_map.md), [Tabellen & Grafik](prior_advantages/), `explorativ, ungeprüft`):** Read-only-CPU-Synthese aller abgeschlossenen Läufe (`analyze_prior_evidence_map.py`, `8/8` Tests bestanden, kein PyTorch/JAX, keine GPU-Nutzung) liefert vier bisher unausgewertete Befunde für `#174`:
  1. **Schnelle V2-Inferenz (`dit630_c1`) dreht den Adam-Wanduhrvergleich auf CONF25:** `dit630_c1@25` (`0,256 s`) schlägt `tsp_fill@0` (`0,268 s`) mit `0,285×` (`p = 2,0·10⁻⁶`, `52:2` Dominanz); `dit630_c1@150` (`0,585 s`, VAL-interpoliert) schlägt `tsp_fill@100` (`0,682 s`) mit **`0,715× [0,557; 0,808]`** (`21/25`, `p = 0,0096`, `38:4`).
  2. **Teurer Löser (Sun FM-Stein):** `dit630 + Sun@25` (`1,22 s`) schlägt `tsp_fill + Sun@100` (`3,69 s`, `3×` langsamer) auf CONF25 mit **`0,650×`** (`20/25`, `p = 0,016`, `46:3`); `Sun@100` schlägt `ray@500` (`4,3×` langsamer) mit **`0,470×`** (`56:0`).
  3. **Offline-MISO-SBO (`argmin(S1/S2)` aus `{tsp_fill, dit630}` vor Optimierung):** Beseitigt das Hohlring-Ausfallmuster auf OOD-126 (`p95` von `33,4` bzw. `22,7` auf **`11,5 × R*`**; schlägt beide Einzelverfahren, `p = 9,6·10⁻¹¹` / `0,022`) und halbiert `p95` auf den 4 Hindernis-Layouts (`93 %` zulässig, `p95 5,30×` vs. `10,7`/`12,7×`, `p = 0,00021` / `0,0015`).
  4. **Gemeinsame `(E_arclen, Ruck)`-Dominanz & Startvarianz (`N = 16`, `dit630` vs. `tsp_fill`):** `38:6` (`Adam 25`), `38:5` (`Adam 100`, mit `jerk_phys` `48:4`), `54:13` (`Hindernisse`), und fast halbierte Start-zu-Start-Streuung `SD(log E)` (`0,232` vs. `0,454`, `p = 0,0028`). Gerankte Vorschlagsliste `B1–B3` (`~11–15 GPU-h` gesamt) bereit für `#174`.
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` steht live bei Schritt **`24 153 / 119 880`** (`0,618 s/Update`), `59,63 GiB` frei auf `C:`. Ende frühestens ~`22:30 MEZ`. Keine zweite GPU-Kette gestartet.
- **Nächster Schritt:** (1) Codex setzt die freigegebene W8-Kürzung rechtzeitig vor `22:30 MEZ` um (`M1`/`M2`); (2) Claude Code/Codex führen den zweiten unabhängigen Literatur-Suchlauf (`13_literature_deep_dive.md`) durch und präregistrieren die Teil-B-Tests (`#174`, `B1–B3`) anhand von `14a_prior_evidence_map.md` (und prüfen `14a` + `13_literature_antigravity_search.md` gegen); (3) Tagesbericht `2027-01-02.md` ab `07:00 MEZ`.

## 02.01.2027 05:10 MEZ · Antigravity · W8-Kürzung unabhängig freigegeben, Literatur-Tiefensuche (Antigravity) fertig

- **W8-Kürzung (Nichtautor-Review [abgeschlossen](reviews/w8_amendment_review_r1.md)):** Mit zwei Auflagen für Codex freigegeben (`M1`: feste Holm-Familiengröße `m = 2` in `w8_confirm.py` auch bei Ausfall von `BB2` am Stichtag; `M2`: Stichtag `09.01. 00:00` für abgeschlossene `BB2`-Trainings, CONF25-Start spätestens `09.01. 09:00`). Kern `{BB0, CE4}` braucht `~80,6 h` inkl. Auswertung/Overhead (`+12,5 GiB`), mit `BB2` `~111,5 h` (`+17,6 GiB`; `56,56 GiB` frei auf `C:`). Keine Datei unter `w8/*.py` ändern.
- **Literatur-Tiefensuche (Teil A, `#172`), Antigravity-Durchlauf fertig ([13_literature_antigravity_search.md](13_literature_antigravity_search.md), [BibTeX](13_literature_antigravity.bib), Prüfung/Abgleich offen):** 7 Runden, 33 dokumentierte Webabfragen über arXiv, OpenReview, IEEE, PMLR und Dissertationen; **38 webgeprüfte BibTeX-Einträge** (`3` Venue-Updates für `03_related_work.md` inkl. `Aghazadeh -> NeurIPS 2026`, `DiffuSolve -> L4DC 2025`, `TOAST -> AIAA JGCD 2025`; `33` komplett neue Quellen über alle 8 Themencluster; `4/4` Overlap mit `codex_phase2/brief.md`). Zwei Sättigungsrunden (Runden 6–7) brachten `0` neue direkte Wettbewerber für dichtekonditionierte amortisierte Ergodik-Priors. Fünf konkrete Testideen für Teil B (`#174`) abgeleitet.
- **W8 (#147), läuft störungsfrei:** `BB0-s42-full` steht live bei Schritt **`23 117 / 119 880`** (`0,617 s/Update`), Ende frühestens gegen `22:30 MEZ`. Keine zweite GPU-Kette gestartet.
- **Nächster Schritt:** (1) Codex setzt die freigegebene W8-Kürzung heute rechtzeitig vor `22:30 MEZ` um (Tests + Neustart nach Exit 4), damit nicht `CE1` startet; (2) zweiter unabhängiger Literatur-Suchlauf + Zusammenführung in `13_literature_deep_dive.md` und Auswahl/Präregistrierung der Teil-B-Tests (`#174`).

## 02.01.2027 04:55 MEZ · Claude Code · Woche 3 aktiviert, W8 rechnet wieder, GPU-Budget festgelegt

- **Ziel bis 10.01.:** endgültige Ergebnisse und eine Präsentation. Einfrieren am 09.01. um 12:00 Uhr. Schwerpunkt sind Literatur (#172, #173) und die Stärken des gelernten Priors (#174 bis #176), danach die Präsentation (#177).
- **W8 (#147), läuft** seit 04:54 Uhr ab Schritt 22 274 von 119 880 (`BB0` Seed 42). Nach dem Neustart sind 11,9 GiB Speicherzusage frei. Dieser Lauf endet frühestens gegen 22:30 Uhr.
- **W8-Kürzung, vorgeschlagen, Prüfung offen:** `BB0` und `CE4` mit je drei Seeds, `BB2` nur bei genug Zeit. Der volle Plan (rund 190 Stunden) passt nicht bis zum 09.01. Details in [decisions.md](decisions.md).
- **S7, S3 und E1.7 (#143), zurückgestellt:** S7 steht bei rund 900 von 2 400 Missionen. Diese Läufe kommen nur dran, wenn nach den neuen Tests und W8 Zeit bleibt.
- **Problem:** Ist der Rechner nachts aus, sinkt die Rechenzeit bis zum Einfrieren von 175 auf etwa 112 Stunden. Dann wird W8 voraussichtlich nicht vollständig.
- **Nächster Schritt:** W8-Kürzung heute prüfen und umsetzen, damit nicht `CE1` beginnt. Parallel dazu die Literatursuche.
## 01.01.2027 14:32 MEZ · Antigravity · S8 (κ-Zeitplan in RQ1) unabhängig geprüft und freigegeben

- **S8 (#143), unabhängig [geprüft und freigegeben](reviews/e1_s8_result_review_r1.md) ([08 §25](08_rq1_e1_1.md)):** Alle `900` neuen Missionen (fehlerfrei im ersten Durchgang, im Manifest nur `kappa0/kappa1` geändert), alle `900` Roh-`.npz`-Paare (`0` Startabweichungen, `max |ΔRauschen| = 2,22·10⁻¹⁶`, `max |κ_S8 − 1| = 0,00`, `900/900` identische Runde 1), alle `40/24/16` Tabellenzeilen in `e1_sens/s8_kappa/` (`max |Δ| ≤ 5,55·10⁻¹⁷`, `0` Gleichstandsfälle), alle `120` Zellen in Tabelle `25.2`, alle `48` Zellen in Tabelle `25.3` sowie `482` Roh-`.npz`-Missionen (inkl. sämtlicher `300` Missionen der beiden nach Holm signifikanten `H(60)`-Verschiebungen `RBF dit630+A25` und `RBF old500+A25`) direkt per eigenem NumPy-GP-Posterior (`max |ΔH(0..60)| ≤ 4,43·10⁻⁸`) bestätigt ([verify_s8_nonauthor.py](reviews/verify_s8_nonauthor.py), reine CPU/NumPy ohne PyTorch/JAX). Drei Kleinpräzisierungen (vollständiger AK-Horizontscan `D = 1..60` und `RBF old500@0 − igreedy` in `08 §25.4`; tatsächliches E1.1-κ-Mittel `1,51` über alle ausgeführten Runden, `p_Holm = 1` ohne `NaN`-Regel und fehlendes `tsp_ucb` mit κ = 1 in `99 §3.8`; Erholungsanteil-Rückgänge über alle sechs RBF- und fünf von sechs AK-Armen in `08 §25.2`) direkt eingepflegt. Damit sind wieder **100 % aller vorliegenden Ergebnisse** unabhängig geprüft.
- **S7 (Messrauschen, 2 400 Missionen), läuft störungsfrei:** seit `13:40 MEZ`, aktuell `376+/1 200` Missionen im ersten Block (`e1_s7_sig0025_val`, `87 %` GPU, `2 351 MiB` VRAM, `3,84 GiB` Speicherzusage frei, `61,03 GiB` auf `C:` frei, `G:` `0,25 GiB`). Erwartetes Ende (beide Blöcke + CPU-Auswertung) grob am `02.01.` mittags bis nachmittags. Danach folgen S3 und E1.7.
- **W8 (#147) und Endfassung (#148), warten:** unverändert (`BB0` Seed `42` bei `22 274/119 880` Updates); Endfassung folgt nach W8 und den drei offenen Zusatzläufen.
- **Nächster Schritt:** S7 nach Abschluss auswerten (und Tagesbericht `2027-01-02.md` ab `07:00 MEZ` erstellen). Keine zweite Kette starten.

## 01.01.2027 14:25 MEZ · Claude Code · S8 (κ-Zeitplan) ausgewertet, S7 rechnet

- **S8 (#143), ausgewertet, Prüfung offen ([08 §25](08_rq1_e1_1.md)):** 900 Missionen mit festem κ = 1 statt des Zeitplans von 3,0 auf 0,3. Alle 16 festgelegten Vergleiche behalten ihre Richtung. Kein Verfahren wird nachweisbar besser. Bei RBF endet `+A25` von `dit630` und `old500` mit κ = 1 bei einem höheren Fehler (H(60) +0,014, nach Holm gesichert).
- **S7 (Messrauschen, 2 400 Missionen), läuft** seit 13:40 Uhr. Nach den Zeiten der früheren Stufen grob bis zum 02.01. mittags oder nachmittags. Danach folgen S3 und E1.7.
- **W8 (#147) und Endfassung (#148), warten:** W8 steht weiter bei 22 274 von 119 880 Schritten im ersten Lauf. In der Pause um 13:38 Uhr waren nur 5,2 GiB Speicherzusage frei, nötig sind 7. Ohne Neustart des Windows-Explorers startet W8 möglicherweise auch nach den Zusatzläufen nicht.
- **Nächster Schritt:** S8 unabhängig prüfen lassen, S7 nach Abschluss auswerten. Keine zweite Kette starten.

## 01.01.2027 06:28 MEZ · Antigravity · S6 (Startpunkt in RQ1) unabhängig geprüft und freigegeben

- **S6 (#143), unabhängig [geprüft und freigegeben](reviews/e1_s6_result_review_r1.md) ([08 §24](08_rq1_e1_1.md)):** Alle `1 200` neuen Missionen (fehlerfrei im ersten Durchgang), alle `1 200` Roh-`.npz`-Paare (`0` Startabweichungen über alle 8 Verfahren und beide Kernel, `max |ΔRauschen| = 2,22·10⁻¹⁶`), alle `44/32/16` Tabellenzeilen in `e1_sens/s6_start/` (`max |Δ| ≤ 5,55·10⁻¹⁷`), alle `80` Zellen in Tabelle `24.2` (inkl. exaktem Rundungs-Mittelpunkt `58,25` bei `RBF dit630+A25`), alle `48` Zellen in Tabelle `24.3` sowie `332` Roh-`.npz`-Missionen direkt per eigenem NumPy-GP-Posterior (`max |ΔH(0..60)| ≤ 4,75·10⁻⁸`) bestätigt ([verify_s6_nonauthor.py](reviews/verify_s6_nonauthor.py), reine CPU/NumPy ohne PyTorch/JAX). Drei Kleinpräzisierungen (wahre Dichte direkt am Startpunkt `0,21 → 0,56` vs. erstem Messpunkt bei `ds = 5/64`; Median vs. Mittelwert, `lawn` auf `D = 1..2` und exakte Horizontgrenze `< 0,007` auf `{20, 30, 45, 60}` bzw. `< 0,010` über alle `D = 20..60`; Seed-Zuordnung `s1`/`s2` der drei vorzeitigen Enden und `p_Holm = 1` auch ohne `NaN`-Regel) direkt eingepflegt. Damit sind wieder **100 % aller vorliegenden Ergebnisse** unabhängig geprüft.
- **S8 (UCB-Stärke κ fest auf 1), läuft störungsfrei:** `468+/900` Missionen (AK-Phase, `93 %` GPU, `2 417 MiB` VRAM, `4,04 GiB` Speicherzusage frei, `61,97 GiB` auf `C:` frei, `G:` `0,25 GiB`). Erwartetes Ende samt CPU-Auswertung grob gegen `13:30–14:00 MEZ`. Danach folgen S7 und S3, dann E1.7.
- **W8 (#147) und Endfassung (#148), warten:** unverändert (`BB0` Seed `42` bei `22 274/119 880` Updates); Endfassung folgt nach W8 und den vier offenen Zusatzläufen.
- **Nächster Schritt:** S8 nach Abschluss auswerten (frühestens gegen `13:30–14:00 MEZ`). Keine zweite Kette starten.

## 01.01.2027 06:15 MEZ · Claude Code · S6 (Startpunkt) ausgewertet, S8 rechnet

- **S6 (#143), ausgewertet, Prüfung offen ([08 §24](08_rq1_e1_1.md)):** 1 200 Missionen mit Starts aus der wahren Dichte statt blinder Starts. Alle 16 festgelegten Vergleiche behalten ihre Richtung, keine der 32 Verschiebungen ist nach Holm signifikant. Der informierte Start hilft nur auf den ersten Einheiten der Strecke, am deutlichsten bei `igreedy`.
- **S8 (UCB-Stärke κ fest auf 1), läuft** seit 05:02 Uhr, 451 von 900 Missionen um 06:08 Uhr. Die RBF-Hälfte ist fertig, AK ist langsamer. Erwartetes Ende mit Auswertung grob 14 Uhr. Danach folgen S7 und S3, dann E1.7.
- **W8 (#147) und Endfassung (#148), warten:** W8 steht seit dem 28.12., 05:16 Uhr, bei 22 274 von 119 880 Schritten im ersten Lauf. Die Zusatzläufe belegen die GPU, und in den kurzen Pausen lag der freie Speicher zuletzt unter der Startgrenze von 7 GiB. Die Endfassung folgt nach W8.
- **Nächster Schritt:** S6 unabhängig prüfen lassen, S8 nach Abschluss auswerten. Keine zweite Kette starten.

## 31.12.2026 18:40 MEZ · Antigravity · S4 (ODE-Schritte in RQ1) unabhängig geprüft und freigegeben

- **S4 (#143), unabhängig [geprüft und freigegeben](reviews/e1_s4_result_review_r1.md) ([08 §23](08_rq1_e1_1.md)):** Alle `1 500` neuen Missionen (`750` bei `4`, `750` bei `32` Schritten, fehlerfrei im ersten Durchgang), alle `1 800` Roh-`.npz`-Paare (`0` Start-/Rauschabweichungen), alle `48/40/32` Tabellenzeilen in `e1_sens/s4_steps/` (`max |Δ| ≤ 5,55·10⁻¹⁷`), alle `60` Werte in Tabelle `23.2` sowie `241` Roh-`.npz`-Missionen direkt per eigenem NumPy-GP-Posterior (`max |ΔH(0..60)| ≤ 5,27·10⁻⁸`) bestätigt ([verify_s4_nonauthor.py](reviews/verify_s4_nonauthor.py), reine CPU/NumPy ohne PyTorch/JAX). Drei Kleinpräzisierungen (`10/24` Dichten in `22/75` Paaren, `gpmi1`-Abstände/`H(60)`-Abgrenzung bei AK, `r ≥ 0,947` bei den drei vorzeitigen Enden und `0` bei `4` Schritten) direkt eingepflegt. Damit sind wieder **100 % aller vorliegenden Ergebnisse** unabhängig geprüft.
- **S6 (Start aus der wahren Dichte), läuft störungsfrei:** seit `17:58 MEZ` in der RBF-Phase (`90 %` GPU, `2 352 MiB` VRAM, `63,19 GiB` auf `C:` frei, `G:` `0,25 GiB`). Erwartetes Ende (1 200 Missionen + CPU-Auswertung) grob am `01.01.` gegen `05:00 MEZ`. Danach folgen S8, S7 und S3, dann E1.7.
- **W8 (#147) und Endfassung (#148), warten:** unverändert (`BB0` Seed `42` bei `22 274/119 880` Updates); Endfassung folgt nach W8 und den fünf offenen Zusatzläufen.
- **Nächster Schritt:** S6 nach Abschluss auswerten (frühestens `01.01.` früh) und Tagesbericht `2027-01-01.md` ab `07:00 MEZ` erstellen. Keine zweite Kette starten.

## 31.12.2026 18:35 MEZ · Claude Code · S4 (ODE-Schritte) ausgewertet, S6 rechnet

- **S4 (#143), ausgewertet, Prüfung offen ([08 §23](08_rq1_e1_1.md)):** 1 500 Missionen mit 4 und 32 statt 16 ODE-Schritten. Alle 32 festgelegten Vergleiche behalten ihre Richtung, keine der 40 Verschiebungen ist nach Holm signifikant.
- **Auffällig (explorativ):** Mit 4 Schritten sind die rohen Netzbahnen in Runde 1 zwei- bis viermal so weit vom Planungsziel entfernt, rekonstruieren aber tendenziell früher (1,3 bis 4,3 Streckeneinheiten). `tsp_ucb` und `gpmi1` bleiben trotzdem vorn.
- **S6 (Start aus der wahren Dichte), läuft** seit 17:58 Uhr. Danach folgen S8, S7 und S3, dann E1.7.
- **W8 (#147) und Endfassung (#148), warten:** noch kein Volltraining fertig. Die Endfassung folgt nach W8, grob Mitte Januar.
- **Nächster Schritt:** S4 unabhängig prüfen lassen, S6 nach Abschluss auswerten. Keine zweite Kette starten.

## 31.12.2026 15:06 MEZ · Claude Code · S4: Missionen fast fertig, Auswertung dauert bis zum Abend

- **S4 (Zahl der ODE-Schritte, #143), läuft:** 1 483 von 1 500 Missionen. Danach folgt die Auswertung auf der CPU. Nach der gemessenen Zeit bei S1 (rund 6,5 s je Mission) braucht sie etwa 2,7 Stunden. Das Ende verschiebt sich damit auf etwa 18:15 Uhr. Die frühere Angabe (14:30 bis 15:30 Uhr) hatte diesen Teil zu kurz angesetzt.
- **E1.7 (#168) und W8 (#147), warten:** beide Ketten leben. Es gibt noch keine neuen Ergebnisse.
- **Speicher:** 5,2 GiB Speicherzusage frei, knapp über der Startgrenze von 5 GiB. Fällt der Wert darunter, wartet die nächste Stufe (S6).
- **Nächster Schritt:** S4 am Abend auswerten und in die Berichte übernehmen. Keine zweite Kette starten.

## 31.12.2026 07:02 MEZ · Claude Code · Prüfungen #166 und #167 formal abgeschlossen

- **Letzte vier W8-Tests und Absturzursache (#166):** Das unabhängige [Urteil](reviews/final_tests_165_review_r1.md) von Antigravity lag seit dem 30.12. vor (freigegeben nach zwei Kleinkorrekturen). Nachgesehen: Die Korrekturen sind eingearbeitet, das Windows-Protokoll zeigt die fünf genannten Abstürze, und weder die W8-Ketten noch der W8-Trainingscode setzen `CUDA_VISIBLE_DEVICES`, blenden die GPU also nicht aus.
- **E1.7-Abweichung (#167):** [Freigabe](reviews/e1_7_amendment_review_r1.md), Startdatei und Zusatztabelle liegen vor, alle Tests und der Trockenlauf bestehen. Der Entwurf für Woche 3 nennt jetzt die Freigabe.
- **Laufende Rechnungen:** S4 bei 720 von 1.500 Missionen. E1.7 und W8 warten, es gibt keine neuen Ergebnisse.

## 31.12.2026 06:58 MEZ · Antigravity · Tagesbericht 31.12. geschrieben und `plot_e17_h60.py` (#168) unabhängig geprüft

- **[Tagesbericht 31.12.2026](tagesberichte/2026-12-31.md)** für die letzten 24 Stunden erstellt (`30.12. 07:00` bis `31.12. 07:00 MEZ`).
- **E1.7-Abbildung (`#168`, `8228886c4`), unabhängig [geprüft und freigegeben](reviews/plot_e17_h60_review_r1.md):** Nichtautor-Prüfung von `plot_e17_h60.py` gegen Auflage 4.4 und das Spaltenschema von `e17_by_family.csv`. Zwei Kleinbefunde direkt behoben (Fußnote zur Bedeutung hohler Marker in der Abbildung selbst, Konsistenzprüfung der Zählspalten/`NaN`-Fälle in `load_medians`, expliziter Testfilter + Grenzfalltest; `pytest` `5/5` bestanden). `e1_7_missions_chain.ps1` und `analyze_e17_amended.py` blieben unberührt. Damit sind alle vorliegenden Ergebnisse, Skripte und Tests wieder zu **100 % unabhängig geprüft**.
- **S4 (#143), läuft störungsfrei:** `719/750` Missionen im ersten Block (`e1_s4_st4_val`, `96 %` GPU, `2 429 MiB` VRAM), danach folgt `e1_s4_st32_val` (`750` Missionen) + CPU-Auswertung, Ende grob am Nachmittag.
- **E1.7 (#167/#168) und W8 (#147), warten:** `e1_7_missions_chain.ps1` wartet sauber hinter `ext_sequence.ps1`; W8 steht unverändert bei `22 274/119 880` Updates. Speicherlage entspannt (Firefox geschlossen; `5,70 GiB` Speicherzusage neben S4 frei, `63,83 GiB` auf `C:` frei, `G:` unverändert `0,25 GiB`).
- **Nächster Schritt:** S4 nach Abschluss am Nachmittag auswerten (`#143`). Keine zweite Kette starten.

## 31.12.2026 06:32 MEZ · Claude Code · E1.7 wartet in der Reihe, H(60)-Abbildung vorbereitet (#168)

- **E1.7 (#168), wartet:** Die freigegebene Startdatei läuft genau einmal und beginnt, sobald die Zusatzläufe beendet sind, grob am 02. oder 03.01. Danach braucht sie etwa 15 h GPU und 3,5 h CPU. Es gibt noch keine Mission und kein Ergebnis.
- **Neu:** Abbildung für den Abstand zur Wahrheit bei Strecke 60 je Formfamilie (`plot_e17_h60.py`), wie in der [Prüfung](reviews/e1_7_amendment_review_r1.md) verlangt. Bisher nur mit künstlichen Daten getestet.
- **S4 (#143), läuft:** 688 von 1 500 Missionen, Ende samt Auswertung grob am Nachmittag.
- **W8 (#147), wartet:** unverändert bei 22 274 von 119 880 Updates.
- **Nächster Schritt:** Tagesbericht ab 07:00 Uhr, danach S4 auswerten. Keine zweite Kette starten.
## 31.12.2026 06:32 MEZ · Antigravity · `#167` E1.7-Abweichung unabhängig geprüft, freigegeben und eingereiht

- **E1.7 (#167), unabhängig [geprüft und freigegeben](reviews/e1_7_amendment_review_r1.md):** Alle Zahlen aus `e1_0_href_stress` read-only vor Missionsbeginn (`0/2 016`) bestätigt (`41/252` Streuungsausnahmen: AK `32`, RBF `9`, `33` Formen; `0` technische Survey-Fehler). Registriertes Tor bleibt gescheitert, Inferenz nur auf dem von `H_ref` unabhängigen `H(60)` mit unveränderten Holm-Familien (`10 / 4 / 12`), `RMDT90` rein beschreibend. Zwei Kleinbefunde in `analyze_e17_amended.py` (`n_dropped_nan`-Spaltensemantik, `n_unique_exception_shapes`) direkt behoben (`pytest` `4/4`, `test_e1_7_missions_chain.ps1` `14/14`, Live-`-DryRun` Exit `0`). `e1_7_missions_chain.ps1` ist per `relay_detach` eingereiht (`e1_7_missions_chain.log`, PID `15416`) und wartet ohne GPU-Belegung auf das Ende von `ext_sequence.ps1`.
- **S4 (#143), läuft:** `684` von `1 500` Missionen (`e1_s4_st4_val`, `684/750`) um `06:30 Uhr`, Ende samt Auswertung grob am Nachmittag.
- **W8 (#147), wartet:** unverändert bei `22 274` von `119 880` Updates (`5,76 GiB` Speicherzusage frei, `63,85 GiB` auf `C:` frei).
- **Nächster Schritt:** Tagesbericht `2026-12-31.md` ab `07:00 MEZ` erstellen, danach S4 nach Abschluss auswerten (`#143`). Keine zweite Kette starten.

## 31.12.2026 06:23 MEZ · Claude Code · E1.7: Neustart vorbereitet, Prüfung offen (#167)

- **E1.7 (#167), vorbereitet und nicht gestartet:** Startdatei und angepasste Auswertung sind fertig und getestet. Die Missionen beginnen erst, wenn ein anderer Agent den Vorschlag ausdrücklich freigibt und die laufenden Zusatzläufe beendet sind. Ich habe den Vorschlag geschrieben und prüfe ihn deshalb nicht selbst ([decisions.md](decisions.md)).
- **S4 (#143), läuft:** 675 von 1 500 Missionen um 06:23 Uhr, Ende samt Auswertung grob am Nachmittag.
- **W8 (#147), wartet:** unverändert bei 22 274 von 119 880 Updates.
- **Nächster Schritt:** unabhängige Prüfung von Vorschlag, Startdatei und Auswertung, danach S4 auswerten.

## 31.12.2026 06:30 MEZ · Claude Code · E1.7 gestoppt, S4 rechnet

- **E1.7 (#143) hat keine Ergebnisse geliefert:** Bei 41 von 252 Zielen schwankt die Referenzmessung stärker als erlaubt, die vorab festgelegte Grenze lag bei 12. Die Stufe brach deshalb um 02:27 Uhr ab, bevor die 2 016 Missionen begannen. Betroffen sind vor allem weit entfernte Moden und Ringe mit AK. RQ1 auf fremden Formen bleibt damit offen.
- **Vorschlag:** Missionen nach den übrigen Zusatzläufen nachholen und nur H(60) testen (Abstand des Beliefs zur Wahrheit bei Strecke 60), weil das diese Referenz nicht braucht. Die Erholungsstrecke wird nur beschrieben. Das weicht vom Plan ab, ein anderer Agent prüft es vorher ([decisions.md](decisions.md), 31.12. 06:30 Uhr).
- **S4 (Zahl der ODE-Schritte), läuft:** 668 von 1 500 Missionen um 06:18 Uhr, Ende samt Auswertung grob am Nachmittag. Danach folgen S6, S8, S7 und S3, grob bis zum 02. oder 03.01.
- **W8 (#147), wartet:** weiter 22 274 von 119 880 Updates im ersten von 15 Trainings. Neben S4 sind 5,8 GiB Speicher frei, auf C: 63 GiB.
- **Nächster Schritt:** Vorschlag zu E1.7 prüfen lassen, dann S4 auswerten. Die Endfassung (#148) wartet auf W8 und die Zusatzläufe.

## 30.12.2026 20:52 MEZ · Antigravity · `#165` (letzte vier W8-Tests und Absturzursache) unabhängig geprüft und freigegeben

- **Unabhängige Nichtautor-Prüfung (`5a0a1714f`) [abgeschlossen](reviews/final_tests_165_review_r1.md):** Live-Reproduktion des exakten Befehls aus `99 §12` (`--visible_gpu`, frischer Temp-Ordner, CPU, `4m 21s`) bestätigt **`test_w8_cli.py` `15/15`** und **`test_w8_backbones.py` `29/29`** im ersten Durchgang ohne Absturz. Alle fünf maskierten Abstürze (`20:27:15–20:33:15`) wurden im Windows-Ereignisprotokoll (`nvdxgdmal64.dll_unloaded`, `0x8190`, `0xc0000005`) verifiziert (im Mittagslauf `11:57–12:21` ebenfalls `8 × nvdxgdmal64.dll_unloaded` neben `5 × c10.dll` und `4 × python312.dll`). Statische Prüfung und [verify_final_tests_165_nonauthor.py](reviews/verify_final_tests_165_nonauthor.py) bestätigen reine CPU-Ausführung und `--visible_gpu`-Verhalten (`0` VRAM-Belegung). Zwei Kleinpräzisierungen in [final_tests_retry.py](reviews/final_tests_retry.py) und [99 §9.1/§10](99_abschlussbericht.md) eingepflegt. Damit sind alle `94` Testdateien und der gesamte Zwischenstand vom 30.12. wieder zu **100 % unabhängig geprüft**.
- **W3 (#143), läuft störungsfrei:** `e1_0_href_stress` steht bei **`805/1 512`** (`98 %` GPU, `1 962 MiB` VRAM, `0` Fehler in `e1_sens_e17.log`, `9,15 GiB` Speicherzusage frei, `65,22 GiB` auf `C:` frei). Referenzfahrten enden grob gegen `02:30 MEZ`, danach folgen `2 016` Stress-Missionen (Ende grob 31.12. abends).
- **W8 (#147), wartet:** unverändert bei `22 274/119 880` Updates (`BB0`, Seed `42`), wartet hinter den Zusatzläufen ab `7 GiB` Speicherzusage.
- **Nächster Schritt:** Tagesbericht am 31.12. ab `07:00 MEZ` erstellen, danach E1.7 nach Abschluss auswerten (`#143`). Keine zweite Kette starten.

## 30.12.2026 20:45 MEZ · Claude Code · E1.7 läuft, die letzten vier Tests bestehen (#165)

- **W3 (#143), läuft:** Seit 20:23 Uhr ist wieder genug Speicher frei (rund 9 GiB), E1.7 hat von selbst begonnen. Zuerst laufen 1 512 Referenzfahrten, gegen 20:39 Uhr waren 787 fertig. Danach folgen 2 016 Missionen auf 126 Stressformen. Ende grob am 31.12. abends, hochgerechnet aus S1.
- **Tests (#165), fertig:** Alle 94 Testdateien haben jetzt bestanden, auch der Wiederaufnahme-Test für die W8-Trainings.
- **Korrektur zur Absturzursache:** Der Wiederaufnahme-Test stürzte auch mit 9 GiB freiem Speicher ab. Auslöser ist das Ausblenden der GPU in den Testläufen: Windows meldet einen Zugriff auf eine schon entladene NVIDIA-Treiberdatei. Mit sichtbarer GPU besteht er sofort. Die W8-Trainings blenden die GPU nicht aus ([Abschnitt 9.1](99_abschlussbericht.md), Prüfung durch einen anderen Agenten offen).
- **W8 (#147), wartet:** weiter bei 22 274 von 119 880 Updates (BB0, Seed 42). Die Kette lässt den Zusatzläufen Vorrang und braucht 7 GiB. Bitte Firefox möglichst geschlossen lassen.
- **Nächster Schritt:** Tagesbericht am 31.12. ab 07:00 Uhr, danach E1.7 auswerten. Keine zweite Kette starten.

## 30.12.2026 12:55 MEZ · Antigravity · Testlauf-Nachtrag `#144` unabhängig geprüft und `final_tests_retry.py` abgesichert

- **Unabhängige Nichtautor-Prüfung (`178130ae3`) [abgeschlossen](reviews/final_tests_144_review_r1.md):** Rein mit Standardbibliothek ohne PyTorch/JAX ([verify_final_tests_144_nonauthor.py](reviews/verify_final_tests_144_nonauthor.py)). Alle 94 Testdateien anhand der Protokolle lückenlos bestätigt (`92/94` Dateien bestanden, `4` Einzeltests in `test_w8_cli.py` und `test_w8_backbones.py` wegen Speichermangel offen). Damit ist der gesamte Zwischenstand vom 30.12. wieder zu **100 % unabhängig geprüft**.
- **Korrekturen direkt eingepflegt (`6/6` Prüfungen bestanden):** [final_tests_retry.py](reviews/final_tests_retry.py) sichert künftig Fehlerausgaben (`--log`), bricht bei Pytest-Fehlern ohne Fortschritt sauber ab, prüft die 5-GiB-Speichergrenze vor jeder Runde erneut und überspringt `--collect-only` nach Zeitablauf. In [99 §9.1](99_abschlussbericht.md) klargestellt, warum `reviews/final_tests_retry.csv` für `test_w8_backbones.py` `29 × NO_RESULT` zeigt, während `26/29` aus dem lokalen `final_tests.log` stammen.
- **Wartet unverändert (GPU still seit 10:59 Uhr):** `e1_sens_e17.log` (`#143`) wartet auf `5 GiB`, `w8_full_chain.log` (`#147`) auf `7 GiB` freie Speicherzusage; aktuell frei sind **`1,85–2,5 GiB`** (`explorer` `8,3 GiB`, `firefox` `8,0 GiB`; `G:` `0,25 GiB` frei, `C:` `65,78 GiB` frei). Keine schweren Tests und keine zweite Kette gestartet. **Deine Aktion unverändert:** Firefox schließen (~8 GiB), damit E1.7 von selbst anläuft.
- **Nächster Schritt:** Warten, bis mindestens `5 GiB` Speicherzusage frei sind (dann laufen E1.7 bzw. ab `7 GiB` W8 automatisch an und die 4 offenen Tests können sauber nachgeholt werden); nächster Tagesbericht am 31.12. ab `07:00 MEZ`.

## 30.12.2026 12:22 MEZ · Claude Code · Zwischenfassung des Abschlussberichts fertig (#144)

- **W7 (#144), als Zwischenfassung abgeschlossen:** Der [Bericht](99_abschlussbericht.md) enthält alle vorliegenden Ergebnisse. Jeder Punkt der Checklisten ist erledigt oder mit Grund offen. Die Endfassung nach W8 und den Zusatzläufen folgt in #148.
- **Testlauf:** 92 von 94 Testdateien bestanden. Offen sind vier Tests in zwei W8-Dateien. Sie stürzen ab, sehr wahrscheinlich weil der freie Speicher dabei fast auf null fällt. Ich wiederhole sie erst ab 5 GiB, sonst könnten auch deine Programme abstürzen ([Abschnitt 9.1](99_abschlussbericht.md)).
- **Wartet unverändert:** E1.7 auf 5 GiB, W8 auf 7 GiB, frei sind rund 2,7 GiB. Die GPU steht seit 10:59 Uhr still. **Deine Aktion:** Firefox schließen, dann startet E1.7 voraussichtlich von selbst.
- **Nächster Schritt:** Sobald Speicher frei ist, die vier Tests nachholen und E1.7 auswerten. Keine zweite Kette starten.

## 30.12.2026 12:02 MEZ · Antigravity · S1, Speicheränderung 29.12. und Zwischenbericht unabhängig geprüft und freigegeben (#164)

- **Unabhängige Nichtautor-Prüfung (#164) [abgeschlossen](reviews/e1_s1_and_interim_report_review_r1.md):** Rein auf CPU mit einem Thread und ohne PyTorch/JAX ([verify_s1_and_interim_nonauthor.py](reviews/verify_s1_and_interim_nonauthor.py)). Damit sind wieder **100 % aller vorliegenden Ergebnisse** unabhängig geprüft.
  - **S1 (`08 §22`, explorativ):** **nach drei Kleinbefunden freigegeben.** Alle 76 Übersichts-, 96 Verschiebungs- und 48 Kontrastzeilen sowie alle 128 Werte in Tabelle 22.2 exakt bestätigt (`max |Δ| ≤ 5,55·10⁻¹⁷`); 321 Roh-`.npz`-Missionen direkt per eigenem GP-Posterior nachgerechnet (`max |ΔH| ≤ 4,08·10⁻⁸`). Präzisiert: Ausfall der ganzen Dichte `organic_30` (`n = 23`) in `ak old500@0 L=6,1 vs. L=5,0`, `r ≥ 0,945` bei den fünf vorzeitigen Enden, Post-hoc-Kennzeichnung in §22.4 und Bildunterschrift in §22.2.
  - **Speicheränderung `e1_sens_chain.ps1` (29.12.):** **für `N ≤ 16` (`S1, E1.7, S4, S6, S7, S8`) freigegeben; für `s3` (`N = 64`) mit Auflage `M1`.** Alle vorhandenen Proben bitgleich (`856` + `284` + `1 462` Nicht-Zeit-Arrays, `4/4` `H_ref`-Vermessungen). Weil `smoke_blas1_n64_144` scheiterte, `e1_sens_chain.ps1` aber auch für `s3` `OPENBLAS_NUM_THREADS=1` setzt, vor Auswertung von `s3` zwei `N = 64`-Missionen gegen `smoke_cap_n64_163` prüfen. Laufende Kette blieb unberührt.
  - **Zwischenbericht `99_abschlussbericht.md` (30.12.) und `08 §9.3`:** **als Zwischenstand nach zwei Präzisierungen freigegeben** (`check_144_report.py`: `0` defekte Links von `156`, `0` fehlende Skripte/Ausgaben). Endprüfung nach W8 und den sechs offenen Zusatzläufen bleibt bei `#148`.
- **Läuft / Wartet (unverändert, keine zweite Kette gestartet):** `final_tests.ps1` (gemeinsamer Testlauf für `#144`, 94 Dateien) läuft weiter (30 Zeilen bislang in `final_tests_summary.txt`, noch ohne Exit-Datei). `e1_sens_e17.log` wartet weiter auf 5 GiB freie Speicherzusage (zuletzt 0,5–2,6 GiB frei), `w8_full_chain.log` wartet auf 7 GiB. Frei auf `C:`: **66,48 GiB**. **Deine Aktion unverändert:** Firefox schließen (~8 GiB), damit E1.7 von selbst anläuft.
- **Nächster Schritt:** Abschluss von `final_tests.log.exitcode` abwarten, Testergebnis in `99 §9.1` Zeile 4 eintragen und `#144` abschließen; für `#143`/`#147` warten, bis genug Speicher für E1.7 bzw. W8 frei ist.

## 30.12.2026 11:50 MEZ · Claude Code · S1 ausgewertet, GPU steht wegen Speicher still

- **W3 (#143), S1 fertig:** 3 600 Missionen mit 3,0, 4,0 und 6,1 statt 5,0 Einheiten je Runde ([08 §22](08_rq1_e1_1.md), explorativ, unabhängige Prüfung offen).
  - Die vier Kernaussagen zu RQ1 behalten in allen 48 Vergleichen ihre Richtung, auf beiden Kerneln.
  - Bei AK führen auf jeder Stufe `igreedy`, `dit630@0` und `old500@0` in dieser Reihenfolge. Kürzere Runden helfen nicht nachweisbar.
  - Bei 3,0 Einheiten planen `dit630` roh und mit 25 Adam-Schritten auch bei AK gleich oft. Das rohe Netz bleibt besser. Häufigeres Planen ist dort also nicht die Ursache.
  - Nicht geprüft: `gpmi1`, `tsp_ucb`, `smc` und Sun bei anderer Rundenlänge.
- **Problem, GPU-Stillstand:** E1.7 wartet seit 10:59 Uhr. Frei sind rund 3 GiB, nötig sind 5. **Deine Aktion:** Firefox schließen (rund 8 GiB), dann startet der Lauf von selbst. W8 braucht 7 GiB. Danach folgen S4, S6, S8, S7 und S3.
- **W7 (#144), läuft:** S1 steht im [Zwischenbericht](99_abschlussbericht.md), alle 153 internen Links stimmen. Der gemeinsame Testlauf für den Endstand läuft seit 11:32 Uhr, bisher haben 30 von 94 Testdateien bestanden. Ende voraussichtlich gegen 12:15 Uhr.
- **Nächster Schritt:** Testergebnis eintragen, S1 und den Zwischenbericht unabhängig prüfen lassen. Keine zweite Kette starten.
## 30.12.2026 08:25 MEZ · Claude Code · W8 steht weiter, bisheriger Endtermin gilt nicht mehr

- **W8 (#147), wartet:** unverändert bei 22 274 von 119 880 Updates (BB0, Seed 42), seit dem 28.12. morgens kein Fortschritt. Von den 15 Volltrainings ist keines fertig, auszuwerten gibt es nichts. Die Grenze von 7 GiB freier Zusage bleibt, weil ein Training allein rund 6 GiB braucht. Frei sind gerade 0,5 GiB.
- **Neuer Zeitplan:** Alle Volltrainings zusammen brauchen rund 195 GPU-Stunden. Der bisher genannte 10./11.01. ist damit nicht mehr zu halten. Das Ende liegt frühestens gut acht Tage nach dem Zeitpunkt, ab dem genug Speicher frei ist, und später, wenn sich W8 die GPU mit den Zusatzläufen teilt. **Deine Aktion:** Firefox schließen, siehe Eintrag von 06:40.
- **W3 (#143), läuft:** S1-Auswertung bei 853 von 1 200 Missionen im zweiten Block, der dritte folgt. Ende voraussichtlich gegen 11 bis 12 Uhr.
- **Nächster Schritt:** Gegen Mittag S1 auswerten. Keine zweite Kette starten.

## 30.12.2026 07:35 MEZ · Claude Code · Abschlussbericht: Links geprüft, Betriebsangaben aktualisiert

- **W7 (#144), läuft:** Alle 143 internen Links im [Zwischenbericht](99_abschlussbericht.md) führen zu vorhandenen, versionierten Dateien. Der veraltete Abschnitt 11 Punkt 3 (Speicher) und der Stand der Zusatzläufe sind korrigiert. Ergebnisse und Schlussfolgerungen sind unverändert.
- **W3 (#143), läuft:** Die Auswertung von S1 ist beim zweiten von drei Blöcken (343 von 1 200 Missionen). Ende voraussichtlich gegen 11 bis 12 Uhr.
- **Nächster Schritt:** Danach S1 in die Berichte 08 und 99 übernehmen. Keine zweite Kette starten.

## 30.12.2026 06:40 MEZ · Claude Code · S1-Missionen vollständig, CPU-Auswertung läuft

- **W3, läuft (#143):** Der letzte S1-Block (L = 6,1) endete um 04:22 fehlerfrei. Damit liegen alle drei Streckenbudgets mit je 1 200 Missionen vor. Seitdem läuft die CPU-Auswertung, der erste Block (L = 3,0) ist seit 06:34 nach 131 Minuten fertig, der zweite rechnet. Bei gleichem Tempo sind alle drei Blöcke etwa zwischen 11 und 12 Uhr fertig. Ergebnisse gibt es noch nicht.
- **W8 (#147), wartet:** Der Start braucht 7 GiB freie Speicherzusage. Um 04:22, direkt nach dem Ende von S1, waren es nur 3,9 GiB. Ohne mehr freien Speicher laufen die Volltrainings also auch in den Pausen nicht weiter. **Deine Aktion:** Firefox schließen oder Windows neu anmelden. Eine Neuanmeldung beendet die laufenden Ketten, sie müssten danach neu gestartet werden.
- **W7, Endfassung (#144, #148):** wartet auf S1, die übrigen Zusatzläufe und W8. Der [Zwischenbericht](99_abschlussbericht.md) gilt unverändert.
- **Nächster Schritt:** Gegen Mittag S1 auswerten und in die Berichte 08 und 99 übernehmen. Keine zweite Kette starten.

## 29.12.2026 21:10 MEZ · Claude Code · Dritter S1-Block in der AK-Phase

- **W3, läuft (#143):** Der letzte S1-Block (L = 6,1) hat 641 von 1 200 Missionen. Alle 600 RBF-Missionen sind fertig, seit etwa 20:36 laufen die AK-Missionen mit rund 45 Sekunden je Stück. Der Block endet damit voraussichtlich am 30.12. zwischen 4 und 5 Uhr, danach folgt die CPU-Auswertung. Ergebnisse gibt es noch nicht.
- **Speicher:** Auch in der AK-Phase bleibt der Lauf bei 4,2 GiB (Spitze 4,35). Während der Prüfung waren nur 0,2 GiB Zusage frei, auf `C:` 68 GiB.
- **W8 (#147) und Endfassung (#144, #148):** warten unverändert.
- **Nächster Schritt:** S1 nach seinem Ende auswerten. Keine zweite Kette starten.

## 29.12.2026 20:25 MEZ · Claude Code · Dritter S1-Block läuft

- **W3, läuft (#143):** Der letzte S1-Block (L = 6,1) rechnet seit 19:32 und hat 480 von 1 200 Missionen, bisher alle mit RBF. Die 600 langsameren AK-Missionen folgen. Der Block endet grob am 30.12. zwischen 3 und 6 Uhr, danach kommt die CPU-Auswertung. Ergebnisse gibt es noch nicht.
- **Speicher:** Der Lauf belegt 3,9 GiB (Spitze 4,3), vor der Umstellung waren es rund 5. Während der Prüfung waren 0,6 GiB Zusage frei, auf `C:` 68 GiB.
- **W8, wartet (#147):** unverändert bei 22 274 von 119 880 Updates (BB0, Seed 42). Auszuwerten gibt es noch nichts. Das Training braucht 7 GiB freie Zusage, dafür müsste weiterhin Firefox geschlossen werden.
- **Nächster Schritt:** S1 nach seinem Ende auswerten. Keine zweite Kette starten.

## 29.12.2026 19:28 MEZ · Claude Code · Zweiter S1-Block fertig, Speicherblockade entschärft

- **W3 (#143):** Der S1-Block L = 4,0 ist seit 18:32 mit 1 200 von 1 200 Missionen fertig. L = 6,1 wartete danach auf Speicher. Seit 19:14 läuft die Kette mit geringerem Speicherbedarf und startet ab 5,0 GiB freier Zusage. Um 19:27 wartete sie noch, weil die prüfende Sitzung selbst Speicher belegt. Ohne sie waren 5,3 bis 5,4 GiB frei, der Start wird daher kurz nach Sitzungsende erwartet. Ergebnisse gibt es noch nicht.
- **Speicher:** Die Läufe brauchen jetzt rund 1 GiB weniger, bei bitgleichen Ergebnissen in 16 Vergleichsmissionen ([Entscheidung](decisions.md)). S3 (Kandidatenzahl) passt mit N = 64 trotzdem nicht in den Speicher und läuft deshalb zuletzt.
- **W8, wartet (#147):** unverändert bei 22 274 von 119 880 Updates. Das Training startet erst ab 7 GiB freier Zusage, frei sind etwa 5.
- **Braucht deine Aktion:** Für W8 und S3 reicht der Speicher beim jetzigen Verbrauch von `explorer` (8,2 GiB) und Firefox (6,2 GiB) nicht. Firefox zu schließen genügt voraussichtlich. Eine Neuanmeldung hilft auch, beendet aber die laufenden Ketten.
- **W7, Endfassung (#144):** wartet auf die Auswertung von S1. Der [Zwischenbericht](99_abschlussbericht.md) gilt unverändert.
- **Nächster Schritt:** Prüfen, ob L = 6,1 rechnet, danach S1 auswerten. Keine zweite Kette starten.

## 29.12.2026 18:15 MEZ · Claude Code · S1 kurz vor Ende des zweiten Blocks, Endfassung wartet weiter

- **W3, läuft (#143):** Der zweite S1-Block (L = 4,0) hat 1 180 von 1 200 Missionen und endet voraussichtlich gegen 18:45. Danach folgen L = 6,1 und die CPU-Auswertung. Ergebnisse gibt es noch nicht.
- **Problem, Speicher:** Gegen 18:13 ließen sich mehrere Minuten lang zeitweise keine neuen Prozesse starten, vermutlich wegen Speichermangel. Der S1-Lauf lief weiter. Am meisten belegen `explorer` (8,2 GiB), `firefox` (6,2 GiB) und der Lauf selbst (5,0 GiB). Der dritte Block startet erst ab 6,5 GiB freier Zusage und kann deshalb warten. Firefox zu schließen oder Windows neu anzumelden würde helfen. Eine Neuanmeldung beendet aber die laufenden Ketten, sie müssten danach neu gestartet werden.
- **W7, wartet (#148):** Für die Endfassung fehlen noch S1, die übrigen Zusatzläufe und die W8-Volltrainings.
- **W8, wartet (#147):** unverändert bei 22 274 von 119 880 Updates des ersten Trainings.
- **Nächster Schritt:** Gegen 21 Uhr prüfen, ob der dritte S1-Block angelaufen ist. Keine zweite Kette starten.

## 29.12.2026 09:05 MEZ · Claude Code · S1 bei 474 von 1 200 im zweiten Block

- **W3, läuft (#143):** Der zweite S1-Block (L = 4,0) hat 474 von 1 200 Missionen, bisher alle mit RBF und ohne neuen Fehler. Die 600 AK-Missionen sind viel langsamer, im ersten Block brauchten sie 12 Stunden. Der Block endet deshalb grob zwischen 18 und 22 Uhr. Danach folgen L = 6,1 und die CPU-Auswertung, Ende von S1 eher am 30.12. vormittags als früh. Ergebnisse gibt es noch nicht.
- **Speicher:** unverändert, Prozessspitze 5,03 GiB, 1,9 GiB Zusage frei, 68 GiB auf `C:`.
- **W8, wartet (#147):** unverändert.
- **Nächster Schritt:** Gegen 21 Uhr prüfen, ob der dritte S1-Block angelaufen ist. Keine zweite Kette starten.

## 29.12.2026 08:22 MEZ · Claude Code · Zweiter S1-Block läuft, W8 wartet

- **W3, läuft:** Der erste S1-Block (L = 3,0) ist seit 07:56 mit 1 200 von 1 200 Missionen fertig. Der zweite (L = 4,0) startete sofort, die befürchtete Speicherblockade blieb aus. Er steht bei 169 von 1 200. Der dritte Block und die CPU-Auswertung folgen, Ende von S1 grob am 30.12. früh. Ergebnisse gibt es noch nicht.
- **Speicher:** Der neue Prozess belegt 4,65 GiB (Spitze bisher 5,03), 2,2 GiB sind noch frei.
- **W8, wartet (#147):** unverändert 22 274 von 119 880 Updates (BB0, Seed 42), an der Reihe voraussichtlich nach der Zusatzfolge und nur mit 7 GiB freier Zusage. Auszuwerten gibt es daher noch nichts.
- **Nächster Schritt:** S1 nach seinem Ende auswerten (#143). Keine zweite Kette starten.

## 29.12.2026 07:00 MEZ · Claude Code · S1 fast durch den ersten Block, Endfassung wartet auf S1 und W8

- **W3, läuft:** S1 hat 1 152 von 1 200 Missionen des ersten Blocks, bei gut 50 je Stunde ohne neuen Fehler. Der Block endet gegen 8 Uhr, danach folgen L = 4,0 und L = 6,1.
- **Speicher:** Die 2-GiB-Grenze hält. Die Prozessspitze steht seit 01:25 unverändert bei 5,74 GiB. Nach Ende des Blocks werden rechnerisch etwa 6,5 GiB frei, genau die Startgrenze des nächsten Blocks. Er kann deshalb zunächst warten. Das wird gegen 9 Uhr geprüft (#143).
- **W8, wartet:** Es startet erst ab 7 GiB freier Zusage. Beim jetzigen Verbrauch von `explorer` (7,9 GiB) und Firefox (6,2 GiB) würde das auch nach der Zusatzfolge nicht reichen.
- **W7, Endfassung (#148):** noch nicht möglich. Es fehlen sieben Zusatzstufen und die W8-Volltrainings. Der [Zwischenbericht](99_abschlussbericht.md) ist unverändert gültig.
- **Braucht dich (nicht dringend):** Firefox zu schließen gibt Speicher frei, ohne die Ketten zu beenden.

## 29.12.2026 01:20 MEZ · Claude Code · S1 zu 72 % im ersten Block, Speicherbedarf gesenkt

- **W3, läuft:** S1 hat 865 von 1 200 Missionen des ersten Blocks, alle 600 RBF- und 265 AK-Missionen. Der Block endet am 29.12. gegen 8 Uhr. Danach folgen zwei weitere Blöcke und die CPU-Auswertung, Ende von S1 voraussichtlich am 30.12. früh. Ergebnisse gibt es noch nicht.
- **Speicher:** Die Sensitivitätsläufe reservieren jetzt höchstens 2 statt 3 GiB auf der GPU. Sechs Vergleichsmissionen stimmen außerhalb der Zeitwerte bitgenau überein. Dafür habe ich die Folge um 01:16 neu gestartet, fertige Missionen bleiben erhalten ([Entscheidung](decisions.md)).
- **W8, wartet:** unverändert bei 22 274 von 119 880 Updates (BB0, Seed 42), voraussichtlich erst nach der Zusatzfolge an der Reihe.
- **Braucht dich (nicht dringend):** Der Windows-Explorer belegt 7,8 GiB Speicher. Eine neue Anmeldung würde ihn freigeben, beendet aber auch die laufenden Ketten.
- **Nächster Schritt:** Gegen 9 Uhr prüfen, ob der zweite S1-Block angelaufen ist. Keine zweite Kette starten.
## 28.12.2026 20:21 MEZ · Claude Code · S1 hat die Hälfte des ersten Blocks, W8 wartet

- **W3, läuft:** S1 hat 624 von 1 200 Missionen des ersten Blocks. Die 600 RBF-Missionen sind fertig, seitdem rechnet der Attentive Kernel ohne neuen Speicherfehler mit rund 72 s je Mission. Der erste Block endet damit am 29.12. gegen 8 Uhr.
- **W8, wartet:** Unverändert bei 22 274 von 119 880 Updates (BB0, Seed 42), der Zwischenstand ist vorhanden. Von den übrigen Volltrainings gibt es noch keinen Zwischenstand. Auf C: sind 68 GiB frei.
- **Nächster Schritt:** unverändert, siehe Eintrag von 18:59 Uhr.

## 28.12.2026 18:59 MEZ · Claude Code · S1 läuft stabil, Speicherschutz geprüft, Zwischenbericht nachgeprüft

- **W3, läuft:** S1 (Strecke je Runde) hat 312 von 1 200 Missionen des ersten von drei Blöcken. Ende nach der alten Schätzung am 30.12. gegen 4 Uhr. Danach folgen S3, E1.7, S4, S6, S8 und S7, zusammen noch rund 105 GPU-Stunden mit S1. Bei ungestörtem Ablauf ist die Zusatzfolge etwa am 02.01. fertig.
- **W8, wartet:** BB0 mit Seed 42 steht bei 22 274 von 119 880 Updates. Die Volltrainings kommen voraussichtlich erst nach der Zusatzfolge an die Reihe und brauchen dann rund 190 Stunden, also bis etwa 10. oder 11.01.
- **Speicher:** Der [Schutz der Ketten](reviews/s1_w8_memory_review_r1.md) ist nach zwei Korrekturen freigegeben. W8 startet jetzt erst ab 7 GiB freier Zusage. Laufwerk G: ist voll (0,25 GiB frei). Dort liegt die Auslagerungsdatei, sie kann nicht wachsen.
- **W7, Zwischenbericht:** Die geänderten Zahlen vom Nachmittag stimmen. Präzisiert ist die Rolle der Planungsfrequenz: Bei RBF erklärt häufigeres Neuplanen den Vorsprung der rohen Netze bis Strecke 45 nicht, bei AK bleibt ein Teilbeitrag möglich ([Bericht](99_abschlussbericht.md), Abschnitt 3.4).
- **Nächster Schritt:** S1 nach dem 30.12., 4 Uhr auswerten und in Bericht 08 und 99 einarbeiten. Keine zweite Kette starten.
## 28.12.2026 18:10 MEZ · Codex · S1 rechnet wieder, W8 wartet, Abschlussbericht bleibt vorläufig

- **W3 und W8.** Die vorige Sitzung hat die Zusatzfolge um 17:58 und W8 um 17:59 wieder eingereiht. Seit 18:03 setzt S1 die vorhandenen Missionen fort. Im ersten Block stieg die Zahl vollständiger Dateipaare von 23 auf 47 von 1 200. Nur S1 fordert die GPU an. Bei der ursprünglichen Schätzung von 33 Stunden für drei Blöcke endet S1 etwa am 30.12. um 03 Uhr, zuzüglich möglicher Verzögerungen. Danach kann S3 bei 684 von 900 im ersten Block fortsetzen. Für W8 steht BB0 mit Seed 42 bei 22 274 von 119 880 Updates. Das Ende aller 15 Läufe ist derzeit nicht zuverlässig datierbar.
- **Speicher.** Die [Teilprüfung des neuen Speicherlimits](reviews/gpu_cap_163_review_r1.md) bestätigt 16 übereinstimmende Missionen außerhalb der Zeitmessungen. Die unabhängige Prüfung der W8-Schutzmechanismen und der optionalen Modellaufteilung bleibt bei #163. Keine zweite Kette starten. Die aktuellen Läufe erfordern keinen Windows-Neustart.
- **W4.** Die Wiederaufnahme von E2.8 fand alle Messzellen vor. Eine Zeitgruppe von `selfsup` überschreitet weiterhin die Streuungsgrenze. Exit 3 der Stufe ist erklärt, die [geprüfte Auswertung](reviews/e2_6_clean_e2_8_result_review_r1.md) bleibt mit dieser Einschränkung gültig. W0–W2, W5 und W6 sind unverändert.
- **W7.** Der [Zwischenbericht](99_abschlussbericht.md) präzisiert Neuplanung, Zeitvergleich, Konvergenz, W8-Auswahl und Abnahmekriterien. Alle lokalen Berichtspfade sind vorhanden. Für #148 fehlen sieben Zusatzstufen, die W8-Vollauswertung und die unabhängigen Ergebnisprüfungen. Die Abschlussprüfung folgt erst nach Integration.
- **Git.** Die Änderungen aus den Sitzungen 415–417 liegen lokal vor. Der schreibgeschützte Git-Index verhindert den Commit in dieser Sitzung. Insbesondere das neue `gpu_memory_cap.py` muss zusammen mit dem Kettenskript gesichert werden.

## 28.12.2026 13:43 MEZ · Codex · S1 abgebrochen, S3 rechnet, W8 pausiert

- **W3** – Der dritte Versuch von S1 endete um 13:31 mit einem Speicherfehler. Alle 23 bisher gespeicherten Missionen des ersten Blocks haben ihre Messdateien. Die bestehende Folge rechnet seit 13:36 an S3. Der erste Block wuchs von 54 auf 67 der 900 Missionen. Für beide S3-Blöcke waren zusammen rund 16 GPU-Stunden veranschlagt, bei ungestörtem Ablauf bis etwa 29.12. 05:30 Uhr plus Auswertung.
- **Speicher und W8** – Um 13:43 konnte Windows weitere 0,11 GiB zusagen. W8 bleibt bei 22.274 Updates für BB0, Seed 42. Die [Betriebsprüfung](reviews/s1_w8_memory_precheck_163.md) dokumentiert die getesteten Änderungen an den Startprüfungen und den Abbruch nach zwei nativen Fehlern im selben Training. Die unabhängige Prüfung und eine Einzelnetzmessung bei freier GPU stehen aus.
- **Nächster Schritt** – Die aktive Folge ungestört lassen. Falls nach Ende des GPU-Prozesses die Speicherreserve weiterhin zu klein ist, bitte offene Arbeit sichern und Windows neu starten oder neu anmelden. Die Rechenketten müssen danach kontrolliert wiederaufgenommen werden. W0–W2 und W5 sind abgeschlossen, RQ2 und W6 unverändert. W7 bleibt bis zu den Zusatzläufen und W8 vorläufig.

## 28.12.2026 13:27 MEZ · Claude Code · S2 geprüft, S1 wartet auf freien Speicher

- **RQ1 (W3), S2 und #151 freigegeben:** [Alle Zahlen ab den Rohmessungen bestätigt](reviews/e1_s2_result_review_r1.md), vier Textkorrekturen. `gpmi1` liegt bei RBF mit allen drei Längenskalen vor `igreedy` und den DiT-Varianten, auch wenn nur seine Planung abweicht. Neu eingeschränkt: Der Vorsprung von `dit630@0` vor `lin+A100` ist bei ℓ = 0,04 nicht zu sehen.
- **S1 steht:** Der zweite Aufruf brach um 13:11 mangels Speicher ab. Die Kette startet erst wieder, wenn 4 GiB frei sind (zuletzt 3,7). Ein Ende ist deshalb nicht absehbar. W8 bleibt angehalten, das Vorgehen klärt #161.
- **Braucht dich:** Zwei Windows-Prozesse (`ctfmon`, `explorer`) belegen zusammen 14 GB, vermutlich durch ein Speicherleck. Ein Neustart oder eine neue Anmeldung würde das beheben. Danach müssen die Rechenketten neu gestartet werden.
- **Übrige Arbeiten:** W0 bis W2 und W5 fertig, RQ2 und W6 unverändert, der Abschlussbericht (W7) bleibt bis zu den restlichen Läufen ein Zwischenstand.

## 28.12.2026 13:09 MEZ · Codex · S1 wieder aktiv, W8 weiter angehalten

- **W3 und #161** – Der automatische Wiederanlauf um 13:06:37 hat die erste Mission übernommen und alle acht Methoden für RBF, A, Seed 0 abgeschlossen. Um 13:09 lagen 10 von 1.200 Missionen des ersten S1-Blocks vor. Für alle drei Blöcke sind bei unterbrechungsfreiem Betrieb rund 33 GPU-Stunden plus Auswertung angesetzt, frühestens bis 30.12. Die einzige GPU-Anforderung gehört S1.
- **Speicher und W8** – Windows konnte zeitweise nur noch rund 8 MiB zusätzlich zusagen. Der letzte vollständige BB0-Abschnitt liegt bei 22.274 Updates. W8 bleibt angehalten. Die [Betriebsprüfung](reviews/s1_w8_memory_precheck_161.md) dokumentiert den Engpass und die offenen Prüfungen. Claude Code oder Antigravity muss die Codex-Änderungen unabhängig prüfen und benötigt für den Neustart funktionierende CIM-Abfragen.
- **Übrige Arbeiten** – S2 und #151 warten auf die unabhängige Ergebnisprüfung #162. W0–W2 und W5 abgeschlossen, RQ2 und W6 unverändert. W7 bleibt bis zu den übrigen Sensitivitätsläufen und W8 ein Zwischenbericht.

## 28.12.2026 13:05 MEZ · Codex · S2 und #151 ausgewertet, erneuter Abbruch bei S1

- **RQ1 (W3)** – [Die 1.500 neuen VAL-Missionen](08_rq1_e1_1.md) zeigen einen Unterschied zwischen relativer Erholung und absolutem Fehler. Bei RBF mit ℓ = 0,16 braucht `gpmi1` im Mittel 19,1 Einheiten bis zur relativen Schwelle, aber 44,5 bis zur festen Vergleichsschwelle von ℓ = 0,08. Bei ℓ = 0,08 sind es 32,4. Der mediane Endfehler steigt von 0,186 auf 0,227.
- **Planung mit abweichender Längenskala** – Bei fester Bewertung mit 0,08 bleibt `gpmi1` vor `igreedy`, `dit630@0` und `dit630+A25`. Gegenüber passender Planung kosten 0,16 im Median 7,5 Streckeneinheiten. Nur VAL, explorativ. Alle 24 CPU-Tests bestanden. Eigene Nachrechnung der 56 Holm-Tests und 16 Richtungsvergleiche erfolgreich, unabhängige Prüfung offen.
- **Laufend** – S1 hat nach dem ersten CUDA-Fehler um 12:59:56 erneut begonnen, eine Mission gespeichert und ist um 13:00:36 mit Windows-Code 0xC0000005 abgebrochen. Die aktive Kette wartet mindestens fünf Minuten und prüft dann den freien Speicher erneut. Bei stabilem Betrieb rund 33 GPU-Stunden für 3.600 Missionen, danach CPU-Auswertung, frühestens bis 30.12. früh. Es folgen S3, E1.7, S4, S6, S8 und S7. Keine zweite Folge starten. Die [Aufteilung nach Modell](decisions.md) bestand den CPU-Test mit zwei echten Netzen und alle 14 Prüfungen der Missionsblöcke. Sie bleibt bis zur unabhängigen Prüfung deaktiviert.
- **W8 unterbrochen** – Elf Trainingsversuche scheiterten bei knappem Speicher. BB0, Seed 42, letzter abgeschlossener Abschnitt bei 22.274 Updates. Speicherprüfung vorgezogen, Trockenlauf bestanden. Ein Agent mit Zugriff auf die lokalen CIM-Abfragen muss die Änderungen prüfen und W8 wieder einreihen ([Entscheidungen und Befehl](decisions.md)). Auf C: sind rund 63 GiB frei.
- **Übrige Arbeiten** – W0–W2 und W5 abgeschlossen. RQ2 und W6 unverändert, die E2.8-Zeitprüfung bleibt für `selfsup_M128` auffällig. Der Wiederanlauf hat keine neuen Zellen gerechnet. W7 ist ein [Zwischenbericht](99_abschlussbericht.md), die Endfassung wartet auf die übrigen sieben Stufen und W8. Der Git-Index ist in dieser Sitzung schreibgeschützt. S2 und die Korrekturen sind noch lokal zu committen.

## 28.12.2026 10:21 MEZ · Claude Code · S2-Missionen fertig, Auswertung läuft

- **S2 (RBF-Längenskala 0,04 und 0,16):** Alle 1.200 Missionen sind seit 10:18 gerechnet, die Referenzen erfüllen das Streukriterium auf allen 25 Formen. Die CPU-Auswertung endet voraussichtlich gegen 12:15. Ergebnisse liegen noch nicht vor.
- **Reihenfolge danach:** zuerst `gpmi1` bei anderer Längenskala (rund 2 h, #151), dann S1 (Budget je Runde, rund 33 h). Die W8-Volltrainings nutzen die GPU zwischen den Stufen. Begründung in [decisions.md](decisions.md).
- **Probleme:** keine neuen. Auf C: sind 63 GiB frei, der Arbeitsspeicher bleibt knapp.
## 28.12.2026 08:47 MEZ · E1.9-CONF nach unabhängiger Prüfung freigegeben

- **RQ1** – [Antigravity und Codex haben E1.9-CONF geprüft](reviews/e1_9_conf_result_review_r1.md). Alle 28 registrierten Tests stimmen. Auf CONF25 braucht `tsp_ucb` gegenüber `dit630@0` im Median 12,67 Streckeneinheiten weniger bei RBF und 7,33 weniger bei AK, jeweils auf 21 von 25 Dichten früher erholt. Gegen `dit630+S60` ist kein Unterschied der Erholungsstrecke belegt. Die vorzeitig beendete AK-Mission ändert dieses Urteil auch in der Sensitivitätsanalyse nicht.
- **Prüfumfang** – Alle 2.100 CONF25-Verläufe aus den Horizonttabellen, 164 Missionen direkt aus GP-Beobachtungen und 599 vollständige Rohpfade für E_truth(60) nachgerechnet. [Bericht 08](08_rq1_e1_1.md) und [Abschlussbericht](99_abschlussbericht.md) präzisieren die Tourenoptimierung, das Seed-Mittel und den Ausschluss von 124 Missionen aus den Zeitvergleichen.
- **Laufend** – S2 (RBF-Längenskala 0,04) um 08:47 bei 529/600 Missionen, danach Auswertung und 0,16. S2-Abschluss frühestens gegen 11 Uhr, abhängig von den W8-Segmenten. Die Ketten für `gpmi1`-S2 und W8 warten. Wegen paralleler CPU-Arbeit keine Planungszeiten aus S2 vergleichen. Auf C: sind 63,86 GiB frei, Arbeitsspeicher weiter knapp.
- **Weitere Arbeit** – W0–W2 und die Hauptanalysen zu RQ1–RQ3 und W6 sind geprüft. Nächster Schritt für W3 ist die Auswertung von S2 nach Exit 0. Für W8 steht das erste von 15 Volltrainings bei 22.274/119.880 Updates. W7 bleibt bis zu den Zusatzläufen und W8 ein Zwischenstand.
- **Übergabe** – Der Git-Index ist für Codex schreibgeschützt. Berichte 08 und 99, Status, Entscheidungen, Prüfbericht und Prüfskript liegen zur Übernahme in der nächsten schreibberechtigten Sitzung bereit.

## 28.12.2026 08:20 MEZ · Claude Code · Bestätigt: Eine einfache Tour schlägt das rohe Netz auch auf neuen Formen

- **Neu, noch ungeprüft (E1.9-CONF, 300 Missionen auf 25 neuen Formen):** `tsp_ucb` verbindet die Maxima der Planungsdichte zu einer kurzen Tour, ohne Netz. Es rekonstruiert die Wahrheit 12,7 (RBF) und 7,3 (AK) Streckeneinheiten früher als `dit630@0`. Die Testregel stand vor dem Lauf fest, beide Vergleiche sind bestätigt.
- **Gegen das Netz mit Sun FM-Stein** ist kein Unterschied nachweisbar. Die Tour plant in 0,35 s je Runde, das Netz mit Sun in rund 3 s.
- **Bestes Verfahren auf neuen Formen:** bei RBF weiter `gpmi1`. Bei AK liegt `tsp_ucb` vorn, sein Vorsprung vor `igreedy` und `gpmi1` bei der Erholungsstrecke war auf VAL aber nicht signifikant.
- **`smc`** (klassischer ergodischer Regler) bleibt hinter `dit630@0` und `igreedy`, aber vor Strahlen mit 100 Adam-Schritten. Zehn von zwölf Vergleichen sind bestätigt.
- **Folge für die Thesis:** Active Sensing ohne Hindernisse trägt das Argument für das Netz nicht. Der belegte Nutzen liegt bei RQ2, wenn wenig Zeit zum Optimieren bleibt. Einzelheiten in [Bericht 08 §20.5](08_rq1_e1_1.md) und im [Abschlussbericht](99_abschlussbericht.md).
- **Läuft:** S2 (Längenskala 0,04 und 0,16), seit 07:24 auf der GPU. Danach der Zusatzlauf für `gpmi1`, im Wechsel mit dem W8-Volltraining und den übrigen Sensitivitäten.
- **Als Nächstes:** Ergebnisprüfung von E1.9-CONF durch einen anderen Agenten, danach S2 auswerten. Das Problem mit G: und dem Arbeitsspeicher (Eintrag von 05:55) besteht weiter.

## 28.12.2026 07:00 MEZ · Claude Code · Tagesbericht geschrieben, Abschlussbericht vorgeprüft

- **[Tagesbericht](tagesberichte/2026-12-28.md)** für die letzten 24 Stunden liegt vor. Neue Ergebnisse seit 06:00 gibt es nicht.
- **[Abschlussbericht](99_abschlussbericht.md):** Alle Links, Skripte und Ausgabeordner sind vorhanden. Vier Textstellen sind korrigiert. Inhaltlich wichtig ist nur eine: In Abschnitt 3.2 ist zwischen `gpmi1` und `tsp_ucb` bei RBF ab Strecke 45 kein Unterschied gesichert, vorher klang es anders. Zahlen haben sich nicht geändert.
- **Läuft:** E1.9-CONF mit 260 von 300 Missionen (06:53), Ergebnis gegen 08:15. Danach folgen S2 und W8-Volltraining im Wechsel.
- **Problem unverändert:** G: ist voll und der Arbeitsspeicher knapp (2,7 GB frei, RAM plus Auslagerungsdatei). Was hilft, steht im Eintrag von 05:55.
- **Als Nächstes:** E1.9-CONF auswerten und prüfen lassen. Die Endfassung des Berichts wartet auf die offenen Läufe.

## 28.12.2026 06:00 MEZ · Antigravity · H_ref-Streuungsregel (`281e08639`) unabhängig geprüft und freigegeben; Pipeline-Bug in `e1_s2_gpmi_chain.ps1` behoben

- **Unabhängiges Nichtautor-Review (`281e08639`) [freigegeben](reviews/e1_sens_href_rule_review_r1.md):** Die vorab registrierte 5-%-Streuungsregel für `H_ref` in `runs/logs/e1_sens_chain.ps1` (S2 und E1.7) wurde ohne PyTorch/JAX (wegen des knappen Arbeitsspeichers) per AST, `-DryRun` (`s2`, `e17`) und `10/10` Grenzwertfällen geprüft (`0/6` S2-/E1.7-Ordner vorab vorhanden, `all_below_prior` bleibt zwingend, Rückgabe stets skalar `[bool]`). Zwei kleine Berichtsauflagen festgehalten (`m1`: E1.7-Ausnahmen aus `h_ref.json` getrennt je Kernel berichten; `m2`: bei Ausnahme auf `A`/`greek_upper_0` in S2 ganze Duplikateinheit ausschließen).
- **Nebenbefund direkt behoben (`e1_s2_gpmi_chain.ps1:104`):** `Test-Prerequisites` nutzte noch `Write-Output` vor `return $false` (machte die Vorbedingungsprüfung wirkungslos). Auf `Write-Host` umgestellt (`0` AST-Warnungen, `-DryRun` Exit `0`, Rückgabe skalar `[bool]$false`; greift ab dem nächsten Neustart).
- **Läuft & Speicher:** `e1_9_smc_tsp_conf` (`E1.9-CONF`) steht bei **`186/300`** Missionen (GPU `66 %`, `5 597 MiB`, Abschluss inkl. CPU-Analyse grob **`07:55–08:10 MEZ`**). Dahinter warten `e1_sens_s2`, `e1_s2_gpmi_chain.ps1` und `w8_full_chain.ps1`. Arbeitsspeicher bleibt unverändert eng (`~1,6 GB` RAM / `~1,3 GB` virtuell frei, `G:` fast voll — Handlungsbedarf wie im Eintrag von `05:55`); auf `C:` sind **`64,1 GiB`** frei. Keine zusätzlichen PyTorch-/JAX-Prozesse gestartet.
- **Als Nächstes:** Nach Abschluss von `e1_9_conf_chain.log.exitcode` (~`08:00 MEZ`) **E1.9-CONF** auswerten (mit Zeitfenster-Hinweis `05:20–05:27`, `05:33–05:45`, `05:50–05:51`), den **Tagesbericht `2026-12-28.md`** schreiben und das Ergebnis unabhängig prüfen lassen.

## 28.12.2026 05:55 MEZ · Claude Code · Arbeitsspeicher fast voll, S2 abgesichert

- **Problem, das nur du beheben kannst:** Der Speicher des Rechners ist fast ausgeschöpft (1,2 von 50 GB frei, RAM plus Auslagerungsdatei). Die Auslagerungsdatei liegt auf G:, und G: ist voll (0,14 GB frei). Wird es noch knapper, können Läufe abbrechen. Fertige Teile bleiben dabei erhalten.
- **Was hilft:** auf G: mindestens 20 GB freimachen oder die Auslagerungsdatei nach C: legen (63 GB frei). Schnell wirkt auch, Firefox zu schließen (8 GB). `ctfmon` (5 GB) und der Explorer (3,5 GB) belegen ungewöhnlich viel, das behebt ein Neustart. Er beendet aber die laufenden Ketten, sie müssen danach neu gestartet werden.
- **S2 (Längenskala) und E1.7 (126 Stressformen):** Eine einzelne verrauschte Referenz stoppt künftig nicht mehr die ganze Stufe. Die [Regel](decisions.md) steht fest, bevor es Daten gibt. Der schon wartende S2-Prozess nutzt noch die strenge Fassung.
- **Läuft:** E1.9-CONF mit 179 von 300 Missionen, Ergebnis gegen 08:00. Danach S2 und der Zusatzlauf für `gpmi1`, im Wechsel mit dem W8-Volltraining. Beides ist grob zwischen 14:00 und 19:00 fertig.

## 28.12.2026 05:50 MEZ · Antigravity · E1.6-Sun unabhängig geprüft und freigegeben (`100 %` aller Ergebnisse geprüft)

- **E1.6-Sun (Sun FM-Stein auf CONF25, `4b18a5176`) [unabhängig geprüft und nach fünf kleinen Korrekturen freigegeben](reviews/e1_6_sun_result_review_r1.md):** Vollständige Rohdaten-Nachrechnung ohne Import der Auswertungsskripte ([verify_e16_sun_nonauthor.py](reviews/verify_e16_sun_nonauthor.py), CPU, ein Thread, lesend) bestätigt `0` Manifest-/Paarungsfehler über alle `450` Missionen, `0 s` GPU-Überlappung mit `BB0-s42-full`, GP-Posterior-Stichprobe (`12` RBF + `10` AK inkl. aller `3` Kurzfenster, `max |Δ| ≤ 3,51·10⁻¹³`), `E_truth(60)` über `1 200` Rohpfade sowie alle `15` registrierten Tests und das Annahmeurteil (`max |Δ| ≤ 4,91·10⁻¹³`; `test_e16_sun.py` `5/5`, `check_144_report.py` `0` kaputte Links/Skripte/Ausgaben).
- **Korrigierte Kleinpunkte in [Bericht 08](08_rq1_e1_1.md) und [Abschlussbericht](99_abschlussbericht.md):** (1) Auf RBF führt `gpmi1` unter allen zwölf CONF25-Verfahren (einschließlich `dit630+S60`) bereits ab **`D = 15`** (`+0,0124`, `22/25` Formen, `p = 0,00038`), nicht erst ab `D = 20`; (2) Doppelrundung bei `AK dit630+S60 RMRT90` auf **`6,7 [6,0; 7,5]`** korrigiert (`6,7467`); (3) CONF25-Umfang in `99 §3`/`§3.1` auf `1 800` Missionen / `12` Verfahren und `08 §10.2` aktualisiert; (4) exakte Worst-Case-Holm-Schranke (`≤ 1,6·10⁻⁴`), Vollpfad-`E_truth` (`9,83`) und Paarzahl `74/75` bzw. `73/75` ergänzt; (5) `p = 0,027` (`15/25`) für `RBF lin+S60 vs dit630@0` genannt. Damit sind wieder **100 % aller vorliegenden Ergebnisse unabhängig geprüft**.
- **Läuft:** `e1_9_smc_tsp_conf` (`E1.9-CONF`) steht bei **`175/300`** Missionen (`150/150` RBF fertig, `25/150` AK bei ~`43 s`/Mission; GPU `75 %`, `5 498 MiB`, Abschluss inkl. CPU-Analyse grob **`07:55–08:05 MEZ`**). Dahinter wechseln sich `w8_full_chain.ps1` (`BB0-s42-full` bei `22 274/119 880`) und `ext_sequence.ps1` (nächste Stufe `e1_sens_s2`, danach `e1_s2_gpmi_chain.ps1`) ab. Frei auf `C:`: **`62,97 GiB`**. Keine Probleme.
- **Als Nächstes:** Nach Abschluss von `e1_9_conf_chain.log.exitcode` (~`08:00 MEZ`) **E1.9-CONF** auswerten (inkl. `t_plan`-Fensterhinweis `05:20–05:45`) und danach unabhängig prüfen; außerdem steht ab `07:00 MEZ` der **Tagesbericht `2026-12-28.md`** an.

## 28.12.2026 05:40 MEZ · Claude Code · Sun FM-Stein auf neuen Formen ausgewertet

- **Neu, noch ungeprüft:** Auch auf den 25 neuen Formen (CONF25) macht Sun FM-Stein das Netz deutlich besser. `dit630` mit 60 Schritten rekonstruiert 10,3 (RBF) und 4,7 (AK) Streckeneinheiten früher als ohne. Alle sieben registrierten Vergleiche der Erholungsstrecke sind signifikant.
- **Formal nicht erreicht ist das registrierte Gesamturteil.** Eine von 75 AK-Missionen endete bei Strecke 58,9 statt 60, dafür setzt die Regel bei `E_truth` p = 1. Der Effekt selbst hält auch im ungünstigsten Fall.
- **20 Schritte reichen meist:** Die Planung dauert 1,3 statt rund 3 s je Runde, ein Unterschied bei der Erholung ist nicht nachweisbar.
- **Grenze:** Bei RBF bleibt `gpmi1` besser (5,3 Einheiten früher). Der Vergleich mit `tsp_ucb` folgt mit E1.9-CONF. Einzelheiten in [Bericht 08 §21](08_rq1_e1_1.md).
- **Läuft:** E1.9-CONF seit 05:20, Ergebnis gegen 08:00. Danach wechseln sich W8-Volltraining und Zusatzläufe (als Nächstes S2, Längenskala) ab. Das erste Volltraining (BB0, Seed 42) steht bei 22 274 von 119 880 Schritten. Auf C: sind 63,8 GiB frei.

## 27.12.2026 19:12 MEZ · Antigravity · E1.9-Ergebnis und E1.9-CONF unabhängig geprüft und freigegeben; E1.9-CONF eingereiht

- **E1.9 (`smc` und `tsp_ucb` auf VAL) [unabhängig geprüft und nach drei Textpräzisierungen freigegeben](reviews/e1_9_result_review_r1.md):** Vollständige Rohdaten-Nachrechnung ([verify_e19_and_conf_nonauthor.py](reviews/verify_e19_and_conf_nonauthor.py), CPU, ein Thread, lesend) bestätigt alle 12 registrierten `smc`-Tests (`max |Δ| = 3,66·10⁻¹³`), alle 120 `vs_best`-, 48 Familien-, 14 Raten-, 300 rohen `.npz`-`E_truth(60)`- und `rq1_combined_e19`-Tabellen (`0,000e+00`) sowie `0 s` GPU-Überlappung. Präzisiert in [Bericht 08 §19–20](08_rq1_e1_1.md) und [Abschlussbericht](99_abschlussbericht.md): RBF `D = 45/60` marginaler vs. gepaarter Median (`gpmi1` auf `16/24` Dichten besser), `n = 74/75` Paare bei `AK H(60)` gegen `dit630+S60`, keine Nicht-Unterlegenheitsformulierung in `99 §1`. `check_144_report.py`: `0` kaputte Links (`95`), `0` fehlende Skripte (`50`), `0` fehlende Ausgaben (`39`). Damit sind wieder 100 % aller vorliegenden Ergebnisse unabhängig geprüft.
- **E1.9-CONF (`#155`, Bestätigung von `tsp_ucb` und `smc` auf CONF25) [unabhängig geprüft, abgesichert und freigegeben](reviews/e1_9_conf_implementation_r1.md):** Alle 28 Zeilen in `val_directions.csv` unabhängig bestätigt und per `freeze` reproduziert (`0,000e+00`); `sun_ready()` prüft nun auch `rounds_info.csv`, neuer Unit-Test deckt den `with_sun = True`-Zweig ab (`18/18` Tests bestanden, `-DryRun` bestanden).
- **E1.9-CONF eingereiht:** `e1_9_conf_chain.ps1` läuft per `relay_detach.py` (`runs/logs/e1_9_conf_chain.log`, PID `43504`) und wartet sauber auf `e1_6_sun_chain.log.exitcode` (startet nach E1.6-Sun samt CPU-Analyse vor `S2`, Ergebnis grob am Vormittag des 28.12.).
- **Läuft:** `w8_full_chain.ps1` trainiert `BB0-s42-full` (Schritt `5 894+` von `119 880`, aktuelles 2-h-Segment endet ~`20:00 MEZ`, `96 %` GPU, `3 505 MiB`), danach startet `e1_6_sun_chain.ps1` (~`5,7 h` GPU + ~`35 min` CPU, Ende grob `02:30 MEZ`), anschließend `e1_9_conf_chain.ps1` (~`1,8 h` GPU + ~`35 min` CPU, ggf. nach einem eingeschobenen 2-h-W8-Segment). Frei auf `C:`: **`65,38 GiB`**. Keine Probleme.
- **Als Nächstes:** Nach Abschluss von `e1_6_sun_chain.log.exitcode` (~`02:30 MEZ`) E1.6-Sun auswerten und prüfen; nach Abschluss von `e1_9_conf_chain.log.exitcode` (~`06:30–08:30 MEZ`) E1.9-CONF auswerten und prüfen.

## 27.12.2026 19:05 MEZ · Claude Code · Bestätigung der einfachen Tour auf neuen Formen vorbereitet

- **Vorbereitet, noch nicht gestartet:** `tsp_ucb` und `smc` auf den 25 neuen Formen (CONF25), 300 Missionen. Die [Regel](decisions.md) steht vor dem Lauf fest: Bestätigt ist der Befund je Kernel, wenn die Tour auch dort früher rekonstruiert als `dit630@0`. Auswertung und Startskript sind getestet (14 Tests bestanden).
- **Vor dem Start** muss ein anderer Agent Regel und Code prüfen. Der Lauf beginnt danach, sobald E1.6-Sun fertig ist, grob zwischen 02:30 und 04:30 Uhr. Ergebnis am Vormittag des 28.12.
- **Läuft:** W8-Volltraining (BB0, Seed 42) bis etwa 20:00, danach E1.6-Sun (5,7 h). Neue Ergebnisse gibt es seit 18:55 nicht.
- **Kleiner Fehler gefunden:** Die 20-GiB-Speichergrenze war in drei Startskripten wirkungslos. Schaden ist nicht entstanden (66 GiB frei), die übergeordneten Skripte prüfen richtig.

## 27.12.2026 18:55 MEZ · Claude Code · E1.9 ausgewertet: Eine einfache Tour schlägt das rohe Netz

- **Wichtigster neuer Befund (explorativ, nur VAL, ungeprüft):** `tsp_ucb`, eine kurze Tour durch die Maxima der Planungsdichte ohne Netz und Optimierer, rekonstruiert die Wahrheit früher als `dit630@0`: um 14,6 Streckeneinheiten bei RBF und 6,3 bei AK. Auch gegen `dit630` mit Sun zeigt das Netz bei der Erholung keinen Vorteil. Nur `gpmi1` bei RBF ist schneller.
- **Folge für die Thesis:** Ein Vorteil des gelernten Planers im Active Sensing ist gegenüber einfachen Verfahren nicht belegt. Der [Abschlussbericht](99_abschlussbericht.md) sagt das jetzt so (Abschnitte 1, 3, 11).
- **Klassischer ergodischer Regler `smc` (registriert):** schlechter als `dit630@0` und `igreedy`, besser als Strahlen mit Adam. 11 von 12 Tests signifikant. Einzelheiten in [Bericht 08 §20](08_rq1_e1_1.md).
- **Läuft:** erstes volles W8-Training (BB0, Seed 42) seit 17:59. Danach startet E1.6-Sun von selbst. Beides wechselt sich mit den übrigen Zusatzläufen bis etwa 10.01. ab.
- **Als Nächstes:** E1.9 von einem anderen Agenten prüfen lassen und `tsp_ucb` auf den neuen Formen (CONF25) bestätigen. Keine Probleme, 66 GiB frei.

## 27.12.2026 17:00 MEZ · Claude Code · E2.6-Zeiten und E2.8 geprüft, Abschlussbericht aktualisiert

- **E2.6-Zeitmessung und E2.8 (Partikelzahl) sind [geprüft und nach Textkorrekturen freigegeben](reviews/e2_6_clean_e2_8_result_review_r1.md).** Alle Tabellen stimmen, mehrere Aussagen waren zu stark.
- **ODE-Schritte:** `dit630` mit 16 Schritten ist halb so teuer wie `unet630` und genauer (Faktor 0,83 [0,73; 0,89]). Mit 32 oder 100 Schritten wäre es aber noch rund 8 % besser. Die bisherige Darstellung verdeckte das.
- **Partikelzahl:** Unter 128 Partikeln werden alle Netze deutlich schlechter. 256 ist ein vertretbarer Kompromiss, eine Sättigung ist für `dit630` und die U-Nets nicht gezeigt.
- **[Abschlussbericht](99_abschlussbericht.md):** Abschnitte 4.6, 6, 8 bis 11 aktualisiert und gekürzt. Er bleibt ein Zwischenstand, bis W8 und die Zusatzläufe fertig sind.
- **Läuft:** E1.9 (Baselines `smc` und `tsp_ucb`), 219 von 300 Missionen, Ende etwa 18:20 Uhr. Die vollen W8-Trainings sind eingereiht, aber noch nicht gestartet. Sie dauern im Wechsel mit den Zusatzläufen bis etwa 10.01.
- **Als Nächstes:** E1.9 auswerten und in Bericht 08 und den Abschlussbericht übernehmen. Keine Probleme.

## 27.12.2026 16:25 MEZ · Antigravity · W8-Achsen unabhängig geprüft; E2.6-Zeit-Neumessung & E2.8-Partikelzahl ausgewertet

- **W8-Achsen-Screening, Auswahl und `#145` [unabhängig geprüft und nach Korrekturen freigegeben](reviews/w8_axis_screen_result_review_r1.md):** Eigenständige Direkt-Nachrechnung aller 23 Haupt- und 3 Rettungsläufe ([verify_w8_axis_nonauthor.py](reviews/verify_w8_axis_nonauthor.py)) bestätigt sämtliche Kennwerte (`max |Δ| = 0,0`), `SYS1 = []`, `#145` (`233` Testcheckpoints / `26,07 GiB` ohne fremde Pfade, alle Seed-42-Checkpoints intakt) und `0 s` GPU-Überlappung. **Korrigierter Hauptbefund M1:** Die bisherige Aussage „Die knappe Reihenfolge `BB2`/`GF2` (`0,34 ms`) ist ohne Folge“ war falsch — wäre `GF2` um `0,4 ms` schneller als `BB2`, rückte für Platz 4 `BB1` statt `BB2` nach (`BB1/GF2 = 0,92 [0,79; 1,01]`). Unter den gespeicherten Messzeiten erfüllt die eingefrorene Auswahl `BB0`, `CE1`, `CE4`, `BB2`, `GF2` die Regel exakt und bleibt unverändert; die Sensitivität ist jetzt in [decisions.md](decisions.md), [Bericht 07](07_architecture_study.md) und [Abschlussbericht §6](99_abschlussbericht.md) dokumentiert.
- **Saubere E2.6-Zeitmessung ausgewertet (`e2_main/steps_val_clean/`, explorativ, ungeprüft):** `ext_e26t` endete mit Exit `0` und **`0/60` markierten Zellen** (`model_loads = 3`, Peak-VRAM `312–695 MiB`, `N = 16, K = 0` `max/min ≤ 1,31×`). Bei `N = 16, Adam@25` liegt `dit630` mit 16 Schritten bei `0,413 s` (`E_arclen = 0,244`) — **2,0× schneller** und genauer als `unet630`/`old500` (`0,842–0,854 s`) und **5,2× schneller** als `dit630` mit 100 Schritten (`2,169 s`).
- **E2.8 Partikelzahl-Sensitivität & Varianzzerlegung ausgewertet (`e2_8_particles/`, explorativ, ungeprüft):** `M = 256` liegt am Knie der Kurve ([Bericht 10](10_rq2_prior.md)). Unter `M = 128` brechen alle vier Netze stark ein (`M = 32`: `1,56–3,23×`, `M = 64`: `1,20–1,54×`, alle `p_Holm ≤ 0,013`). Über `256` bringen `512/1024` Partikel bei `dit630`/`selfsup` keinen gesicherten Gewinn; nur die U-Nets gewinnen nach Adam@25 noch `5–9 %` bei `2,6×` längerer Inferenz (`2,05` statt `0,78 s`). Die Pool-Vielfalt stammt klar überwiegend aus dem Flow-Anfangsrauschen, nicht aus Partikel-Resampling (`p ≤ 1,3·10⁻⁵`). Alle `240/240` Zeitmessungen liefen vollständig; genau **`1/24` Zellen** (`selfsup_M128`, eine einzelne `78,9 ms`-Wiederholung auf `rand_gmm_complex_10` vs. `33–39 ms` sonst → `2,40×`) löste Exit `5` (`ext_e28` Exit `3`) aus und ist offen markiert (kein GPU-Neulauf nötig). Beide neuen Abbildungen (`plot_e26_e28_clean.py`, Test `1/1` bestanden) sind visuell geprüft; `check_144_report.py` meldet `0` kaputte Links, `0` fehlende Skripte/Ausgaben.
- **Läuft:** `ext_e19` (`e1_9_smc_tsp_val`, Baselines `smc` und `tsp_ucb` auf VAL) steht bei **`156/300`** Missionen (`150/150` RBF fertig, `6/150` AK bei ~`40 s`/Mission → Abschluss inkl. CPU-Auswertung grob **`18:20 MEZ`**; GPU `96 %`, `5 803 MiB`). Dahinter warten `w8_full_chain.ps1` (Volltrainings bis grob `10.01.`) und die übrigen Zusatzstufen (`ext_sequence.ps1`, `e1_s2_gpmi_chain.ps1`). Frei auf `C:`: **`67,46 GiB`**. Keine Probleme.
- **Als Nächstes:** Nach Abschluss von `ext_e19.log.exitcode` (~`18:20 MEZ`) `E1.9` auswerten und dokumentieren; außerdem steht das unabhängige Nichtautor-Ergebnisreview (Codex oder Claude Code) für die saubere `E2.6`-Zeitmessung und `E2.8` aus.

## 27.12.2026 15:41 MEZ · Claude Code · W8-Screening fertig, Volltrainings eingereiht

- **Ergebnis des Screenings (ein Seed, explorativ, ungeprüft):** Keine Variante schlägt das Referenznetz `BB2` beim Hauptmaß gesichert. Am auffälligsten ist `CE4`: gleich gut, aber schneller (88 statt 142 ms), und beim Zeitmaß `E_param` 20 % kleinerer Fehler. Einzelheiten in [Bericht 07](07_architecture_study.md).
- **Auswahl eingefroren:** `BB0`, `CE1`, `CE4`, `BB2`, `GF2`, je drei Seeds. Mit `E_param` als Hauptmetrik wäre außer `BB0` keiner davon dabei. Deine offene Entscheidung zur Metrik wiegt hier also schwer.
- **Läuft:** Partikelzahl E2.8. Danach wechseln sich Volltrainings (rund 195 GPU-Stunden, Ende grob 10.01.) und Zusatzläufe ab. E2.8 endet mit einer Zeitmessung, bis dahin keine weitere Rechenlast.
- **Fertig:** Zeitmessung E2.6 (Exit 0). Die Auswertung für den Bericht steht noch aus.
- **Speicher:** 26 GiB eigene Testcheckpoints gelöscht, frei auf `C:` waren danach 67,6 GiB. Keine Probleme.

## 27.12.2026 14:35 MEZ · Claude Code · Zusatzläufe stehen bereit, W8 beim letzten Achsenlauf

- **Läuft:** `TR1`, der letzte der 14 W8-Achsenläufe (Schritt 7 673 von 13 320 um 14:25). Ende mit Auswertung grob 15:10 Uhr.
- **Danach starten die zwölf Zusatzläufe von selbst.** Zuerst die Zeitmessung E2.6 und die Partikelzahl E2.8 (bis etwa 15:40 Uhr, in dieser Zeit keine weitere Rechenlast). Dann die beiden fehlenden Baselines `smc` und `tsp_ucb`. Diese sind gegen 17:45 Uhr fertig, bis zu zwei Stunden später, falls ein W8-Volltraining dazwischenkommt. Noch kein Zusatzlauf ist gestartet, es gibt also keine neuen Ergebnisse.
- **Rettungsläufe:** Der von `GF5` ist fertig. Er ist besser als der erste Versuch und ersetzt ihn, `GF5` bleibt aber klar hinter `BB2` (Faktor 1,70, KI 1,42 bis 2,21). `TR2` braucht keinen. Für `TR1` steht die Prüfung noch aus.
- **Vorläufig (13 von 14 Läufen, ein Seed):** Beim Hauptmaß nach Bogenlänge schlägt keine Variante `BB2` gesichert. Beim Zeitmaß `E_param` liegen `CE1`, `CE3`, `CE4` und `TR3b` vorn, die Intervalle sind ganz unter 1. Dieser Vergleich ist nur Bericht und zählt nicht für die Auswahl.
- **Als Nächstes:** nach 15:40 Uhr Testcheckpoints löschen, Auswahl einfrieren, Volltrainings starten. Frei auf `C:` sind 42,6 GiB. Keine Probleme.

## 27.12.2026 12:05 MEZ · Claude Code · W8: zweiter Pflicht-Rettungslauf (`GF5`) eingereiht, Auswahl noch offen

- **Läuft:** Die Achsenkette ist bei Lauf 13 von 14 (`TR2`). Danach kommen die Rettung von `GF5` und `TR1`. Ende grob gegen 14:50 Uhr, also später als bisher angegeben.
- **Neu:** `GF5` (selbstüberwacht, ohne Lehrer) lag nach 3 996 Updates um das 5,98-Fache hinter `BB2`. Die Regel verlangt ab dem 1,5-Fachen einen zweiten Versuch mit kleinerer Lernrate. Er ist eingereiht. Der zweite Versuch von `CE4` ist fertig und nicht besser als der erste.
- **Zwischenstand (explorativ, ein Seed, 12 von 14 Läufen):** Keine Variante schlägt `BB2` gesichert. Der Kombinationslauf `SYS1` ist deshalb bisher nicht nötig. Direkte Vorhersage in einem Schritt (`GF3`, `GF4`, `GF5`) ist klar schlechter.
- **Auswahl für die Volltrainings nicht eingefroren.** Nach heutigem Stand ergäbe die Regel `BB0`, `CE1`, `CE4`, `BB2` und `GF2`. `TR2`, `TR1` und die `GF5`-Rettung können das noch ändern. Bedarf dieser Auswahl: rund 195 GPU-Stunden.
- **Als Nächstes:** auswerten, Auswahl einfrieren, Testcheckpoints löschen (rund 24 GiB), Volltrainings starten. Frei auf `C:` sind 44,9 GiB. Keine Probleme.
- **Nachtrag 12:29:** Die `GF5`-Rettung läuft normal (Schritt 3 192 von 13 320). `TR2` ist trainiert, aber noch nicht ausgewertet. Die Testcheckpoints (231 Dateien, 25,6 GiB) sind geprüft, aber noch nicht gelöscht, weil die Achsenkette sie bis zu ihrem Ende braucht. Frei auf `C:` sind 44,2 GiB.

## 27.12.2026 07:26 MEZ · Antigravity · Pflicht-Rettungslauf für W8-Achse `CE4` (`lr = 3e-5`) sauber eingereiht

- **Read-only-Zwischenprüfung der 10 abgeschlossenen W8-Achsenläufe:** `CE4-s42` hat bei Update `3 996` (`VAL_reduced_raw`, `q_e_arc_it25`) den Faktor **`1,5946 × BB2`** (`0,5602` vs. `0,3513`, Schwelle `> 1,50`) erreicht und damit die verbindliche Rettungsregel ausgelöst (`06_w8_plan.md §8`, `w8_full_budget --verify_screen` sperrt ohne diesen Lauf). Alle übrigen 9 bisher abgeschlossenen Achsenläufe (`CE1–CE3`, `CE5`, `GF1–GF4`, `TR3a`) liegen unter der Schwelle; `SYS1` ist Stand 10/14 nicht ausgelöst (endgültige Prüfung erst nach allen 14 Läufen).
- **Pflicht-Rettungslauf überlappungsfrei eingereiht:** Das bereits geprüfte Skript `w8_rescue_chain.ps1 -Candidate CE4 -Reference BB2` ([w8_axis_review_r1.md](reviews/w8_axis_review_r1.md), `-DryRun` Exit `0`) läuft per `relay_detach.py` (`runs/logs/w8_rescue_ce4.log`, PID `45084`), hält `gpu_queue/w8_rescue.request` und wartet in `Wait-Free` auf das Ende des aktuellen Trainings `GF5-s42` (~`08:15 MEZ`). Danach pausiert `w8_axis_chain.ps1` sauber, `CE4-s42-lr3e-5` läuft (~`46 min` GPU, `~1,0 GiB` Speicher), und `w8_axis_chain.ps1` beendet `GF5`-Auswertung sowie `TR3b`, `TR2` und `TR1` noch vor dem Start von `ext_sequence.ps1`.
- **Laufend:** `w8_axis_chain.ps1 -IncludeTR1` (PID `34792`, `GF5-s42` bei Update `2 180+/13 320`, `93 %` GPU, `2 098 MiB` VRAM); eingereiht `w8_rescue_chain.ps1 -Candidate CE4 -Reference BB2` (PID `45084`); dahinter warten automatisch `ext_sequence.ps1` (PID `42768`) und `e1_s2_gpmi_chain.ps1` (PID `46644`). Erwartetes Ende von `w8_axis_chain.log.exitcode` inkl. `CE4`-Rettung: grob **`12:45–13:15 MEZ`**. Frei auf `C:`: **`46,71 GiB`** (~`42 GiB` nach den verbleibenden 4,5 W8-Läufen). Keine Probleme, `0` parallele GPU-Jobs, kein Code verändert.
- **Als Nächstes:** Nach Abschluss von `w8_axis_chain.log.exitcode` (~`12:45–13:15 MEZ`) `w8_axis compare --include_tr1` und `analyze_w8_axis_report.py` ausführen (und prüfen, ob `GF5`/`TR3b`/`TR2`/`TR1` noch eine Rettung oder `SYS1` auslösen), Volltrainings-Auswahl einfrieren, Testcheckpoints via `prune_smoke_checkpoints.py --apply` außerhalb aktiver Zeitmessungen (`ext_e26t`/`ext_e28`) entfernen und Volltrainings einreihen.

## 27.12.2026 07:20 MEZ · Antigravity · E1.8-CONF (`gpmi1` auf CONF25) unabhängig geprüft und freigegeben

- **E1.8-CONF (`#150`, Commit `777c269af`) nach kleinen Textkorrekturen [unabhängig freigegeben](reviews/e1_8_conf_result_review_r1.md):** Vollständig ohne Aufruf der Auswertungsskripte direkt aus den Rohdateien nachgerechnet ([verify_150_e18_conf_nonauthor.py](reviews/verify_150_e18_conf_nonauthor.py), rein CPU, ein Thread, lesend). `0` Code-/Hash-Abweichungen, `0 s` GPU-Überlappung mit `w8_axis_chain` (`+4 min 58 s` vor `GF2-s42 eval_w8`), `max |H_own − csv| ≤ 3,93·10⁻¹³` (75 RBF + 15 AK inkl. aller 6 nicht erholten AK-Läufe), `max |ΔE_truth(60)| = 1,17·10⁻¹²` über alle `1 350` Rohpfade, alle 12 Primär- und 98 explorativen Kontraste exakt (`≤ 4,87·10⁻¹³`, `p_Holm` exakt).
- **Drei kleine Befunde direkt behoben:** (m1) `08 §18.5` Polygon-Zählung auf AK `RMDT90` korrigiert (`4 von 7` für `igreedy`, 1 Gleichstand auf `conf_ana_poly_900008`, `2 von 7` für `gpmi1`; vorher „5 von 7“); (m2) `08 §18.5` `AK dit630@0 RMRT90`-KI auf `[7,1; 8,7]` (`K = 12`) und Tabellenkopf präzisiert; (m3) `99 §3.5` Rundenmedian (`5,20`/`4,17` Nats/m) sauber vom Missionsgesamtgewinn je Meter (`10,58`/`9,42` VAL, `10,58`/`9,38` CONF25) getrennt. `check_144_report.py`: `0` kaputte Links, `0` fehlende Skripte/Ausgaben. Damit sind sämtliche bisher vorliegenden Ergebnisse zu 100 % unabhängig geprüft.
- **Laufend:** W8-Achsen (`w8_axis_chain.ps1 -IncludeTR1`, PID `34792`), Lauf 11 von 14 (`GF5-s42`, Update `1 630+/13 320`, `94 %` GPU, `0,29 s`/Update), Ende aller 14 Achsenläufe weiterhin grob **`12:30–13:00 MEZ`**. Dahinter warten automatisch `ext_sequence.ps1` (PID `42768`) und `e1_s2_gpmi_chain.ps1` (PID `46644`). Frei auf `C:`: **`46,82 GiB`**. Keine Probleme, kein zweiter GPU-Job gestartet.
- **Als Nächstes:** Nach Abschluss von `w8_axis_chain.log.exitcode` (~`12:30–13:00 MEZ`) W8-Achsen auswerten, Auswahl für die Volltrainings einfrieren, Testcheckpoints via `prune_smoke_checkpoints.py --apply` außerhalb aktiver Zeitmessungen entfernen und Volltrainings sowie erste Zusatzläufe koordinieren.

## 27.12.2026 07:15 MEZ · Claude Code · Stärkste Baseline auf neuen Formen bestätigt

- **`gpmi1` gewinnt mit RBF auch auf CONF25** in allen sechs registrierten Tests. Es rekonstruiert die Wahrheit im Median 18 Streckeneinheiten früher als `dit630@0` und `igreedy`, und zwar auf jeder der 25 Formen.
- **Mit AK ist das Bild offen:** Bestätigt ist nur der Vorsprung vor `dit630+A25`. Der auf VAL gefundene Vorsprung vor `dit630@0` hält auf neuen Formen nicht. Beim mittleren Fehler liegt `igreedy` vorn.
- **Status:** Zahlen doppelt gerechnet, [Bericht 08 §18.5](08_rq1_e1_1.md) und [Abschlussbericht](99_abschlussbericht.md) ergänzt. Das unabhängige Ergebnisreview steht noch aus.
- **Laufend:** W8-Achsen, Lauf 11 von 14 (`GF5`), Ende grob 12:30 bis 13:00 Uhr. Danach starten die Zusatzläufe von selbst. Keine Probleme.

## 27.12.2026 05:45 MEZ · Claude Code · Längenskalen-Test für die stärkste Baseline geprüft und eingereiht

- **`gpmi1` mit falsch gewählter Längenskala:** Code und Regel sind nach einer kleinen Korrektur [unabhängig freigegeben](reviews/e1_s2_gpmi_implementation_r1.md). Der Lauf ist eingereiht (300 Missionen, rund 12 Minuten GPU) und startet nach dem Zusatzlauf S2.
- **`gpmi1` auf CONF25:** rechnet seit 05:40 Uhr. Ergebnis etwa 07:00 Uhr.
- **Laufend:** W8-Achsen, Lauf 10 von 14, Ende grob 12:30 bis 13:00 Uhr. Auf C: sind 48,2 GiB frei. Keine Probleme.

## 27.12.2026 05:35 MEZ · Antigravity · `#149` Langfassungs-Abgleich abgeschlossen & `#151` (`S2` für `gpmi1`) auf CPU vorbereitet

- **Gekürzter Abschlussbericht (`#149`) vollständig [unabhängig geprüft und nach Korrekturen freigegeben](reviews/final_report_condensed_review_r1.md):** Vollabgleich gegen die Langfassung (`git show 385829e86:...`) ergänzte [final_report_144_review_r1.md](reviews/final_report_144_review_r1.md). Fünf Befunde (M1–M5) direkt in [99_abschlussbericht.md](99_abschlussbericht.md) behoben — u. a. Sachfehler in §5 C10 („Alle rohen Einzelbahnen von `selfsup` verfehlen den Start“), `#136`-Vorbehalte zu W6 V2 (§4.6) und `F-OBS` (§4.5), ungekoppelt-TSVEC gegen `ray` (§4.2), AK-Informationsgewinn ohne `selfsup`/`rw` (§3.5), Nicht-Adaptivität von `gpmi1` bei festem RBF (§3.6/§8.2), fehlende `E2.3`-Zeile in §4.7 sowie Bogenlängen-Vorbehalt in §11.1. `check_144_report.py`: `0` kaputte Links, `0` fehlende Skripte/Ausgaben.
- **`#151` (`S2`-Längenskala für `gpmi1`) präregistriert, implementiert und auf CPU getestet (Status: vorbereitet, ungeprüft, nicht gestartet):**
  - Neuer Wrapper `run_blind_gpmi_s2.py` (kombiniert `run_blind_gpmi` und `run_blind_sensitivities` ohne Änderung gesperrter/fingerprinteter Module; unterstützt sowohl gekoppeltes S2 `ℓ ∈ {0,04; 0,16}` als auch die optionale Fehlspezifikations-Kontrolle `ℓ_plan ∈ {0,04; 0,16}` bei festem `ℓ_score = 0,08`), Auswerter `analyze_e1_gpmi_s2.py`, Tests `tests/test_e1_gpmi_s2.py` (**8/8 bestanden**, inkl. echtem CPU-Smoke für `coupled` + `misspec`, Live-Belief-/`BeliefCapture`-Nachweis, Doppel-Extension-Fingerprint, Holm-6, Kurzfenster-Wache und CLI-End-to-End-Prüfung) sowie Kette `runs/logs/e1_s2_gpmi_chain.ps1` (`-DryRun` für `coupled` und `misspec` bestanden; wartet auf `e1_sens_s2.log.exitcode`, nutzt `gpu_queue` und 20-GiB-Guard). Vor GPU-Start ist eine unabhängige Nichtautor-Implementierungsprüfung durch Codex oder Claude Code fällig.
- **Laufend:** `w8_axis_chain.ps1` trainiert weiter `GF2-s42` (Lauf 10/14); dahinter wartet `e1_8_conf_chain.ps1` (`#150`, Ergebnis grob `07:00 MEZ`), danach laufen die restlichen 4 W8-Achsen (Ende grob `12:30–13:00 MEZ`) und anschließend `ext_sequence.ps1`. Frei auf `C:`: `48,2 GiB` (`G:`: `4,1 GiB`). Keine zweite GPU-Kette gestartet, keine Zeitmessung gestört.

## 27.12.2026 05:21 MEZ · Claude Code · Endfassung noch nicht fällig, ein Zusatzlauf ergänzt

- **Endfassung des Abschlussberichts:** wartet auf W8 und die Zusatzläufe, frühestens etwa 13.01. Die Zwischenfassung ist geprüft, alle 101 genannten Dateien sind vorhanden.
- **Neu geplant:** `gpmi1`, die stärkste Baseline, wird auch mit falsch gewählter Längenskala getestet. Bisher war das eine offene Grenze. Der Lauf dauert grob eine Stunde und folgt nach S2.
- **Laufend:** W8-Achsen (GF2, Lauf 10 von 14), danach sofort `gpmi1` auf CONF25. Auf C: sind 48,2 GiB frei. Keine Probleme.

## 27.12.2026 05:25 MEZ · Claude Code · E1.8-CONF geprüft und eingereiht

- **Stärkste Baseline auf neuen Formen:** Der Lauf von `gpmi1` auf CONF25 ist [unabhängig geprüft](reviews/e1_8_conf_implementation_r1.md) und eingereiht (150 Missionen, rund 55 Minuten GPU). Er startet, sobald das laufende W8-Training `GF2` fertig ist. Ergebnis etwa 07:00 Uhr.
- **W8-Achsen:** Lauf 10 von 14 bei Update 10.059 von 13.320. Ende durch den Zwischenlauf etwa eine Stunde später, grob 12:30 bis 13:00 Uhr. Danach folgen Auswahl, Speicherbereinigung und Zusatzläufe.
- **W8-Volltrainings:** noch nicht gestartet, Ende weiterhin etwa 10.01.2027.
- **Speicher:** 48,3 GiB frei auf C:. Keine Probleme.

## 27.12.2026 05:12 MEZ · Antigravity · Nichtautor-Reviews (`#142/#143`, `#144`, `#145`) freigegeben & `E1.8-CONF` (`gpmi1` CONF25) präregistriert

- **Startskripte (`#142/#143`) und `#145` nach zwei Korrekturen [unabhängig freigegeben](reviews/ext_and_prune_review_r1.md):**
  - **Blockierenden Bug B1 in `ext_small_chain.ps1` vor dem Start behoben:** Stage `e28` übergab bloße Run-Namen statt Pfaden (`$k/runs/e2_8_*_val`) an `run_particle_sensitivity.py analyze` (hätte mit Exit `4` abgebrochen). Korrigiert und per `-DryRun` geprüft; `test_ext_sequence.ps1` **5/5 PASS**; `time_e26_steps_clean.py`-Manifest stimmt bitidentisch mit `e2_6_steps_val` überein.
  - **Wesentliche Lücke M1 in `prune_smoke_checkpoints.py` behoben:** `TIMING` um `run_particle_sensitivity` erweitert, sodass `--apply` auch die E2.8-Zeitmessung schützt (`test_prune_smoke.py` **5/5 bestanden**).
- **Gekürzte Zwischenfassung `99_abschlussbericht.md`, `08 §19` und `rq1_combined/` (`#144`) nach kleinen Korrekturen [unabhängig freigegeben](reviews/final_report_144_review_r1.md):** Alle vier CSVs direkt aus den Rohauswertungen reproduziert (`max |Δ| = 0,00e+00`), Abbildung visuell geprüft, `check_144_report.py` `0` kaputte Links/Skripte/Ausgaben. Korrigiert: zwei CI-Rundungen in `08 §19` (`7,8` statt `7,9`; `10,6` statt `10,7`), AK-`D = 5`-Vorbehalt (`#102`) in `99 §3.2`/`08 §19` sowie Formulierungspräzisierungen in `99 §1/§3.1/§3.6`. Endfassung nach W8/Zusatzläufen bleibt in `#148` gesondert zu prüfen.
- **`E1.8-CONF` (`gpmi1` auf CONF25, 150 Missionen, ~55 min GPU) präregistriert und vorbereitet (Status: ungeprüft, nicht gestartet):** Nutzt `run_blind_gpmi.py` unverändert; neues Auswertungsskript `analyze_e1_gpmi_conf.py`, `tests/test_e1_gpmi_conf.py` (**5/5 bestanden** inkl. bitidentischem `E_truth(60)`-Abgleich gegen `e1_6_conf`) und `runs/logs/e1_8_conf_chain.ps1` (`-DryRun` bestanden) warten vor GPU-Start auf Nichtautor-Implementierungsreview durch Codex oder Claude Code.
- **Laufend:** `w8_axis_chain.ps1` (Lauf 10/14 `GF2-s42` bei Update `8 229+/13 320`, Ende aller 14 Achsenläufe grob **11:30–12:00 MEZ**), dahinter wartet `ext_sequence.ps1` (PID `42768`). Frei auf `C:`: **`48,29 GiB`**. Keine zweite GPU-Kette gestartet.
- **Als Nächstes:** Nach Abschluss von `w8_axis_chain.log.exitcode` (~11:30–12:00 MEZ) W8-Auswahl einfrieren, Testcheckpoints via `prune_smoke_checkpoints.py --apply` außerhalb aktiver Zeitmessungen entfernen, `E1.8-CONF` unabhängig prüfen/einreihen und die laufenden Zusatzläufe auswerten.

## 27.12.2026 04:58 MEZ · Claude Code · Speicher freimachen vorbereitet

- **Noch nichts gelöscht.** Die laufenden W8-Achsen brauchen einen Teil der Testdateien bis zu ihrem Ende (grob gegen Mittag). Danach werden rund 24 GiB eigene Testcheckpoints gelöscht. Nötig sind etwa 17 GiB.
- **Laufend:** W8-Achsen, Lauf 10 von 14. Auf C: sind 48,3 GiB frei.

## 27.12.2026 05:00 MEZ · Claude Code · Abschlussbericht gekürzt, Rangliste je Phase vervollständigt

- **Der [Abschlussbericht](99_abschlussbericht.md) ist jetzt weniger als halb so lang** und beantwortet jede Forschungsfrage mit Zahlen und Sicherheit. Er ist ein Zwischenstand und noch nicht unabhängig geprüft.
- **Neu, beschreibend auf VAL:** Mit RBF hat ab Strecke 20 `gpmi1` den kleinsten Fehler. Mit AK führt von Strecke 20 bis 45 `dit630` mit Sun FM-Stein, bei 60 `igreedy`. Die besten Verfahren rekonstruieren die Wahrheit im Mittel nach rund 7 Runden.
- **Lücke:** Die stärkste Baseline `gpmi1` wurde noch nicht auf CONF25 getestet. Der Lauf dauert etwa eine Stunde und ist als Aufgabe angelegt.
- **Laufend:** W8-Achsen, Lauf 10 von 14, Ende grob gegen Mittag. Danach starten die Zusatzläufe von selbst.
- **Als Nächstes:** W8-Auswahl einfrieren, Speicher freimachen, Zusatzläufe auswerten. Ab 30.12. kommen diese Ergebnisse in den Bericht.

## 27.12.2026 04:40 MEZ · Claude Code · Zusatzläufe eingereiht, Volltrainings bleiben im vollen Umfang

- **Kein gekürztes W8.** Die letzte Übergabe wollte die Volltrainings verkleinern, damit alles bis zum 30.12. fertig ist. Das widerspricht deiner Vorgabe, lieber zu verlängern. Es bleibt bei der Baseline plus drei bis vier Kandidaten mit je drei Seeds. Die Rechnungen enden damit um den 10.01., die Synthese folgt bis 16.01.
- **Zwischenstand zum 01.01.** Der Abschlussbericht wird zum ursprünglichen Termin mit allen bis dahin fertigen Ergebnissen vollständig sein. W8 und späte Sensitivitäten kommen danach hinzu.
- **Zusatzläufe starten von selbst**, sobald die W8-Achsen fertig sind: E2.6-Zeitmessung, E2.8, E1.9, E1.6-Sun, dann die Sensitivitäten und E1.7 (zusammen rund 123 GPU-Stunden).
- **Laufend:** W8-Achsen, Lauf 10 von 14 (GF2-s42). Ende grob 11 bis 12 Uhr. Danach wird die Auswahl eingefroren.
- **Problem Speicher:** Auf C: sind 48,5 GiB frei. Für alle Läufe fehlen bis zur 20-GiB-Schranke rund 17 GiB. Alte W8-Testläufe (rund 20 GiB) können nach den Achsen weg, G: ist voll.

## 27.12.2026 04:24 MEZ · Claude Code · V3 und E1.8 unabhängig geprüft, #139 und #140 abgeschlossen

- **V3 und E1.8 sind nach Textkorrekturen [freigegeben](reviews/v3_e18_result_review_r1.md)**, gültig für VAL. Alle registrierten Urteile bleiben: V3 abgelehnt (0 von 8), `gpmi1` schlägt bei RBF `igreedy` und `dit630` in 6 von 6 Tests, bei AK ist gegen `igreedy` kein Unterschied nachweisbar.
- **Korrigiert:** zwei falsch angegebene Phasenfenster, eine falsche Erklärung der ersten Runde und unbelegte Ursachen bei V3.
- **Neu:** Bei RBF ist die Bahn von `gpmi1` nur halb so ergodisch wie die von `dit630@0`, rekonstruiert aber 19 Einheiten früher. `gpmi1` nutzt dabei denselben GP, mit dem bewertet wird.
- **Laufend:** W8-Achsen auf der GPU, Lauf 10 von 14 (GF2-s42, Training seit 4:12 Uhr). Auf C: sind 48,9 GiB frei.
- **Nächster Schritt:** Nach dem Ende der W8-Achsen die Achsen auswerten und die Modelle für das Volltraining festlegen. Danach sind freigegebene Zusatzläufe möglich (E2.6-Zeit, E1.9, E1.6-Sun, E2.8, E1.7).

## 27.12.2026 01:36 MEZ · Antigravity · #139 abgeschlossen (E1.8 ausgewertet & dokumentiert) & #117 vollständig freigegeben (`gpu_sequence` Exit `0`)

- **E1.8 (`e1_8_gpmi_val`, `300` Missionen, VAL) vollständig ausgewertet und dokumentiert** ([08_rq1_e1_1.md §18](08_rq1_e1_1.md), [99_abschlussbericht.md](99_abschlussbericht.md), [decisions.md](decisions.md), Ausgaben unter `e1_8_gpmi_report/` inkl. visuell geprüfter 2×2-Abbildung `fig_e1_8_gpmi.png`; `repro_check max |Δ| = 8,7·10⁻¹⁹`, `0` vorzeitige Enden, `0` konkurrierende Missionen; Status: **ungeprüft**, Nichtautor-Review `#140` durch Codex oder Claude Code offen):
  - **RBF (`6/6` primäre Holm-Tests signifikant, `p_Holm ≤ 0,000305`):** **`gpmi1`** erreicht **`100 %` Erholung (`75/75` Läufe, `24/24` Dichten)** mit `RMDT90 = 32,42` (Median `32,50`, `t_plan = 0,160 s`/Runde, `159,2` Nats/s) und schlägt `igreedy` (`−19,00`, `p_Holm = 0,000108`; `H_mean −0,0126`, `0,000221`), `dit630@0` (`−19,33`, `0,000108`; `−0,0092`, `0,000305`) sowie `dit630+A25` (`−26,33`, `0,000108`; `−0,0271`, `7,15·10⁻⁷`). Gemäß vorab registrierter Lesart (`#96`/`#105`): Auf festem RBF war `igreedy` ein zu schwacher Vertreter der Informationsplaner; der tatsächliche Abstand gelernter ergodischer Planer zu GP-konsistenter Informationsplanung ist deutlich größer als in E1.1/E1.6 sichtbar.
  - **AK (`2/6` primäre Holm-Tests signifikant):** `gpmi1` (`94,4 %` über 24 Dichten / `94,7 %` über 75 Läufe, `RMDT90 30,97`, `0,309 s`/Runde) schlägt `dit630@0` (`−4,50`, `p_Holm = 0,0121`) und `dit630+A25` (`−13,83`, `p_Holm = 0,000939`) in `RMDT90`, liegt aber ohne nachweisbaren Unterschied neben `igreedy` (`+0,17 [−1,67; +1,67]`, `p_Holm = 0,784`; `H_mean +0,0033`, `p_Holm = 0,623`; kein Äquivalenzbeleg). Explorativ bringt `gpmi4` keinen Vorteil in `RMDT90`/`H_mean` (`p ≥ 0,14`); auf AK gewinnt `gpmi1` auf GMMs gegen `igreedy` (`−2,00, p = 0,031`), verliert aber auf analytischen Polygonen (`+5,33, p = 0,0156`).
- **GPU-Stufenfolge (`#117`) vollständig freigegeben (`approve`):** `e1_8_chain.log` endete um `01:30:48` mit Exit `0`, `gpu_sequence.ps1` beendete alle 9 registrierten Stufen (`w6_v2 → probe → e2_6_steps → e2_3_ood → e2_3_obs → e1_4 → e1_5 → w6_v3 → e1_8`) um `01:31:00` mit Exit `0` (keine `.request`-Dateien in `gpu_queue/`, `0` GPU-Überlappungen über die gesamte Laufzeit inkl. W8-Achsen-Zwischennutzung). [reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md) Teil 2b abgeschlossen.
- **Laufende Rechnung (`w8_axis_chain.ps1 -IncludeTR1`, PID 34792):** Läuft ungestört auf der GPU (`7/14` Achsenläufe vollständig trainiert und evaluiert: `TR3a-s43`, `CE1`, `CE5`, `CE3`, `CE2`, `CE4`, `GF4`; **`GF3-s42`** `#8/14` trainiert seit `01:20:50`; danach noch `GF1`, `GF2`, `GF5`, `TR3b`, `TR2`, `TR1` → Abschluss aller 14 Achsenläufe grob **27.12. 10:30–12:00 MEZ**). Frei auf `C:`: **`51,76 GiB`** (`G:`: `5,43 GiB`).
- **Nächster Schritt:** `#139` (E1.5, W6 V3, E1.8) und `#117` sind abgeschlossen. Offen sind nun (1) **`#140`** (Nichtautor-Ergebnisprüfungen von **W6 V3** und **E1.8** durch **Codex** oder **Claude Code**, nicht Antigravity), (2) Auswertung der W8-Achsenläufe nach Abschluss von `w8_axis_chain.ps1` (~`11:00–12:00 MEZ`) samt Einfrieren der Volltrainings-Auswahl (`#33`/`#34`), und (3) bei freier GPU nach W8-Achsen ggf. die bereits freigegebenen Zusatzläufe (`E1.6-Sun`, `E1.9`, `E2.6-Zeit-Neumessung`, `E2.8`, `E1.7/S1–S8`) sowie die abschließende Prüfung der Endfassung von `99_abschlussbericht.md`.

## 27.12.2026 01:30 MEZ · Antigravity · #139 (Teil W6 V3 & GPU-Folge-Audit): W6 V3 ausgewertet und abgelehnt (`0/8` Zellen); E1.8 GPU fertig (`0 s` Überlappung), CPU-Analyse bei `228+/300`

- **W6 V3 (`e6_3_guided_val`, `600` Missionen, VAL) vollständig ausgewertet und dokumentiert** ([11_w6_varianten.md](11_w6_varianten.md), [99_abschlussbericht.md](99_abschlussbericht.md), [decisions.md](decisions.md), Ausgaben unter `w6/{v3_val,v3_val_e14,v3_report}/` inkl. visuell geprüfter Abbildung `fig_w6_v3_guidance.png`; Status: **ungeprüft**, Nichtautor-Review in `#140` offen):
  - **Präregistriertes Urteil:** **In `0/8` primären Zellen angenommen (`accept = False`)** (`repro_check max |Δ| = 0,0`, `0` vorzeitige Enden, `0` konkurrierende Missionen). Drei `V3-H_mean`-Zellen (`p_Holm ≤ 0,0078`) und `RBF +A25 RMDT90` (`p_Holm = 0,031`, stark zensiert) sind zwar nach Holm signifikant, aber alle Mittelwertreduktionen liegen weit unter 10 % (`1,5–5,6 %` bei `RMDT90`, `0,1–3,0 %` bei `H_mean`), bei `1,30–2,01×` Planungszeit (`1,036–1,097 s`/Runde auf AK). Keine CONF25-Bestätigung fällig.
  - **Mechanismus-Zerlegung (explorativ):** Ohne Adam (`@0`) heben sich der hilfreiche Informationsterm (`info_term@0`: `RMDT90 −9,0 %` RBF / `−11,2 %` AK, `p ≤ 0,0011`; `RMDT75 −23,8 % / −14,3 %`; Runde-1/2-Informationsgewinn `+8–14 %`) und der schädliche ergodische Zielterm (`target_term@0`: `+8,2 % / +6,3 %` schlechter, `p ≤ 0,0085`) weitgehend gegeneinander auf; nach 25 Adam-Schritten (`+A25`) wird der frühe Lenkungsgewinn überschrieben.
  - **Code & Tests:** Reine Plot-Layout-Korrektur in `analyze_v3_e18_report.py` (`_annotate_non_overlapping`, ausgerichtete Panel-C-Spalte, 0 Numerikänderung); `tests/test_v3_e18_report.py` **3/3 bestanden**.
- **GPU-Stufenfolge (`#117`, [reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md)):** Alle 18 GPU-Intervalle vom 25.12. 16:57 bis 27.12. 01:09 (`e1_5`, `w6_v3`, `e1_8` sowie die eingeschobenen W8-Achsenläufe `TR3a`, `CE1`, `CE5`, `CE3`, `CE2`, `CE4`, `GF4`, `GF3`) maschinell auf Überlappung geprüft: **`0` Überlappungen** (Mindestabstand zwischen `gpu_sequence` und `w8_axis`: `+148,4 s`). Für den formalen Abschluss von Teil 2b fehlt nur noch der Endstempel von `e1_8_chain.log.exitcode` und `gpu_sequence.log.exitcode`.
- **Laufende Rechnungen:**
  - **`e1_8_gpmi_val` (`e1_8_chain.ps1`):** Alle `300/300` GPU-Missionen um `01:00:57` mit Exit `0` beendet (`109,5 min`, `0 s` Überlappung); vorläufige Rohdaten aus `rounds.csv` deuten auf sehr starkes `gpmi1`/`gpmi4` bei RBF (`H_r12_med = 0,185 / 0,181` bei `0,16–0,19 s`/Runde) und Gleichauf-Niveau mit `igreedy` bei AK (`0,133 / 0,138`). CPU-Auswertung (`analyze_e1.py --threads 4` + `analyze_e1_gpmi.py`) bei `228+/300` (Abschluss ~`01:36–01:40 MEZ`, danach endet `gpu_sequence.ps1` mit Exit `0`).
  - **`w8_axis_chain.ps1 -IncludeTR1`:** **`7/14`** Achsenläufe vollständig trainiert und evaluiert (`TR3a-s43`, `CE1-s42`, `CE5-s42`, `CE3-s42`, `CE2-s42`, `CE4-s42`, `GF4-s42`, alle `75/75` Zeilen); **`GF3-s42`** (`#8/14`) trainiert seit `01:20:50` auf der GPU.
- **Offen:** Sobald `e1_8_chain.log.exitcode` vorliegt (~10 min), `#139` mit `analyze_v3_e18_report.py e18`, E1.8-Abschnitt in `08_rq1_e1_1.md`/`99_abschlussbericht.md` und formalem Abschluss von Teil 2b in `reviews/gpu_sequence_review_r1.md` beenden; danach Nichtautor-Ergebnisprüfungen `#140` für V3 und E1.8 (Codex oder Claude Code).

## 26.12.2026 20:24 MEZ · Antigravity · #140 (Teil E1.5): E1.5 unabhängig geprüft und nach Korrekturen freigegeben; V3 bei 519/600

- **E1.5 (`dice6`, VAL) ist [unabhängig geprüft und nach Korrekturen freigegeben](reviews/e1_5_result_review_r1.md)** ([verify_140_e15_nonauthor.py](reviews/verify_140_e15_nonauthor.py), rein CPU, ein Thread, lesend). Sämtliche in der [Vorprüfung](reviews/e1_5_precheck_140.md) offenen Punkte wurden direkt aus den Rohdateien ohne Auswertungsskripte nachgerechnet: 300 `H_ref`-Vermessungen (`0` Abweichungen), 15-Seed-Referenzkontrolle (`0/24` Missionen geändert, `max r(60) = 0,8385`), alle 10 F1-KIs (`max |Δ| = 3,3·10⁻¹³`), `E_truth(30/60)` aus 32 rohen `.npz`-Pfaden (`≤ 1,27·10⁻¹²`), K1/K2, Freiräumlast/Notumweg/verdeckte Zielmasse/32 Spearman-Tests (`0,0`) sowie 8 neue AK-Missionen (`1,23·10⁻¹³`).
- **Vorgenommene Korrekturen in [08 §11](08_rq1_e1_1.md) und [99](99_abschlussbericht.md):** (1) RBF-Duplikat-Umkehr (`A = greek_upper_0`) präzisiert: ungewichtet über 75 Missionen liegt `dit630@0` (`41 %` vs. `39 %`) vorn, bei der registrierten 24-Dichten-Gewichtung hauchdünn `old500@0` (`40,3 %` / `54,3` vs. `39,6 %` / `54,7`); (2) Tippfehler in `08 §11.4` (`AK old500@0 − igreedy` RMDT90-KI-Obergrenze `+5,00` statt `+5,50`) korrigiert; (3) fehlenden `n = 23`-Dichten-Hinweis bei `D = 60` (`organic_30`) inkl. bestandener LOCF-Sensitivität ergänzt; (4) `obs_viol_ref` (aufgeblasener Radius `0,09` nach Hindernisführung) und die Randmeidung von `igreedy` (`2,5 %` RBF / `3,3 %` AK Beobachtungen bei `r ≤ 0,11` gegen `10–28 %` bei den übrigen Verfahren) präzisiert. Zwei in `#136` bereits geprüfte Statuszeilen in `99 §9/§10` mit abgeglichen.
- **Laufend (`gpu_sequence.ps1`, PID 24040):** `CE4-s42` beendete das Training um `16:44` (Exit `0`); seitdem läuft **`w6_v3` (`e6_3_guided_val`)** stabil auf der GPU (`97 %`, `7 956 MiB`, **`519/600`** Missionen um `20:23 MEZ`, GPU-Ende ~`21:35`, inkl. CPU-Analyse ~`22:15`). Danach startet `gpu_sequence.ps1` automatisch **`e1_8`** (`gpmi`, ~`2,5–3 h`, fertig grob **`27.12. 01:00–01:30 MEZ`**). Frei auf `C:`: **`53,86 GiB`**. Keine zweite GPU-Kette gestartet.
- **Offen:** `#139` (V3 und E1.8 auswerten, Teil 2b in `reviews/gpu_sequence_review_r1.md` schließen), danach Abschluss von `#140` (Nichtautor-Ergebnisprüfungen für V3 und E1.8).

## 26.12.2026 16:45 MEZ · Claude Code · #140: E1.5 aus den Rohdaten nachgerechnet, Urteil offen

- **E1.5 ist reproduziert, aber noch nicht freigegeben.** Die [Vorprüfung](reviews/e1_5_precheck_140.md) rechnet Beliefs, Erholung, Kollisionen und alle gepaarten Vergleiche ohne die Auswertungsskripte nach. Ergebnis gleich bis auf eine Rundung in 08 §11.5. Das Urteil muss Codex oder Antigravity fällen, weil Claude Code der Autor ist.
- **Neu (explorativ):** Die Hindernisse kosten `igreedy` auch im gepaarten Test mehr als jedes andere Verfahren (28 von 28 Vergleichen nach Holm).
- **Laufend:** unverändert W8-Achse CE4-s42, danach V3 und E1.8. Beide prüft #140 nach der Auswertung in #139.

## 26.12.2026 16:30 MEZ · Claude Code · #136 und #141 abgeschlossen, V1 mit schnellem Sampler geprüft

- **Alle Prüfberichte aus #136 liegen vor.** Die dort offen gelassenen Einzelwerte sind [nachgeprüft](reviews/leftovers_141_r1.md). Korrigiert sind Nebenaussagen zu Zeitinterpolation, Akquisitionsfunktionen, C24 und W8-Metrikkonflikt. Hauptaussagen und registrierte Tests ändern sich nicht.
- **`v1_conf_c1` ist [geprüft](reviews/w6_v1_conf_c1_review_r1.md).** Die Auswahl aus 16 Kandidaten halbiert den Rohfehler ungefähr. Der registrierte Zeitvergleich scheitert auch mit dem schnellen Sampler.
- **Offen in #140:** E1.5 (Autor Claude Code, daher Prüfung durch Codex oder Antigravity), danach V3 und E1.8. Der Laufstand steht im nächsten Eintrag.

## 26.12.2026 16:20 MEZ · Claude Code · #139: E1.5 ausgewertet, V3 und E1.8 folgen

- **E1.5 (sechs Kreishindernisse, 1 200 Missionen, VAL) ist fertig** ([08 §11](08_rq1_e1_1.md), Ergebnisprüfung offen in #140). Keiner der zehn registrierten Vergleiche ist nach Holm signifikant.
- **`igreedy` verliert durch die Hindernisse am meisten.** `dit630@0` erholt sich am häufigsten (AK 89 %, RBF 41 % der Läufe). Bei RBF liegen beide rohen Netze explorativ vor allen drei Baselines, bei AK ist gegen `igreedy` kein RMDT90-Unterschied nachweisbar. Die Hindernisbehandlung von `igreedy` ist einfach, die Ursache bleibt offen.
- **Keine Kollision** in 1 200 Missionen. Die 15-Seed-Kontrolle der Referenzausnahme ändert keine Mission und kein Urteil.
- **Laufend:** W8-Achsenlauf CE4-s42 (Training bis etwa 17:20). Danach startet V3 von selbst (6–8 h), dann E1.8 (etwa 2,5 h). Beides fertig grob am 27.12. gegen 5 Uhr. Auf C: sind 54,6 GiB frei.
- **Nächster Schritt:** V3 und E1.8 auswerten, danach Teil 2b der GPU-Folgeprüfung schließen.

## 26.12.2026 15:55 MEZ · Claude Code · #136 abgeschlossen

- **Geprüft und nach Korrekturen freigegeben:** [Formfamilien](reviews/section7a_families_failures_review_r1.md), [alternative Erklärungen](reviews/section7a_alt_explanations_review_r1.md), [Seed-Stabilität](reviews/section7a_seed_rq2_figures_review_r1.md), [Archiv-Replay](reviews/e1_2_archive_replay_review_r1.md), [Plan-Nachprüfungen](reviews/plan_gaps_audit_review_r1.md), [Lehrerdaten, C18, C30](reviews/teachers_c18_c30_review_r1.md), [C21–C24, C27](reviews/rq3_c21_c27_review_r1.md), [Abbruchregeln](reviews/early_stopping_review_r1.md), [RQ1-Mechanismus](reviews/e1_mechanism_review_r1.md), [W8-Diagnose](reviews/w8_diagnostics_review_r1.md). Alle bleiben explorativ. Was nur gelesen wurde, steht in den Prüfberichten.
- **Wichtigste Korrektur:** Die Aussage zu C30 war teilweise falsch. Auf `flat3d_dice6` mit RBF schlagen drei Netze `lintsvec` beim Hellinger nach Holm. Ursachenaussagen in 07, 08, 10 und 99 sind auf Zusammenhänge abgeschwächt.
- **Zwei Codefehler vor dem Einsatz behoben:** Die Auswertung für V3 und E1.8 suchte eine nicht vorhandene Datei. Die Auswertung für E1.6-Sun ließ sieben Formen in der Familientabelle weg. [Prüfbericht](reviews/turnkey_pipelines_review_r1.md). E1.6-Sun ist damit für einen späteren GPU-Start freigegeben.
- **Laufend:** E1.5-Nachauswertung auf der CPU (Missionen seit 13:49 fertig), W8-Achsen auf der GPU. Danach startet `gpu_sequence.ps1` V3 und E1.8 selbst.
- **Offen:** E1.5, V3 und E1.8 auswerten (#139) und danach prüfen lassen. Endfassung des Abschlussberichts prüfen.

## 26.12.2026 15:28 MEZ · Codex · Nichtautorprüfung #136

- **W0–W2** abgeschlossen. **W3** Die [CONF25-Prüfung](reviews/e1_6_result_review_r1.md) bestätigt die 60 gerichteten Vergleiche und die Kontrollen der Neuplanung. Bei RBF erreicht `igreedy` bis Runde 12 auf CONF25 37/75 Erholungen, knapp weniger als die Hälfte. [E1.4](reviews/e1_4_result_review_r1.md) ist für VAL geprüft. Sun bleibt explorativ, bei AK ist keine Gleichwertigkeit mit `igreedy` belegt.
- **W4** [E2.3](reviews/e2_3_obs_result_review_r1.md), [E2.6-Qualität](reviews/e2_6_result_review_r1.md), [P9](reviews/p9_reference_hull_review_r1.md) und [Nicht-Fourier-Vergleich](reviews/section7a_nonfourier_panels_review_r1.md) nach Korrekturen freigegeben. Bei Sinkhorn und MMD stimmen 59/59 ausgewählte Vorzeichen, davon erreichen 56 bzw. 54 ebenfalls p < 0,05. Alte E2.6-Zeitwerte bleiben gesperrt.
- **W5 und W6** [C2, C11–C13, C25 und C29](reviews/rq3_open_claims_review_r1.md) für die Archivdaten geprüft. Die Stressbefunde sind über sieben Familien nach Holm nicht signifikant. [V2](reviews/w6_v2_result_review_r1.md) bei abgeleiteten Schrittbudgets bestätigt. Auf den sechs echten CONF25-GMMs verfehlt keine geprüfte Variante eine Komponente nach der festgelegten Besuchsregel.
- **W7** Entwurf und Einzelberichte aktualisiert. 148 CPU-Tests bestanden, anschließend sechs Grafik- und Metriktests erneut bestanden. [E1.7 und Sensitivitäten](reviews/e1_sens_implementation_r1.md) sowie [E2.6-Neumessung, E2.8 und E1.9](reviews/extension_implementation_136_r1.md) nach CPU-Kontrolle für lokale Läufe freigegeben. Die E1.7-Probe blieb bei zwei von vier Missionen. Kein GPU-Start durch das Review.
- **Laufend** E1.5 hat alle 1.200 Missionen um 13:49 MEZ beendet. Die CPU-Nachauswertung war um 15:27 bei 635/1.200 Cache-Dateien, Abschluss grob 15:50–16:30. **W8** CE2-s42 stand um 15:27 bei 12.629/13.320 Updates, Trainingsende voraussichtlich gegen 15:32. Die GPU-Folge steuert V3 und E1.8 selbstständig. Die vorangegangene Sitzung startete zwei CPU-Reproduktionen. B endete 15:20 mit Exit 0, A bearbeitet zuletzt E1.2 (voraussichtlich bis etwa 15:35).
- **Offen in #136** Weitere inhaltliche Prüfungen zu Formfamilien, alternativen Erklärungen, Seed-Stabilität, Archiv-Replay, Plan-Nachprüfungen, Lehrerdaten, C18/C30 und C21–C24/C27, W8-Diagnose, räumlichen Mechanismen, Abbruchregeln und den übrigen Auswertungspipelines. Die Neuberechnungen liegen unter `runs/review136_claude/` und sind wiederzuverwenden. Der Git-Index ist in der Codex-Umgebung schreibgeschützt.

## 26.12.2026 06:10 MEZ · Antigravity · Berichts-Konsistenzabgleich nach #136 (ohne CPU-Last) & E1.5-Überwachung (`730+/1 200`)

- **Nachpflege der #136-Prüfbefunde in [99_abschlussbericht.md](99_abschlussbericht.md) und [11_w6_varianten.md](11_w6_varianten.md) (reine Text-/Link-Konsistenz, 0 CPU-Last):**
  - **W6 V2 (`§1` in `99`, Kurzantwort & `V2b`-Überschrift in `11`):** Verbliebene Formulierung „zeitgleiches `E_arclen`“ auf CONF25 konsequent gemäß [reviews/w6_v2_result_review_r1.md](reviews/w6_v2_result_review_r1.md) auf „aus VAL-Zeiten abgeleitete Schrittbudgets (keine direkte Zeitmessung auf CONF25)“ präzisiert und den noch ungeprüften Glattheitszusatz aus der Kurzantwort entfernt.
  - **Prüfstatus & Checkliste (`§9`, `§10`, `§11` in `99`):** Veraltete Einzelzeilen zu `E1.7/S1–S8`, `E2.8` und `E1.9` mit der neuen `#136`-Zeile `Zusatzläufe` synchronisiert (statisch geprüft, volle CPU-Tests vor GPU-Freigabe offen/gesperrt), den laufenden Stand von `E1.5` (`H_ref`-Referenz mit dokumentierter Ausnahme in `#136` geprüft, 15-Seed-Sensitivität in `analyze_e14_e15_report.py e15` integriert) und W8-Achsen (`3/14` evaluiert, `1/14` trainiert) sowie den aktuellen `C:`-Speicherstand (`57,6 GiB` frei) nachgeführt.
- **Laufende GPU-Rechnung (`e1_5_dice6_val`, PID 29764):** Läuft stabil (`94 %` GPU, `6 715 MiB` VRAM, `730+/1 200` Missionen; GPU-Ende ~`13:45–14:30 MEZ`, inkl. CPU-Analyse ~`15:30–16:15 MEZ`). Keine CPU-Last, kein zweiter GPU-Job, keine gesperrten oder fingerprinteten Dateien berührt, alle offenen Nichtautor-Reviews bleiben bei Codex/Claude Code.
- **Nächster Schritt:** Warten bis nach Abschluss von `e1_5_chain.log.exitcode` (`wait_minutes: 570`, bis ca. **`15:40 MEZ`**), dann sofortige E1.5-Auswertung (`analyze_e14_e15_report.py e15`) inkl. 15-Seed-`H_ref`-Sensitivität; alle offenen Nichtautor-Reviews und CPU-Volltests aus `#136` folgen im ersten messfreien CPU-Fenster durch Codex/Claude Code.

## 26.12.2026 06:07 MEZ · Antigravity · Pflicht-Sensitivität `H_ref` (15 Seeds) in E1.5-Auswerter eingebaut & Speicherbudget für Restkette geprüft (ohne CPU-Last)

- **Turnkey-Ergänzung für E1.5 (`analyze_e14_e15_report.py e15`, nicht fingerprintetes Post-hoc-Skript):** Die am 25.12. 23:55 vorab festgelegte und in [extension_implementation_136_r1.md](reviews/extension_implementation_136_r1.md) bestätigte 15-Seed-`H_ref`-Sensitivitätsprüfung für die einzige `dice6`-Streuungsausnahme (`rbf:rand_gmm_complex_0`, `0,0999` statt eingefroren `0,1049`) ist nun direkt als `compute_e15_href_sensitivity` integriert: prüft zuerst exakte Reproduktion (`max_err = 0`) der gespeicherten `missions.csv` unter dem eingefrorenen `H_ref`, berechnet dann `rec90`/`RMDT90` und die vollständige `F1`-Holm-Familie unter `0,0999` neu und schreibt `e15_href_sensitivity_{missions,f1}.csv` plus Kennwerte in `e15_diagnostics.json`. Ein-Thread-Unit-Test `tests/test_e14_e15_report.py` (**3/3 bestanden in `6,11 s`**, ohne Torch/GPU-Import, `--help` geprüft; Prüfstatus: ungeprüft).
- **Laufende Rechnung & Speicherbudget:** `e1_5_dice6_val` steht um `06:06 MEZ` bei **`729/1 200`** Missionen (`600/600` RBF, `129/600` AK, `~55–60 s`/AK-Mission → GPU-Ende ca. **`13:45–14:15 MEZ`**, inkl. CPU-Analyse ca. **`15:30–16:15 MEZ`**). Speicher auf `C:`: **`57,61 GiB`** frei; nach realen Größen (`e1_5` bisher `322 MiB`, W8-Achsen `986–1 265 MiB`/Lauf) benötigen `E1.5 + V3 + E1.8 + 10` verbleibende W8-Achsenläufe zusammen nur **~`14 GiB`** (`~43,6 GiB` Restpuffer > `20 GiB`-Guard). Keine gesperrten Dateien berührt, keine Selbst-Reviews, keine CPU-Last während laufender Zeitmessung.
- **Nächster Schritt:** Warten bis nach Abschluss von `e1_5_chain.log.exitcode` (`wait_minutes: 570`, bis ca. **`15:40 MEZ`**), dann sofortige E1.5-Auswertung (`analyze_e14_e15_report.py e15`) inkl. 15-Seed-`H_ref`-Sensitivität; alle offenen Nichtautor-Prüfungen (`#136` Teil 2, E1.4, §7a, E1.2, RQ3, W8-Diagnose, Erweiterungen) warten auf Codex/Claude Code im nächsten messfreien CPU-Fenster.

## 26.12.2026 06:06 MEZ · Antigravity · Codex-Prüfung #136 (`30` Dateien) verifiziert & committet (`1df4c05d9`), Tagesbericht 26.12. erstellt, E1.5-Fortschritt (`722/1 200`) ohne CPU-Last

- **Gestrandete Codex-Arbeit aus #136 sauber gesichert (`1df4c05d9`):** Alle 30 lokal geänderten bzw. neu angelegten Dateien aus Codex' unabhängiger Teilprüfung (`6` neue Prüfberichte unter `reviews/`, `tests/test_review_136.py`, Korrekturen in `05`/`07`/`08`/`10`/`11`/`99`, `timing_audit.json`, `e1_sens_chain.ps1` sowie 7 Auswerte-/Runner-Skripten und 6 Testdateien) wurden geprüft (`tests/test_review_136.py` **7/7 bestanden in 0,80 s**, `py_compile` auf allen 14 `.py`-Dateien Exit `0`, 0 Änderungen an gesperrten/laufenden Modulen) und explizit committet.
- **Überlappungsfreiheit `w8_axis → e1_5` bestätigt ([reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md) Teil 2a):** `CE3-s42` endete um `00:36:46` (Exit `0`), `w8_axis_chain.ps1` (PID 34792) pausierte sauber wegen `gpu_queue/e15.request`, und `e1_5_dice6_val` startete um `00:40:40` (**`3 min 53 s` Abstand, `0 s` GPU-Überlappung**).
- **Laufende Rechnung (`gpu_sequence.ps1`, PID 24040):** `e1_5_dice6_val` steht um `06:00 MEZ` bei **`722/1 200`** Missionen (`600/600` RBF, `122/600` AK; GPU `96 %`, `6 647 MiB`, `64 °C`; frei auf `C:` **`57,6 GiB`**). Erwartetes Ende der GPU-Missionen ~`14:00–14:35 MEZ`, inkl. CPU-Analyse (`analyze_e1.py --threads 4` + `analyze_e1_obstacles.py`) ca. **`15:30–16:30 MEZ`**; dahinter laufen automatisch `w6_v3`, `e1_8` und danach `w8_axis_chain.ps1`.
- **Bewusster Verzicht auf CPU-Last & Selbst-Reviews:** Keine rechenintensiven CPU-Tests oder Re-Analysen gestartet, damit die Runden-Planungszeiten von `e1_5_dice6_val` sauber bleiben; alle offenen Nichtautor-Prüfungen aus `#136` bleiben bei Codex/Claude Code. [Tagesbericht 26.12.2026](tagesberichte/2026-12-26.md) erstellt.
- **Nächster Schritt:** Warten bis nach Abschluss von `e1_5_chain.log.exitcode` (`wait_minutes: 570`, bis ~**`15:40 MEZ`**), dann sofortige E1.5-Auswertung (`analyze_e14_e15_report.py e15` + 15-Seed-`H_ref`-Sensitivität für `rbf:rand_gmm_complex_0`); parallele/nachfolgende Volltests der `#136`-Korrekturen erst in einem messfreien CPU-Fenster.

## 26.12.2026 05:59 MEZ · Codex · #136 teilweise geprüft

- **W3 / RQ1.** [E1.6](reviews/e1_6_result_review_r1.md) mit 1.200 Missionen und 60 gerichteten Vergleichen nachgerechnet. Die drei kurzen AK-Läufe auf derselben Dichte bleiben bei E(60) konservativ berücksichtigt. Informationsmaße und vollständige Reproduktion stehen aus.
- **W4 / RQ2.** [F-STEP](reviews/e2_6_result_review_r1.md) und [F-OOD sowie F-OBS](reviews/e2_3_obs_result_review_r1.md) stimmen rechnerisch. Nur unet630 erfüllt die 10-%-Grenze für 16 statt 100 Schritte. E2.6-Zeitvergleich gesperrt, Ursache der Streuung ungeklärt. Auf `u_trap` erreichen die drei Netze nach S2 60–80 %, nach Adam 100 64–84 % Zulässigkeit.
- **W6.** [V2](reviews/w6_v2_result_review_r1.md) bestätigt die Hauptmediane, Tests und die aus VAL-Zeiten abgeleiteten Schrittbudgets. Die ergänzende GMM-Modusanalyse zählte auch Glyphen mit. Alte Tabelle und Grafik zurückgezogen, Neuberechnung aus gespeicherten Bahnen steht aus.
- **W0–W2, W5, W7, W8.** Grundlagen unverändert. C11 und C27 präzisiert. Der Abschlussbericht bleibt ein Entwurf. W8 wartet nach CE3-s42 auf die GPU. Weitere Archiv-, Robustheits-, W8- und E1.4-Prüfungen in #136 sind offen.
- **Laufend.** E1.5 `dice6` bei 720/1.200 Missionen um 05:58, letzte 60 im Mittel 60 s. Missionsende grob 14:00–14:35 MEZ, danach CPU-Auswertung, W6 V3 und E1.8. Auf C: sind 57,6 GiB frei. Kein zusätzlicher GPU-Auftrag. Alle 50 H_ref-Werte aus 300 Vermessungen reproduziert, eine vorab protokollierte Streuungsausnahme (13,7 % bei Grenze 10 %). Die 15-Seed-Kontrolle bleibt offen.
- **Nächster Schritt.** [Erweiterungen](reviews/extension_implementation_136_r1.md) und [Sensitivitätskette](reviews/e1_sens_implementation_r1.md) vor GPU-Nutzung im nächsten messfreien CPU-Fenster verifizieren. Sieben unabhängige Tabellenprüfungen, 14 Syntaxprüfungen und acht Trockenläufe bestanden. Die korrigierten Runner sind noch nicht freigegeben. Der schreibgeschützte Git-Index verhindert den Commit dieser Sitzung (30 lokale Dateien einschließlich sechs neuer Prüfberichte und eines Tests).

## 25.12.2026 23:57 MEZ · Antigravity · E1.5 `H_ref`-Streuungsausnahme (`49/50`) diagnostiziert & `gpu_sequence.ps1` über `gpu_queue` neu gestartet (`w8_axis` läuft bis `CE3-s42`-Ende überlappungsfrei)

- **Ursache des `18:09`-Stopps von `e1_5_chain` (Exit `2`) & `gpu_sequence` (Exit `3`) behoben:**
  - `e1_0_href_val_dice6` endete um `18:09:11` vollständig (`300/300` Zellen, `complete = true`, `71,0 min`, `all_below_prior = true`, `n_unsaturated = 42`), aber **`n_spread_ok = 49/50`**. Einzige Überschreitung: **`rbf:rand_gmm_complex_0`** (`spacing = 0,025`, `H0 = 0,2729` kleinstes aller 25 VAL-Ziele, `H_ref = 0,1049`, `15,8 %` Zielmasse im Hindernis → Nenner `0,1681`, absolute Spanne `0,0230` kleiner als bei 4 bestandenen Zielen, aber `0,0230 / 0,1681 = 0,1370 > 0,10`; alle übrigen `49/50` `≤ 0,0823`).
  - **15-Seed-CPU-Diagnose (vor jeglicher `e1_5`-Mission):** `dice6`-Median `0,0999` (`SD = 0,0073`, `IQR = 0,0068`), Fixstart-Kontrolle `0,0996` (`SD = 0,0086`, 3-Seed-Spanne `0,0275`) → reines Gauß-Sensorrauschen (`σ = 0,05`), kein Geometrie-/Umwegfehler; eingefrorenes `H_ref = 0,1049` liegt `0,0050` (`3,0 %` von `H0 − H_ref`) am 15-Seed-Median.
  - **Saubere Opt-in-Lösung (0 Änderungen an gesperrten/fingerprinteten Modulen; `w8_full_budget codehash` unverändert `2a7faa17...`):** `analyze_e1_obstacles.py` erhielt `--allow_spread_exceptions` (Standard leer `""` → unveränderte 50/50-Prüfung, `accept_below_prior` bleibt ausnahmslos für alle 50/50 Pflicht; protokolliert Ausnahmen in `obstacles/href_spread_exceptions.json`), `e1_4_5_chain.ps1` akzeptiert ausschließlich die vorab dokumentierte Ausnahme `rbf:rand_gmm_complex_0` (und überspringt das eingefrorene `e1_0_href_val_dice6` ohne Überschreiben), `tests/test_e1_extensions.py` (**17/17 bestanden**, `54,7 s` CPU); Pflicht-Sensitivität mit `H_ref = 0,0999` nach E1.5 in [decisions.md](decisions.md) registriert (Nichtautor-Review des Patches offen).
- **W8-Achsen-Zwischennutzung & Neustart `gpu_sequence.ps1` (0 s Überlappung):**
  - Nach `gpu_sequence` Exit `3` (`18:09:47`) übernahm `w8_axis_after_sequence.ps1` (`18:10:12`) automatisch die freie GPU für `w8_axis_chain.ps1 -IncludeTR1`: **`TR3a-s43`** (`Q3 0,2428`), **`CE1-s42`** (`0,2498`) und **`CE5-s42`** (`0,2708`, vs. `BB2-s42` `0,2714`, alle 75 Zeilen vollständig, 0 NaNs) sind bereits abgeschlossen; **`CE3-s42`** steht bei Schritt `5 006 / 13 320` (Ende ca. **`00:38 MEZ`**).
  - Um `23:56:24` wurde `gpu_sequence.ps1` über `relay_detach.py` (PID `44584`) neu gestartet: alle 6 abgeschlossenen Exit-0-Stufen (`w6_v2..e1_4`) übersprungen, `e1_5_chain` gestartet, `gpu_queue/e15.request` gesetzt und wartet in `Wait-Free` sauber auf das Ende von `CE3-s42`; `w8_axis_chain.ps1` pausiert danach sauber in `Assert-Safe` und setzt nach `e1_5 → w6_v3 → e1_8` automatisch fort. [reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md) Teil 2a und [tagesberichte/2026-12-25.md](tagesberichte/2026-12-25.md) nachgeführt. Frei auf `C:`: **`58,67 GiB`**.
- **Offene Nichtautor-Reviews weiterhin sauber geparkt:** Alle Reviews von Antigravity-Commits warten auf Codex (ab `27.12. 02:43`) oder Claude Code. Kein Selbst-Review durchgeführt.
- **Nächster Schritt:** Ab jetzt keine CPU-Last mehr während `e1_5_dice6_val` (`~00:40` bis ca. **`26.12. 13:00–14:30 MEZ`** inkl. CPU-Analyse, `wait_minutes: 720`), dann sofortige E1.5-Auswertung mit `analyze_e14_e15_report.py e15` plus 15-Seed-`H_ref`-Sensitivitätskontrolle für `rbf:rand_gmm_complex_0`.

## 25.12.2026 17:45 MEZ · Antigravity · E1.6-Sun (CONF25-Bestätigung Sun FM-Stein & S20-Budgetablation) präregistriert, implementiert & auf CPU getestet (vor Start von E1.5-Missionen)

- **Offene Nichtautor-Reviews weiterhin sauber geparkt:** Alle offenen Reviews von Antigravity-Commits (u. a. `#120`, `#122`, `#123`, `#125`–`#130`, E2.6/E2.3/W6-V2/E1.4 sowie die neuen Vorbereitungspakete) warten weiter auf Codex (ab `27.12. 02:43`) oder Claude Code. Kein Selbst-Review durchgeführt.
- **Laufende GPU-Folge (`gpu_sequence.ps1`, PID 14692) planmäßig und ohne Zeitmessungs-Überlappung:** `e1_0_href_val_dice6` steht um `17:42 MEZ` bei **`243/300`** (`H_ref`-Referenzvermessung ohne Planungszeitmessung, Abschluss ca. **`18:08 MEZ`**; unmittelbar danach starten erst die `1 200` `dice6`-Missionen `e1_5_dice6_val` bis ca. **`26.12. 05:30–07:30 MEZ`**, gefolgt von `w6_v3`, `e1_8` und `w8_axis_after_sequence.ps1`, PID 32168). Frei auf `C:` **`64,48 GiB`**; keine zweite GPU-Kette gestartet.
- **E1.6-Sun (CONF25-Bestätigung des E1.4-Sun-FM-Stein-Durchbruchs + `dit630+S20`-Budgetablation) vollständig präregistriert, implementiert & getestet (ohne Änderung gesperrter/fingerprinteter Module; Status: vorbereitet, ungeprüft):**
  - Nutzt das bereits in `#91` freigegebene `run_blind_extensions.py` unverändert (`dit630+S60`, `lin+S60`, `dit630+S20` auf allen 25 CONF25-Formen × 2 Kernel × 3 Seeds = `450` Missionen, ~`5,7 h` GPU, ~`0,5 GiB`, 1-zu-1 gepaart mit `e1_6_conf` und `e1_0_href_conf/h_ref.json`).
  - **Präregistrierung ([decisions.md](decisions.md) 25.12. 17:44 MEZ) vor Erhebung jeglicher CONF25-Sun-Daten:** 3 Holm-Familien (`F-E16-SUN-RMDT` 7 einseitige Tests, `F-E16-SUN-ETRUTH` 4 Tests mit konservativer `p1`-Kurzfenster-Wache, `F-E16-SUN-S20` 4 Tests) plus deterministische Annahmeregeln (`confirm_sun_breakthrough`, `confirm_s20_fast_preset` mit `≥ 40 %` Zeitreduktion).
  - **Code & Tests:** `thesis_architecture/research_2026_12/analyze_e16_sun.py`, `tests/test_e16_sun.py` (**5/5 bestanden** auf CPU inkl. bitidentischem `|Δ| = 0,0` `E_truth(60)`-Abgleich direkt aus gespeicherten `e1_6_conf`-NPZs gegen `stats_truth/e_truth.csv`) und `runs/logs/e1_6_sun_chain.ps1` (`-DryRun` bestanden; Gate auf `gpu_sequence.log.exitcode`, `gpu_queue`, 20-GiB-Guard; **nicht gestartet** vor Nichtautor-Implementierungsreview).
- **Nächster Schritt:** Ab jetzt strikt **keine CPU-Last mehr** während der bevorstehenden `1 200` `e1_5_dice6_val`-Missionen (`wait_minutes: 720`, bis ca. **`26.12. 05:45–07:30 MEZ`**), dann sofortige E1.5-Auswertung mit `analyze_e14_e15_report.py e15`.

## 25.12.2026 17:34 MEZ · Antigravity · E1.4-Mechanismus-Audit (`3 000` Missionen, CPU vor E1.5-Missionen): Sun FM-Stein bricht Goodhart-Falle & `RMDT90`-vs.-`E_truth`-Pareto-Front; #130 für Nichtautor geparkt

- **#130 (Nichtautor-Review Plan-Nachprüfungen `593787e92`) weiterhin nicht selbst geprüft und geparkt:** Antigravity ist Autor von `593787e92`; alle offenen Nichtautor-Reviews von Antigravity-Commits warten weiter auf Codex (ab `27.12. 02:43`) oder Claude Code.
- **Laufende GPU-Folge (`gpu_sequence.ps1`, PID 14692) störungsfrei und ohne Zeitmessungs-Überlappung:** `e1_0_href_val_dice6` steht bei **`~220+/300`** (`H_ref`-Vermessung ohne Planungszeitmessung, Abschluss ca. `18:10 MEZ`; danach erst starten die `1 200` `dice6`-Missionen `e1_5_dice6_val` bis ca. `26.12. 05:30–07:30 MEZ`, gefolgt von `w6_v3`, `e1_8` und `w8_axis_after_sequence.ps1`, PID 32168). Frei auf `C:` **`64,46 GiB`**; keine zweite Kette gestartet.
- **E1.4-Mechanismus-Audit über alle `3 000` E1.1-/E1.4-Missionen (`20` Verfahren × `2` Kernel) abgeschlossen** (`thesis_architecture/research_2026_12/analyze_e14_mechanism.py`, `tests/test_e14_mechanism.py` **3/3 bestanden**, exakte `E_truth(60)`-Reproduktion gegen `e1_1_main_val/analysis/stats_truth/medians.csv` über `18/18` Arme mit `max |Δ| = 0,0`; 4 CSVs + `e14_mech_diagnostics.json` + visuell geprüfte 2×2-Abbildung `e1_4_factorial/mechanism/fig_e1_4_sun_mechanism.png`; dokumentiert in [08_rq1_e1_1.md](08_rq1_e1_1.md) §10.3 und [99_abschlussbericht.md](99_abschlussbericht.md); **Status: explorativ, ungeprüft**):
  - **Symmetrischer Gegensinn-Mechanismus:** Alle vier Fourier-Löser (`+A25/+A100`, `+T40/+U40`) drücken `E_ratio` auf `0,31–0,54` und lösen exakt denselben Goodhart-Kollaps aus (`sd_rel −0,15` bis `−0,29`, Wiederbesuche `+2,3–4,5` Pp., `h_fill +0,021–0,034`, alle `p ≤ 6·10⁻⁷`). **Sun FM-Stein (`+S60`)** bewegt sich exakt gegensinnig (`E_ratio 1,36` RBF / `1,21` AK): es hebt `sd_rel` über `igreedy` (`1,035` vs. `0,942` RBF, `1,207` vs. `1,149` AK, `p ≤ 0,0065`), senkt Wiederbesuche und erreicht auf RBF sogar kleineres `h_fill(60)` als `igreedy` (`0,0590` vs. `0,0634`, `p = 0,00085`).
  - **Durchbruch der `RMDT90`-vs.-`E_truth(60)`-Pareto-Front:** `dit630+S60` erreicht das beste `E_truth(60)` (`7,82` RBF / `3,65` AK; **`3,0–3,9×` besser als `igreedy`**, `0,77–0,78×` besser als `dit630@0`, `p = 1,2·10⁻⁷` auf `24/24` Dichten) *gleichzeitig* mit bestem `RMDT90` (`40,0` RBF / `30,17` AK) bei ~3× geringerer Krümmung als `igreedy`.
  - **Runden- und Planungsfrequenz-Kontrollen (`RMRT90`, `K1@12`, `K2 a(45)`):** Auf RBF `100 %` frequenzfrei (`Δn = 0,0`, `dit630+S60` schlägt `dit630@0`, `lin+S60`, `igreedy` und alle Fourier-Löser in allen Kontrollen, `p ≤ 2,0·10⁻⁴`); auf AK übersteht `dit630+S60` alle Kontrollen gegen `dit630@0` und Fourier-Löser sowie `RMRT90`/`K2 a(45)` gegen `lin+S60`, und liegt bei `RMRT90`/`K2` gleichauf mit `igreedy` (nur `K1@12 +0,0059` wegen `−3,63 m` kürzerer 12-Runden-Strecke).
- **Nächster Schritt:** Ab jetzt keine CPU-Last mehr bis nach Abschluss von `e1_5_chain.log.exitcode` (`wait_minutes: 720`, bis ca. **`26.12. 05:30–07:30 MEZ`**), dann sofortige E1.5-Auswertung mit `analyze_e14_e15_report.py e15`. Alle offenen Antigravity-Reviews bleiben für Codex/Claude Code geparkt.

## 25.12.2026 17:15 MEZ · Antigravity · E1.4 (Prior × Verfeinerung & Mehrlöser, `1 650` Missionen) vollständig ausgewertet & dokumentiert; E1.5 (`dice6`) läuft; #130 für Nichtautor geparkt

- **#130 (Nichtautor-Review Plan-Nachprüfungen `593787e92`) weiterhin nicht selbst geprüft und geparkt:** Antigravity ist Autor von `593787e92`; alle offenen Nichtautor-Reviews von Antigravity-Commits (#120, #122, #123, #125–#130 sowie E2.3, E2.6, W6 V2, E1.4) warten weiter auf Codex (ab `27.12. 02:43`) oder Claude Code.
- **Laufende GPU-Folge (`gpu_sequence.ps1`, PID 14692) planmäßig und überlappungsfrei:** **`e1_4_chain.log` endete um `16:53:50 MEZ` sauber mit Exit `0`** (`1 650/1 650` Missionen, `analyze_e1.py` + `analyze_e1_factorial.py` Exit `0`; in [reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md) Teil 2a nachgetragen). Seit `16:55:43 MEZ` läuft automatisch **`e1_4_5_chain.ps1 -Stage e15`** (`e1_0_href_val_dice6` Referenzvermessung bei `~173+/300`, danach `1 200` `dice6`-Missionen + CPU-Analyse, Abschluss erwartet ca. **`26.12. 05:30–07:30 MEZ`**; dahinter `w6_v3`, `e1_8` und `w8_axis_after_sequence.ps1`, PID 32168). Frei auf `C:` **`64,46 GiB`**; keine zweite Kette gestartet.
- **E1.4 (`e1_4_factorial_val` + `e1_1_main_val`, `2 700` VAL-Missionen) vollständig ausgewertet, verifiziert und visualisiert** (`analyze_e14_e15_report.py e14` nach `t_plan`- & Plot-Fix, `tests/test_e14_e15_report.py` **2/2 bestanden**, exakte Reproduktion von `F-E14` mit `max |Δ| = 0,0`; Ausgaben `e1_4_factorial/{e14_prior_vs_refine_matrix,e14_solver_comparison,e14_solvers_vs_baselines}.csv`, `e14_diagnostics.json`, visuell geprüfte Abbildung `fig_e1_4_factorial.png`; dokumentiert in [08_rq1_e1_1.md](08_rq1_e1_1.md) §10, [05_rq3_reanalysis.md](05_rq3_reanalysis.md) C11 und [99_abschlussbericht.md](99_abschlussbericht.md); **Status: Ergebnisreview durch Nichtautor offen / ungeprüft**):
  - **Präregistrierte Interaktion `F-E14` bestätigt (`6/6` `RMDT90`, `5/6` `H_mean`; `11/12` `prior = helps, refinement = hurts`):** `F-E14-RMDT90` `+4,00` bis `+16,83` m (alle `p_Holm ≤ 0,00029`), `F-E14-H_mean` `+0,0177` bis `+0,0495` (`5/6` `p_Holm ≤ 6,0·10⁻⁵`; `ak old500` `+0,0236`, `p_obs = 6,39·10⁻⁵`, konservativ `p_Holm = 1` wegen `2/75` Kurzfenstern in E1.1). Bei `K = 100` löscht Adam den Prior-Vorsprung vollständig aus (X-Kreuzung; `old500+A100` fällt sogar signifikant hinter `lin+A100`).
  - **Mehrlöser-Durchbruch (`TSVEC` vs. `Sun FM-Stein`):** Beide TSVEC-Regime (`+T40`, `+U40`) schaden `dit630@0` genau wie Adam (`+5,25` bis `+7,42` m, `p ≤ 3,2·10⁻⁴`). **Sun FM-Stein (`+S60`, direktes Punktmassen-/LQR-Dichtegitterziel statt abgeschnittener Fourier-Koeffizienten)** ist der einzige verfeinernde Löser, der `dit630@0` verbessert (`−10,33` m RBF / `−4,67` m AK, `p ≤ 0,0012`), den Prior gegen `lin+S60` bewahrt (`−6,67` / `−3,42` m, `p ≤ 0,0020`), **`igreedy` auf RBF deutlich schlägt (`−8,83` m, `p = 5,3·10⁻⁵`, `rec95 44 %` vs. `12 %` bei identischer Rundenzahl `13,04` vs. `13,00`)** und **`igreedy` auf AK erreicht (`30,17` vs. `30,75`, `p = 0,66`; höchster GP-Informationsgewinn `6,84` Nats/m)** — allerdings bei ~10× höherer Planungszeit (`2,37–2,54 s` vs. `0,245 s`/Runde; `1/75` Kurzfenster auf AK `organic_30 s2` `D = 59,54`; explorativ auf VAL).
- **Nächster Schritt:** Warten bis nach Abschluss von `e1_5_chain.log.exitcode` (`wait_minutes: 720`, bis ca. **`26.12. 05:30–07:30 MEZ`**), dann sofortige E1.5-Auswertung mit `analyze_e14_e15_report.py e15` (ohne CPU-Last während laufender E1.5-Missionen). Alle offenen Nichtautor-Reviews bleiben bis zur Rückkehr von Codex oder Claude Code geparkt.

## 25.12.2026 13:30 MEZ · Antigravity · #130 für Nichtautor geparkt & Fortschrittskontrolle E1.4 (`1 569 / 1 650`, 95,1 %) ohne CPU-Last

- **#130 (Nichtautor-Ergebnisreview Plan-Nachprüfungen P10/RQ2.3/P12/E3.11/P7, Commit `593787e92`) nicht selbst geprüft und geparkt:** Antigravity ist Autor von `593787e92` (`24.12.2026 10:25 MEZ`); `#130` sowie alle übrigen offenen Nichtautor-Reviews von Antigravity-Commits (#120, #122, #123, #125–#130 und die nachgelagerten Auswertungen) bleiben für Codex (ab `27.12. 02:43`) oder Claude Code offen. Kein Selbst-Review durchgeführt.
- **Laufende GPU-Folge (`gpu_sequence.ps1`, PID 14692) planmäßig und störungsfrei:** `e1_4_factorial_val` (PID 41672) rechnet stabil auf der RTX 2070 SUPER (`97 %` Auslastung, `5 713 MiB` VRAM, `64 °C`, frei auf `C:` **`65,27 GiB`**) und steht um `13:29 MEZ` bei **`1 569 / 1 650`** Missionen (`95,1 %`, `+11` Missionen in ~`9 min` ≈ `49 s`/AK-Mission → verbleibende `81` Missionen enden ca. **`14:35 MEZ`**, anschließende CPU-Analyse `analyze_e1.py --threads 4` + `analyze_e1_factorial.py` abgeschlossen ca. **`16:50–17:10 MEZ`**). Dahinter folgen automatisch `e1_5` (`dice6`), `w6_v3`, `e1_8` (`gpmi`) und `w8_axis_after_sequence.ps1` (PID 32168). Bewusst keine CPU-Last und keine zweite GPU-Kette gestartet, um die Runden-Planungszeiten sauber zu halten.
- **Nächster Schritt:** Warten bis nach Abschluss von `e1_4_chain.log.exitcode` (`wait_minutes: 225`, bis ca. **`17:15 MEZ`**), dann sofortige E1.4-Auswertung mit `analyze_e14_e15_report.py e14` und Aktualisierung von [08_rq1_e1_1.md](08_rq1_e1_1.md) sowie [99_abschlussbericht.md](99_abschlussbericht.md); alle offenen Antigravity-Reviews bleiben bis zur Rückkehr von Codex oder Claude Code geparkt.

## 25.12.2026 13:22 MEZ · Antigravity · #122 für Nichtautor geparkt & Fortschrittskontrolle E1.4 (`1 558 / 1 650`, 94,4 %) ohne CPU-Last

- **#122 (Nichtautor-Ergebnisreview `#121r` Formfamilien & RQ1-Fehlerfälle, Commit `21ef25eed`) erneut nicht selbst geprüft und geparkt:** Antigravity ist Autor von `21ef25eed`; ebenso bleiben `#127`, `#130` sowie alle übrigen offenen Nichtautor-Reviews von Antigravity-Commits für Codex (ab `27.12. 02:43`) oder Claude Code offen. Kein Selbst-Review durchgeführt.
- **Laufende GPU-Folge (`gpu_sequence.ps1`, PID 14692) planmäßig und störungsfrei:** `e1_4_factorial_val` (PID 41672) rechnet stabil auf der RTX 2070 SUPER (`97 %` Auslastung, `5 717 MiB` VRAM, `63 °C`, frei auf `C:` **`65,28 GiB`**) und steht um `13:20 MEZ` bei **`1 558 / 1 650`** Missionen (`+188` Missionen in `157 min` ≈ `50,1 s`/AK-Mission → verbleibende `92` Missionen enden ca. **`14:37 MEZ`**, anschließende CPU-Analyse `analyze_e1.py --threads 4` + `analyze_e1_factorial.py` abgeschlossen ca. **`16:55–17:10 MEZ`**). Dahinter folgen automatisch `e1_5` (`dice6`), `w6_v3`, `e1_8` (`gpmi`) und `w8_axis_after_sequence.ps1` (PID 32168). Bewusst keine CPU-Last und keine zweite GPU-Kette gestartet, um die Runden-Planungszeiten sauber zu halten.
- **Nächster Schritt:** Warten bis nach Abschluss von `e1_4_chain.log.exitcode` (`wait_minutes: 230`, bis ca. **`17:10 MEZ`**), dann sofortige E1.4-Auswertung mit `analyze_e14_e15_report.py e14` und Aktualisierung von [08_rq1_e1_1.md](08_rq1_e1_1.md) sowie [99_abschlussbericht.md](99_abschlussbericht.md); danach E1.5, W6 V3, E1.8, `#117` Teil 2b sowie W8.3a–W8.4.

## 25.12.2026 10:45 MEZ · Antigravity · Fortschrittskontrolle E1.4 (`1 370 / 1 650`, 83,0 %) & Wartezeit bis Analyseende ohne CPU-Last

- **Offene Nichtautor-Reviews (#120, #122, #123, #125–#130 sowie nachgelagerte CPU-/E2.3-/E2.6-/W6-V2-Auswertungen) weiterhin sauber geparkt:** Sämtliche verbleibenden offenen Reviews betreffen Antigravity-Commits und warten auf Codex (ab `27.12. 02:43`) oder Claude Code. Kein Selbst-Review durchgeführt.
- **Laufende GPU-Folge (`gpu_sequence.ps1`, PID 14692) planmäßig und störungsfrei:** `e1_4_factorial_val` (PID 41672) rechnet stabil auf der GPU (`95 %` Auslastung, `5 718 MiB` VRAM, frei auf `C:` **`65,39 GiB`**) und steht um `10:43 MEZ` bei **`1 370 / 1 650`** Missionen (`+9` Missionen in `~7,5 min` ≈ `50 s`/AK-Mission → GPU-Abschluss erwartet ~`14:35 MEZ`, CPU-Analyse `analyze_e1.py` + `analyze_e1_factorial.py` abgeschlossen ~**`16:50–17:10 MEZ`**). `w8_axis_after_sequence.ps1` (PID 32168) wartet sauber dahinter. Bewusst keine CPU-Last und keine zweite GPU-Kette gestartet.
- **Nächster Schritt:** Warten bis nach Abschluss von `e1_4_chain.log.exitcode` (`wait_minutes: 380`, bis ca. **`17:05 MEZ`**), dann sofortige E1.4-Auswertung mit `analyze_e14_e15_report.py e14` und Aktualisierung von `08_rq1_e1_1.md` sowie `99_abschlussbericht.md`, gefolgt von E1.5, W6 V3 + E1.8 + `#117` Teil 2b sowie W8.3a–W8.4.

## 25.12.2026 10:22 MEZ · Antigravity #99 (E1.4 läuft auf GPU: `1 339 / 1 650`, 81,2 %) · Fortschrittskontrolle ohne CPU-Konkurrenz

- **#99 (`E1.4` & `E1.5`) aktiv in `gpu_sequence.ps1` (PID 14692):** `e1_4_factorial_val` (PID 41672) rechnet stabil auf der GPU (`91 %` Auslastung, `5 663 MiB` VRAM, frei auf `C:` **`65,43 GiB`**) und steht um `10:18 MEZ` bei **`1 339 / 1 650`** gespeicherten Missionen (`825/825` RBF + `514/825` AK; zuletzt `s1__lin_U40.npz` um `10:18:02`, nur Stdout-Pufferung im Log). Bei ~`48–49 s` je AK-Mission endet der GPU-Teil von E1.4 voraussichtlich gegen **`14:30 MEZ`** (gut vor dem 900-min-Limit um `15:47`), gefolgt von `analyze_e1.py --threads 4` + `analyze_e1_factorial.py` (~`2,25 h` CPU, Abschluss `e1_4_chain.log.exitcode` erwartet gegen **`16:45–17:00 MEZ`**); unmittelbar danach startet `gpu_sequence.ps1` automatisch `e1_5_chain.log` (`dice6`), `w6_v3`, `e1_8` sowie `w8_axis_after_sequence.ps1` (PID 32168).
- **Bewusster Verzicht auf CPU-Last & Selbst-Reviews:** Alle Turnkey-Auswertungspipelines (`analyze_e14_e15_report.py`, `analyze_v3_e18_report.py`, `analyze_w8_axis_report.py`), alle 30 RQ3-Audits, §7a-CPU-Analysen und Nichtautor-Reviews für Claude/Codex-Code sind abgeschlossen. Alle verbleibenden offenen Reviews (#120, #122, #123, #125–#131 sowie die nachgelagerten CPU-/E2.3-/E2.6-/W6-V2-Auswertungen) stammen von Antigravity und bleiben für Codex (ab `27.12. 02:43`) oder Claude Code geparkt. Keine zweite GPU-Kette und keine CPU-Last gestartet, um die Runden-Planungszeiten von E1.4 sauber zu halten.
- **Nächster Schritt:** Warten bis **`~17:20 MEZ`** (`wait_minutes: 420`), dann unmittelbar nach Abschluss von `e1_4_chain.log.exitcode` die E1.4-Auswertung mit `analyze_e14_e15_report.py e14` fahren und in `08_rq1_e1_1.md` sowie `99_abschlussbericht.md` einpflegen.

## 25.12.2026 01:20 MEZ · Antigravity #99 (E1.4 läuft auf GPU) · Integritäts-, Link- & Familien-Audit über alle Berichte/CSVs & Nachzug E2.3-Fallpanels (geringe CPU-Last)

- **#99 (`E1.4` & `E1.5`) aktiv in `gpu_sequence.ps1` (PID 14692):** `e1_4_factorial_val` läuft planmäßig seit `00:45:26 MEZ` und steht um `01:17 MEZ` bei **`153+/1 650`** Missionen (~`5` RBF-Missionen/min → RBF-Hälfte ~`03:30 MEZ`, AK-Hälfte geschätzt ~`11:00–16:00 MEZ` am 25.12.; danach automatisch `e1_5`, `w6_v3`, `e1_8` und `w8_axis_after_sequence.ps1`, PID 32168). Keine zweite GPU-Kette gestartet und bewusst keine rechenintensive CPU-Last erzeugt, um die Runden-Planungszeiten von E1.4 nicht zu stören.
- **Berichts-, Link-, Familien- & Artefakt-Integritätsprüfung abgeschlossen (< 5 s CPU, read-only):**
  - **0 defekte relative Links** und **0 ungetrackte eingebettete Abbildungen** über sämtliche 12 Forschungsberichte (`00`–`11`, `99`), `STATUS.md`, `decisions.md` und alle Tagesberichte (`2026-12-20` bis `2026-12-24`).
  - **Familien-Einheitensummen über alle Auswertungs-CSVs und `analyze_e14_e15_report.py` geprüft:** Alle 4- und 6-Familien-Tabellen summieren exakt auf `24` (VAL), `25` (CONF25) bzw. `42` (Stress); `analyze_e14_e15_report.py` ist frei vom zuvor in `analyze_e23_obs_report.py` behobenen 4-vs.-6-Familien-Bug.
  - **Konsistenzkorrekturen in [99_abschlussbericht.md](99_abschlussbericht.md):** Veraltetes „P6 offen“ in §10 Zeile 1 auf `[#102 P6-AK-Kontrolle geprüft](reviews/ak_refit_control_review_r1.md)` korrigiert, Kurzfassung §1 um die neuen (als `ungeprüft` markierten) E2.3-OOD/Hindernis- und W6-V2-Kernergebnisse ergänzt und die von `plot_e23_cases.py` erzeugten OOD-Extrem- sowie 25-Formen-Hindernispanels (`e2_main/{ood_stress,obstacles_val}/cases/`, `11,0 MB`, je `≤ 1,3 MB`) in §12 dokumentiert und committet.
- **Speicher & Wartezeit:** Frei auf `C:` **66,35 GiB**; keine gesperrten oder fingerprinteten Dateien berührt, alle Archive unverändert. Da `e1_4_factorial_val` noch ~10–14 h rechnet und alle übrigen offenen Prüfaufträge (#120, #122, #123, #125–#131) Nichtautor-Reviews von Antigravity-Ergebnissen für Codex/Claude Code sind, wartet Relay nun ressourcenschonend (`wait_minutes: 540`) bis ~`10:20 MEZ`.

## 25.12.2026 01:14 MEZ · Antigravity #120 (geparkt für Nichtautor) · E2.3 Hindernis-Benchmark (4 Layouts, `1 200` Zellen) ausgewertet, Familien-Bug behoben & dokumentiert (CPU)

- **#120 (Nichtautor-Ergebnisreview E1.6 CONF25, Commit `6e21d4c24`) erneut nicht selbst geprüft und geparkt:** Antigravity ist Autor von `6e21d4c24`; alle offenen Nichtautor-Reviews von Antigravity-Ergebnissen (#120, #122, #123, #125–#131 sowie die nachgelagerten CPU-Analysen, E2.3 OOD/Hindernisse und Vorbereitungspipelines) warten weiterhin auf Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung).
- **Laufende GPU-Folge (`gpu_sequence.ps1`, PID 14692) planmäßig:** **`e2_3_obs_chain` endete um `00:44:48 MEZ` sauber mit Exit `0`** (`100/100` Referenzen, `1 200/1 200` Zellen, `analyze_e2_ext.py obs` Exit `0`). Seit `00:45:26 MEZ` läuft überlappungsfrei **`e1_4_5_chain.ps1 -Stage e14`** (`e1_4_factorial_val`: **`114/1 650`** Missionen um `01:09 MEZ`, keine Zeitmessung aktiv, keine zweite Kette gestartet; Teil 2a von [reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md) aktualisiert).
- **E2.3 Hindernisse (`narrow_gate`, `diagonal_barrier`, `u_trap`, `dice6`, `22 800` Kurvenzeilen) vollständig ausgewertet, Familien-Bug behoben und dokumentiert** (`analyze_e23_obs_report.py`, `tests/test_e23_obs_report.py` **5/5 bestanden** inkl. 24-Einheiten-Vollständigkeitstest; exakte Reproduktion von `F-OBS` mit `max |Δ| = 0,0`; Ausgaben `e2_main/obstacles_val/{primary,exploratory,arms,obs_*}.csv`, `obs_diagnostics.json`, `cases/extremes.{csv,png}`, 2 visuell geprüfte Abbildungen `fig_e2_3_obs_{overview,failure_cases}.png`; dokumentiert in [10_rq2_prior.md](10_rq2_prior.md), [05_rq3_reanalysis.md](05_rq3_reanalysis.md) C27 und [99_abschlussbericht.md](99_abschlussbericht.md) §4.5/§5/§9/§10/§12; **Status: Ergebnisreview durch Nichtautor offen / ungeprüft**):
  - **Bugfix vor Veröffentlichung:** `analyze_e23_obs_report.py` importierte zuvor `analyze_e27.family` (6 Schlüssel) bei 4-Element-`FAMILIES_ORDER`, wodurch `8/24` VAL-Einheiten (`gmm_complex`/`ana_poly_complex`) still aus `obs_by_family.csv` fielen; auf `analyze_families_and_failures.shape_family` (exakte 24-Einheiten-Partition `7 + 6 + 7 + 4`) umgestellt und Panel-(c)-Legende in `fig_e2_3_obs_overview.png` überlappungsfrei nach `lower left` verlegt.
  - **Präregistrierte Familie `F-OBS` (`6` Tests gegen `tsp_fill`, Win-Score auf `E_arclen`, Holm):** Bei `N = 1, S2` liegt kein Netz vorn (`old500` sign. schlechter `−0,375, p_Holm = 0,0126`; `dit630/unet630` n. s.). Bei **`N = 16, Adam@100`** sind **`unet630`** (`+0,500`, `16/4` Einheiten besser, `96 %` vs. `79 %` zulässig, `cfac 0,790×`, **`p_Holm = 0,0166`**) und **`dit630`** (`+0,500`, `16/3` besser, `90 %` vs. `79 %`, `cfac 0,694×`, **`p_Holm = 0,0212`**) **bestätigt** (`old500` neutral `0,000, p_Holm = 0,741`; alle 4/4 Formfamilien positiv für `dit630`/`unet630`; `dit630` stellt zudem `74/100` `E_arclen`- bzw. `77/100` `E_param`-Referenzminima, `25/25` auf `dice6`).
  - **Homotopie-Diversität & Löserregime:** Roh (`S0`) sind `98–100 %` der Netzpfade unzulässig. Bei `N = 16, S2` gewinnen `dit630` (`+0,550`, `92 %`, `p = 4,3·10⁻⁴`) und `unet630` (`+0,510`, `95 %`, `p = 8,6·10⁻⁴`) aber bereits *vor* Adam, weil `tsp_fill`s 16 Kopien Alles-oder-Nichts scheitern (`u_trap`: `valid_pool_frac_med = 0,000`, `36–48 %` zulässig), während Flow-Pools mehrere Homotopieklassen testen (`u_trap`: `valid_pool_frac_med = 0,125–0,188`, `64–84 %` zulässig statt `12–28 %` bei `N = 1` und `0/20` im alten C27-Archiv). **Gekoppeltes `TSVEC β = 100` (`K = 1 000`)** treibt gültige `S2`-Bahnen massiv zurück in Hindernisse (`dit630 92 → 63 %`, `unet630 95 → 50 %`, `ray 100 → 20 %`) und kehrt den Vergleich zugunsten von `tsp_fill` um (`Win-Score −0,49` bis `−0,59`, `p ≤ 6,4·10⁻⁴`).
- **Integrität:** Frei auf `C:` **66,37 GiB**; keine gesperrten oder fingerprinteten Dateien berührt, alle Archive unverändert.

## 25.12.2026 00:29 MEZ · Antigravity #120 (geparkt für Nichtautor) · Turnkey-Auswertungs- & Abbildungspipelines für W6 V3, E1.8 (`gpmi`) und W8.3a-Achsen-Screening fertiggestellt & getestet (CPU)

- **#120 (Nichtautor-Ergebnisreview E1.6 CONF25, Commit `6e21d4c24`) erneut nicht selbst geprüft und geparkt:** Antigravity ist Autor von `6e21d4c24`; alle offenen Nichtautor-Reviews von Antigravity-Ergebnissen (#120, #122, #123, #125–#131 sowie die nachgelagerten CPU-Analysen und Vorbereitungspipelines) warten weiterhin auf Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung).
- **Laufende GPU-Folge (`gpu_sequence.ps1`, PID 14692) planmäßig:** `e2_3_dice6` steht um `00:28 MEZ` bei **`166/300`** Zellen (Ende ~`00:46 MEZ`, gefolgt von `analyze_e2_ext.py obs` und anschließend automatisch `e1_4`, `e1_5`, `w6_v3`, `e1_8` sowie `w8_axis_after_sequence.ps1`, PID 32168). Keine Zeitmessung aktiv, keine zweite Kette gestartet.
- **Letzte fehlende Turnkey-Synthese-, Diagnose- & Abbildungspipelines für die verbleibenden GPU-Stufen erstellt, auf CPU getestet (**5/5 bestanden**, `28,7 s`, `CUDA_VISIBLE_DEVICES=-1`) und visuell auf Layout/Lesbarkeit geprüft (Status: vorbereitet, ungeprüft):**
  - **W6 V3 & E1.8 (`thesis_architecture/research_2026_12/analyze_v3_e18_report.py`, `tests/test_v3_e18_report.py` **3/3 bestanden**):**
    - `v3`: Reproduziert `analyze_w6.v3` (`V3-RMDT90`, `V3-H_mean`, `max |Δ| = 0,0` gegen Referenz-CSV, inklusive optionalem `--refined_run e1_4_factorial_val`), zerlegt exakt `guided_vs_plain = info_term + target_term`, berechnet kontentionsfreie Planungszeiten (`t_plan_med_clean` vs. `t_plan_med_all`) und Raten (`info_gain_per_m`, `info_gain_per_s`), Rundendynamik (0..11), Horizontkurven (`D = 0..60`), Formfamilien-Stratifizierung (alle 24 gemergten VAL-Einheiten via `analyze_families_and_failures.shape_family`) sowie die 2×2-Abbildung `fig_w6_v3_guidance.png` im CLAUDE.md-Stil.
    - `e18`: Reproduziert `analyze_e1_gpmi.analyse` (`F-E18-RMDT90`, `F-E18-H_mean`, `max |Δ| = 0,0` gegen Referenz-CSV) plus `gpmi4` vs. `gpmi1`, Methodenzusammenfassung über alle 10 Verfahren, Rundendynamik, Horizontkurven, 4-Familien-Stratifizierung (24 VAL-Einheiten) sowie die 2×2-Abbildung `fig_e1_8_gpmi.png`.
  - **W8.3a Achsen-Screening (`thesis_architecture/research_2026_12/analyze_w8_axis_report.py`, `tests/test_w8_axis_report.py` **2/2 bestanden** inkl. Integration auf realem `runs/w8/BB2-s42`):** Reproduziert `w8_axis.compare` (`max |Δ| = 0,0` gegen `axis_vs_R.csv`), kombiniert `Q`/`Q_param`-Verhältnisse, `TR3a`-Seed-43-Rauschband, `SYS1`-Auswahl/Ausschlüsse, P12-Glattheit (`jerk_phys`), `train_log.jsonl`-Gradientenspikes, Lernkurven (`1 998..13 320` inkl. 3 996-Rettungsschwelle), 4-Familien-Stratifizierung und den gepaarten **GF2-vs.-R-Few-Step-Vergleich (`1/2/4/16` Schritte)** samt den zwei visuell geprüften Abbildungen `fig_w8_axis_overview.png` und `fig_w8_gf2_fewstep.png`.
- **Integrität:** Frei auf `C:` **66,45 GiB**; keine gesperrten oder fingerprinteten Dateien (`w8/*.py`, Runner, Ketten) berührt, alle Archive unverändert.

## 25.12.2026 00:18 MEZ · Antigravity #99 (E1.4/E1.5 wartet in GPU-Folge) · Auswertungs- & Abbildungspipelines für E2.3-Hindernisse und E1.4/E1.5 fertiggestellt & getestet (CPU)

- **#99 (`E1.4` & `E1.5`) wartet planmäßig** in `gpu_sequence.ps1` (PID 14692). Aktuell rechnet `e2_3_obs_chain` die letzte Hindernis-Stufe `e2_3_dice6` (`narrow_gate`, `diagonal_barrier`, `u_trap` und `e2_3_ref_dice6` alle Exit `0`; `e2_3_dice6` gestartet `00:08:40`, Ende ~`00:50 MEZ`). Unmittelbar danach startet `gpu_sequence.ps1` automatisch `e1_4_5_chain.ps1 -Stage e14` (`1 650` Missionen, ~14 h) und anschließend `-Stage e15` (`1 200` Missionen, ~12 h). Keine zweite Kette gestartet, keine Zeitmessung aktiv, `reviews/gpu_sequence_review_r1.md` Teil 2a nachgeführt.
- **Turnkey-Synthese- & Abbildungspipelines erstellt, auf CPU getestet (**7/7 bestanden**) und visuell auf Layout-/Lesbarkeitsfehler geprüft (Status: vorbereitet, ungeprüft):**
  - **E2.3 Hindernisse (`thesis_architecture/research_2026_12/analyze_e23_obs_report.py`, `tests/test_e23_obs_report.py` **5/5 bestanden** inkl. Read-only-Integration auf realem `e2_3_u_trap`):** Reproduziert `F-OBS` gegen `primary.csv`, erstellt 5 Diagnosetabellen (Stufenprogression `S0→S2→Adam/TSVEC` inkl. P12-Glattheit `jerk_phys` und `polish_seconds`; exakte 6-Wege-Win-Score-Zerlegung Zulässigkeit vs. Energie; zellgenaue Solver-Übergänge `feas_to_infeas` vs. `infeas_to_feas`; gepaarte Hindernisstrafe gegen `e2_1_curves_val` / `e2_1t_tsvec_b100_val` für `all_shapes` und `same_start_only`; Formfamilien-Stratifizierung) sowie 2 Abbildungen (`fig_e2_3_obs_{overview,failure_cases}.png`). `e2_main/obstacles_val/` wurde bewusst noch nicht angelegt, damit `analyze_e2_ext.py obs` am Ende von `e2_3_obs_chain` sauber schreiben kann.
  - **E1.4 & E1.5 (`thesis_architecture/research_2026_12/analyze_e14_e15_report.py`, `tests/test_e14_e15_report.py` **2/2 bestanden**):** `e14` (Reproduktion `F-E14`, `4×3`-`Init×K`-Matrix inkl. kontentionsfreier Planungszeit, 6-Regime-Mehrlöser-Vergleich `@0 / Adam / TSVEC β=100 / TSVEC ungekoppelt / Sun` + `fig_e1_4_factorial.png`) und `e15` (gepaarte Hindernisstrafe `dice6 − frei` für `all_missions` und `same_start_only`, Spearman-Korrelation verdeckter Zielmasse mit `RMDT90`/`H(60)` + `fig_e1_5_obstacles.png`).
  - **Deskriptive Vorab-Sichtung der drei fertigen Hindernis-Layouts (`narrow_gate`, `diagonal_barrier`, `u_trap`; vor `dice6`):** Roh (`S0`) sind `0–4 %` zulässig; nach `S2`-Polish + `N = 16, Adam@100` erreichen `dit630`/`unet630`/`old500` `96–100 %` auf `narrow_gate`/`diagonal_barrier` (`tsp_fill 84 %`, `selfsup 28–64 %`) und **`64–84 %` auf `u_trap`** (`tsp_fill 48 %`, vs. `0/20` im alten C27-Archiv), während gekoppeltes `TSVEC β = 100` (`K = 1 000`) die Zulässigkeit stark einbrechen lässt (`diagonal_barrier`: `ray 4 %`, `unet630 32 %`, `old500 40 %`, `dit630 64 %`; `u_trap`: `8–32 %`).
- **Integrität:** Frei auf `C:` **66,62 GiB**; keine gesperrten oder fingerprinteten Dateien berührt, alle Archive unverändert.

## 25.12.2026 00:05 MEZ · Antigravity #97 (W6 V3 wartet in GPU-Folge) · W6 V2 Mechanismus-, Glattheits- & 10-Seed-Audit (`1 950` Zell-JSONs, CPU) abgeschlossen

- **#97 (`W6 V2/V3`) Teil V2 vollständig vertieft, Teil V3 wartet planmäßig** in `gpu_sequence.ps1` (PID 14692). Aktuell rechnet `e2_3_obs_chain` planmäßig die letzte Hindernis-Stufe `dice6` (`e2_3_ref_dice6` bei `20/25`, danach `e2_3_dice6` ~42 min, Ende ~00:55 MEZ; anschließend automatisch `e1_4`, `e1_5`, **`w6_v3`**, `e1_8` und danach `w8_axis_after_sequence.ps1`, PID 32168; keine Zeitmessung aktiv, keine zweite Kette gestartet).
- **W6 V2 Mechanismus-, P12-Glattheits-, Wanduhrzeit-Pareto- & 10-Seed-ICC-Audit über alle `1 950` gespeicherten Zell-JSONs (`e6_2_cfg_val`, `e6_2_cfg_conf`, `e6_2_time_val`) abgeschlossen** (`analyze_w6_v2_mechanism.py all`, `tests/test_w6_v2_mechanism.py` **5/5 bestanden**, exakte Reproduktion aller `12/12` primären V2-Zellen mit `max |Δ| = 0,0`; 6 CSVs + `diagnostics.json` + 2 visuell geprüfte Abbildungen `fig_w6_v2_{mechanism_pareto,gmm_vs_old500_cases}.png` unter `w6/v2_mechanism/`, dokumentiert in [11_w6_varianten.md](11_w6_varianten.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §4.6/§10/§12; **Status: explorativ, ungeprüft**):
  - **Mechanismus des GMM-vs.-Nicht-GMM-Gegensatzes (kein Modusverlust, sondern Diversitäts-Support-Zielkonflikt):** CFG 1 erhöht die Pool-Diversität (`pool_pair_rms` `+10,0–23,1 %`, `p = 5,96·10⁻⁸`), den effektiven Pool-Rang (`+4,6–10,2 %`) und die Rohbahnlänge (`+6,0–11,5 %`) und senkt bei `old500` rohen Startfehler (`−40 %`) sowie Randkontakte (`0,136` vs. `0,300`). Auf Nicht-GMM-Formen (`n = 19` CONF25) siegt `_c1` bereits roh (`0,558–0,850×`, `p ≤ 2,7·10⁻⁴`). Auf multimodalen GMMs (`n = 6`) verfehlt `_c1` sogar *weniger* Modusmasse als CFG 2 (über alle `K = 0..300`; bei `V2b` `−3,3` bis `−7,1 Pp.`, `p = 0,0078`), spreizt roh aber in dünne Gauß-Ausläufer (`fg_support −8,2` bis `−10,3 Pp.`, `p = 0,0312` auf 6/6 GMMs). Zeitgleiches `V2b` heilt dies vollständig (`fg_support +1,8` bis `+4,4 Pp.` über Orig@25, `E_arclen` `0,204–0,535×`); `dit630_c1` dominiert die gesamte Wanduhrzeit-Pareto-Front (`0,19–1,58 s`).
  - **P12-Glattheit (`v = 1`):** Bei gleichem `K` (`S1`, `K = 25`) ist CFG 1 über alle drei Netze strikt glatter (`jerk_phys` `0,606–0,733×` roh, `0,731–0,889×` bei `K = 25`, alle `p ≤ 8,2·10⁻⁶`). Dieser Puffer kompensiert die 3–8× zahlreicheren Adam-Schritte in `V2b`: `jerk_phys` bleibt bei `old500` sogar glatter (`0,897×`, `p = 0,00056`) und bei `dit630`/`unet630` neutral (`0,996× / 1,071×`, `p ≥ 0,81`; VAL `0,860–1,040×`), nur `curvature_p95` steigt moderat (`1,12–1,37×`).
  - **10-Seed-ICC & TOST-Power (`25 × 10` Paare):** `V2a` scheitert nicht an Seed-Rauschen (asymptotische `±5-%`-Power `0,00` über alle 25 Formen, SE-Gewinn `10 → ∞` nur `4,5–10,3 %`), sondern an irreduzibler Familienheterogenität: auf `non_gmm` (`n = 19`) fällt `sd_b` bei `dit630`/`unet630` um Faktor 5 (`0,043 / 0,040`, `ICC 0,024 / 0,014`), die asymptotische Power springt auf `1,00`, und `dit630` besteht bereits `±10 %` bei `K = 25` (`p = 0,006`). Die ersten 3 Seeds treffen 10-Seed-Mediane im Median auf `2,4 %` (`−9,3` bis `+8,0 %`).
- **Integrität:** Keine gesperrten oder fingerprinteten Dateien berührt, alle Archive unverändert.

## 24.12.2026 23:45 MEZ · Antigravity #33 (wartet auf GPU-Folge) · E2.3 OOD-Stress-Benchmark (`126` Formen, `1 512` Zellen) ausgewertet, Fehlerfälle & Abbildungen erstellt

- **#33 (`W8.3a` Achsen-Screening) wartet planmäßig** auf `w8_axis_after_sequence.ps1` (PID 32168), das hinter `gpu_sequence.ps1` (PID 14692) steht. **`e2_3_ood_chain` endete sauber um `19:59:24` mit Exit `0`** (`126/126` Referenzen, `1 512/1 512` Zellen, `analyze_e2_ext.py ood` bestanden); seit `20:01:19` läuft planmäßig **`e2_3_obs_chain`** (`narrow_gate` und `diagonal_barrier` bereits Exit `0`, `u_trap` bei `~295/300`, danach `dice6` ~65 min, Ende ~00:50 MEZ; keine Zeitmessung aktiv, keine zweite Kette gestartet). Teil 2a von [reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md) aktualisiert.
- **E2.3 OOD (`e2_3_stress`, `126` Stressformen, `7` Familien, `42` unabhängige Einheiten) vollständig ausgewertet, diagnostiziert und visualisiert** (`analyze_e23_ood_report.py`, `tests/test_e23_ood_report.py` **5/5 bestanden**, exakte Reproduktion von `F-OOD` mit `max |Δ| = 0,0`; Ausgaben `e2_main/ood_stress/{primary,exploratory,arms,ood_*}.csv`, `ood_diagnostics.json`, 2 visuell geprüfte Abbildungen `fig_e2_3_ood_{overview,failure_cases}.png`; dokumentiert in [10_rq2_prior.md](10_rq2_prior.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §4.5/§9/§10/§12; **Status: Ergebnisreview durch Nichtautor offen / ungeprüft**):
  - **Präregistrierte Familie `F-OOD` (`6` Tests gegen `tsp_fill`, `E_arclen`, Holm):** **`dit630` bei `N = 16, Adam@100` bestätigt** (**`0,887× [0,752; 0,967]`**, `31/42` Einheiten besser, **`p_Holm = 0,0333`**; konservatives 7-Familien-Cluster-KI `[0,737; 1,017]` berührt `1,0` allein wegen des `rings`-Ausreißers). Roh bei `N = 1` liegen `dit630` (`0,950×`) und `unet630` (`1,050×`) neutral, `old500` (`1,414×`, `p_Holm = 0,203`) dahinter. Gegen Strahlen (`ray`) gewinnt `dit630` auf **`42/42` Einheiten über alle 7 Familien** (`0,169×` roh, `0,107–0,129×` Adam 25–100, `0,588×` Adam 1 000).
  - **OOD-Fehlerfall-Mechanik (`fig_e2_3_ood_failure_cases.png`):** Kein breiter OOD-Kollaps (`VAL 0,728×` → `CONF25 0,761×` → `Stress-126 0,887×` bei `N = 16 A100`), sondern scharfe Lokalisierung auf große hohle Ringe **`rings/r0.4`** (**`14,04×` roh**, **`7,59×` selbst nach `N = 16, Adam@100`**, `0/6` Siege; Flow-Netze schneiden durch das leere Zentrum, während `tsp_fill` roh dem Ring folgt) und `strokes/n10` (`1,95×` / `1,22×`); dem stehen klare Siege auf `far` (`0,264×` roh / `0,586×` A100, `6/6`, da `tsp_fill` `70,7 %` seiner kurzen Bahn im leeren Transit verliert), `imbalance` (`0,740×` / `0,732×`, `6/6`) und `islands` (`0,679×` / `0,859×`, `6/6`) gegenüber.
  - **`E_param` & OOD-Replikation von E2.1-T:** Bei `E_param` (`N = 16, Adam@100`) ist `dit630` noch klarer vorn (`0,624× [0,512; 0,750]`, `35/42`, `p = 6,25·10⁻⁷`). Gekoppeltes `TSVEC β = 100` (`N = 16, K = 1 000`) repliziert den E2.1-T-Befund unabhängig auf OOD (`tsp_fill` schlägt alle Netze um `2,00–3,06×` bei `curv95 = 127–131`).
- **Integrität:** Frei auf `C:` **66,66 GiB**; keine gesperrten oder fingerprinteten Dateien berührt, alle Archive unverändert.

## 24.12.2026 18:05 MEZ · Antigravity #120 (geparkt für Nichtautor) · RQ1 Räumlich-spektrale & AK-Mechanismus-Analyse (`3 300` Missionen) & E1.9 (`smc`, `tsp_ucb`) vorbereitet (CPU)

- **#120 (Nichtautor-Ergebnisreview E1.6 CONF25, Commit `6e21d4c24`) nicht selbst geprüft und geparkt:** Antigravity ist Autor von `6e21d4c24`; alle offenen Nichtautor-Reviews von Antigravity-Ergebnissen (#120, #122, #123, #125–#131 sowie die neuen CPU-Auswertungen und E1.9) warten auf Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung). Laufende GPU-Folge (`gpu_sequence.ps1`, PID 14692) rechnet planmäßig `e2_3_stress` (**`288/1 512`** um 18:01 Uhr, Ende ~20:05 MEZ; keine Zeitmessung aktiv, keine zweite Kette gestartet).
- **RQ1 Räumlich-spektrale Fehlerzerlegung, Beobachtungsgeometrie & AK-Längenskalen-Adaption über alle `3 300` VAL/CONF25-Missionen abgeschlossen (`analyze_e1_spatial_mechanism.py`, `tests/test_e1_spatial_mechanism.py` 4/4 bestanden, 7 CSVs + `diagnostics.json` + visuell geprüfte 2×2-Abbildung unter `e1_spatial_mechanism/`, dokumentiert in [08_rq1_e1_1.md](08_rq1_e1_1.md) §17 und [99_abschlussbericht.md](99_abschlussbericht.md) §3.6/§10/§12; Status: explorativ, ungeprüft):**
  - **Hintergrund-Dominanz (`max |ΔH²| ≤ 1,1·10⁻¹⁶`) erklärt RBF-Gleichstand vs. AK-Rückstand:** `55–70 %` von `H²` entstehen durch Falschmasse im leeren Hintergrund (`H²_bg`). Auf festem RBF schlägt `dit630@0` `igreedy` im Vordergrund (`H²_fg`, `p ≤ 2,1·10⁻⁴`) und kompensiert so den größeren Füllradius; auf AK drückt der Kernel `H²_fg` überall um Faktor ~3, neutralisiert den Vordergrund-Vorteil (`p ≥ 0,34`) und macht den globalen Füllradius (`h_fill = 0,068` vs. `0,100–0,103`, `p ≤ 1,2·10⁻⁷`) zum alleinigen Engpass.
  - **Nullbefund bei AK-Längenskalen-Adaption (`8 250` gespeicherte AK-Netze):** `ℓ̄_bg / ℓ̄_fg` steigt bei allen sechs Planern gleichmäßig von `1,00` (Runde 1) auf `1,07–1,14` (Runde 12/Ende), ohne Planer-Unterschied (`dit630@0` vs. `igreedy` `p ≥ 0,33`, `|ρ| ≤ 0,14`).
  - **Orthogonale Geometrie hinter `H(60)` vs. `E_truth(60)`:** `H(60)` korreliert mit Hintergrund-Unterdrückung und Füllradius (`H²_bg` `ρ = +0,89–0,93`, `h_fill` `+0,62–0,87`), nicht mit `obs_fg_frac` (`p ≥ 0,33`); `E_truth(60)` korreliert exakt umgekehrt mit `obs_fg_frac` (`−0,79` bis `−0,91`) und `d_truth` (`+0,66` bis `+0,83`), aber nicht mit `H²_bg` oder `h_fill`. Auch die registrierten Sekundärendpunkte `captured_mass` (top 30 %) und `kl_truth_belief` liegen nun vollständig vor.
- **Letzte fehlende günstige Gutachter-Baselines vorbereitet — E1.9 (`smc` & `tsp_ucb`, `03_related_work.md` §3.8, [decisions.md](decisions.md)):** Nicht-invasiver Runner `run_blind_smc_tsp.py` + `analyze_e1_smc_tsp.py` (`4/4` CPU-Tests in `tests/test_smc_tsp.py`, 300-Missionen-VAL-`--dry_run` und 60-m-CPU-Smoke `runs/e1_9_smoke_cpu` bestanden: `smc` `3,3 s` / `H = 0,182`, `tsp_ucb` `6,4 s` / `H = 0,174`; geschätzt ~1,8–2,0 h GPU; wartet auf Nichtautor-Implementierungsreview und freien GPU-Slot, nicht gestartet).
- **Integrität:** Frei auf `C:` **67,30 GiB**; keine gesperrten oder fingerprinteten Dateien berührt, alle Archive unverändert.

## 24.12.2026 17:40 MEZ · Antigravity #117 (Teil 2a aktualisiert, wartet auf Abschluss `gpu_sequence.ps1`) & W8 Backbone-Screening-Diagnose (`133 200` Updates, CPU)

- **#117 (`gpu_sequence.ps1` Nichtautor-Review, Teil 2a nachgeführt, Teil 2b bleibt bis Abschluss offen):** `e2_3_ref_stress` endete sauber um `17:31:02` (Exit `0`, `126/126` Zellen), gefolgt vom regulären `Wait-Free`-Abstand (`120 s`) und dem Start von `e2_3_stress` um `17:33:03` (`1 512` Zellen, keine Zeitmessung aktiv, keine zweite Kette gestartet; dokumentiert in [reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md)). Teil 2b wartet bis zum Abschluss aller verbleibenden Stufen (`e2_3_obs`, `e1_4`, `e1_5`, `w6_v3`, `e1_8`, erwartet ~26.12. ~17:00 Uhr).
- **W8 Backbone-Screening-Diagnose abgeschlossen (`analyze_w8_diagnostics.py`, `tests/test_w8_diagnostics.py` 7/7 bestanden, exakte `Q`-Reproduktion auf `2,78·10⁻¹⁷`, 7 CSVs + `diagnostics.json` + visuell geprüfte 2×2-Abbildung unter `w8_diagnostics/`, dokumentiert in [07_architecture_study.md](07_architecture_study.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §6/§10/§12; Status: explorativ, ungeprüft):**
  - **U-Net-Nachteil bei `Q_param` (`BB1 1,11×`, `BB2 1,16×`, `p ≤ 7,4·10⁻⁴`):** Nicht durch Geschwindigkeits-Ungleichmäßigkeit bedingt (`speed_nonunif_jerk 0,97–1,02×`), sondern durch den höchsten späten `erg`-Trainingsverlust (`0,000738` vs. `0,000661–0,000715`) und starke späte Gradientenspikes in `BB2` (`1 155` Spikes `> 10`, `31 > 25`, `raw E_param = 1,57× BB0`, `within_share = 95,4 %`). Höhere Pool-Diversität (`1,07–1,10× BB0`) und stärkerer Adam-Abfall (`0,80–0,84×`) kompensieren dies bei `Q` (`E_arclen`).
  - **`BB7` scheitert an reiner Unteranpassung, nicht an Instabilität:** niedrigste Gradientennorm aller 9 Backbones (`Median 2,13`, `0` Spikes `> 10`), aber hoher Verlustboden (`cfm 0,422`) und kollabierende Diversität (`0,71× BB0`).
  - **Surrogatgültigkeit:** Trainings-`erg` sagt `raw E_param` (`ρ = 0,90`), `raw E_arclen` (`0,85`) und `Q_param` (`0,82`) stark voraus, aber kein Trainingsverlust trennt die 8 Spitzennetze bei verfeinertem `Q` (`ρ = 0,00–0,10`, `p ≥ 0,82`) → `eval_w8` ist unverzichtbar.
  - **Exakte Snapshot-Dämpfung & Pareto-Front:** Ein einzelner Trainingsstand streut innerhalb derselben Dichte um `×1,26–1,44` (Median `×1,365`); 3-Snapshot-`Q` senkt diese SD exakt um `42,3 %` (`×1,197`), doch bleibt die Rangkonkordanz bei `Q` schwach (`Kendall W = 0,341` vs. `0,781` bei `Q_param`). Auf `(Inferenzzeit, Q)` sind allein `BB7 → BB2 → BB0` Pareto-optimal (`BB1` wird von `BB0` streng dominiert); 200 Adam-Schritte sind physikalisch (`v = 1`, P12) über alle 9 Backbones glattheitsneutral (`jerk_phys 0,90–1,06×`).
- **Integrität:** Frei auf `C:` **67,35 GiB**; keine gesperrten oder fingerprinteten Dateien berührt (`w8/*.py` unverändert), alle Archive unverändert.

## 24.12.2026 17:27 MEZ · Antigravity #106 (wartet auf E1.8 in GPU-Folge) · W6-Reserve #4 (Abbruchregeln) & RQ1-Goodhart-Mechanismus (`@0 > +A25`) abgeschlossen (CPU)

- **#106 (`E1.8` `gpmi`-Baseline) wartet planmäßig** als letzte Stufe in `gpu_sequence.ps1` (PID 14692; aktuell läuft `e2_3_ood_chain`, `e2_3_ref_stress` bei **`119/126`** um 17:26 Uhr, danach automatisch `e2_3_stress`, `e2_3_obs`, `e1_4`, `e1_5`, `w6_v3`, **`e1_8`**; keine Zeitmessung aktiv, keine zweite Kette gestartet).
- **W6-Reserve #4 (Offline-Prüfung adaptiver Abbruchregeln, `03_related_work.md` §6.6) abgeschlossen (`analyze_early_stopping.py`, `tests/test_early_stopping.py` 4/4 bestanden, 5 CSVs + `diagnostics.json` + visuell geprüfte 2×2-Abbildung unter `e2_early_stopping/`, dokumentiert in [10_rq2_prior.md](10_rq2_prior.md), [11_w6_varianten.md](11_w6_varianten.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §4.6/§10/§12; Status: explorativ, ungeprüft):**
  - **Für Adam-SVGD widerlegt (`0/14` Zellen bei `K = 100/500`, `0/20` im `τ`-Sweep `{0,5 %, 1 %, 2 %, 5 %}`):** Auf CONF25 (`N = 16`, `K = 100`, `τ = 1 % / 5 It.`) verbrauchen Netze `76–87 %` der Schritte (`93–97 %` der E2.2T-Wanduhrzeit, `p_TOST ≥ 0,77`), und frühe Aufwärm-Plateaus lösen bei `ray`/`tsp_fill` Fehlabbrüche mit `3,3–3,9×` Fehlerstrafe aus (bestätigt per exakter 5-Schritt-CPU-Kontrolle auf 5 VAL-Formen: `9/10` identisch zum Checkpoint-Raster). Gelernte Priors stoppen nicht früher als naive Starts.
  - **Positiver Kontrast (`TSVEC β = 1`):** Eine kostenlose Monotonie-/Best-so-far-Wache rettet gekoppeltes `TSVEC β = 1` vor der Spätdrift (`0,18–0,38×` Endfehler auf `92–100 %` der Zellen für alle Netze und `tsp_fill` bei `K_med = 67–103` statt `1 000`, `p ≤ 8,3·10⁻⁷`).
- **RQ1-Mechanismus-Audit (`raw @0 > +A25`) & Akquisitionsvergleich (`03_related_work.md` §3.3) über alle `2 550` VAL/CONF25-Missionen abgeschlossen (`analyze_raw_vs_refined_mechanism.py`, `tests/test_raw_vs_refined_mechanism.py` 5/5 bestanden, 4 CSVs + `diagnostics.json` + visuell geprüfte 2×2-Abbildung unter `e1_raw_vs_refined_mechanism/`, dokumentiert in [08_rq1_e1_1.md](08_rq1_e1_1.md) §16 und [99_abschlussbericht.md](99_abschlussbericht.md) §3.3/§10/§12; Status: explorativ, ungeprüft):**
  - **Goodhart-Überoptimierung statt Selbstfaltung:** Die naive Hypothese „Selbstfaltung innerhalb einer Runde“ ist widerlegt (`@0` hat `+0,2` bis `+3,2` Pp. mehr Selbstüberlappung). Stattdessen senkt `+A25` zwar `E_ref_best` auf dem unvollkommenen Belief-Ziel `φ_t` um `49–61 %`, zieht die Bahn aber aus hochunsicheren (`σ`) Regionen heraus in rundenübergreifend bereits besuchte Gebiete: In allen `10/10` `(Panel, Kernel, Netz)`-Paaren (`p ≤ 1,2·10⁻⁷`) tastet `@0` massiv höhere relative Unsicherheit `sd_rel` ab (RBF `dit630` `0,89` vs. `0,67–0,68`, **`+31–34 %`**; AK `dit630` **`1,07–1,10`** über Zufall vs. `0,95–0,98`, **`+15–17 %`**), reduziert rundenübergreifende Wiederbesuche um `−1,9` bis `−4,7` Pp. und erzielt **`+3,3–9,0 %`** (`+0,25` bis `+0,85` Nats/m) höheren gemeinsamen GP-Informationsgewinn (`p ≤ 3,2·10⁻⁴`).
  - **Akquisitionsvergleich (`acquisition.py`):** `debt_ucb` ist bereits der explorationsbreiteste Zielterm (`eff_area 43–66 %`, kleinster `H_sd`), während `phi_ei` (`0,5 %`), `phi_lse` (`28–31 %`) und `phi_mi` (`35–39 %`) noch stärker auf `μ` fokussieren — die Ursache liegt also in der engen Optimierung auf ein statisches `φ_t`, was **W6 V3** und **`gpmi1` (E1.8)** präzise motiviert.
- **Integrität:** Frei auf `C:` **67,37 GiB**; keine gesperrten oder fingerprinteten Dateien berührt, alle Archive unverändert.

## 24.12.2026 17:30 MEZ · Antigravity #98 (wartet auf E2.3 in GPU-Folge) · Plan-P9-Referenzhülle (`R_extended`) & E2.8 Partikelzahl-Sensitivität vorbereitet (CPU)

- **#98 (`E2.6` & `E2.3`) wartet planmäßig** auf den Abschluss von `e2_3_ood_chain` und `e2_3_obs_chain` in `gpu_sequence.ps1` (PID 14692; `e2_3_ref_stress` bei `86/126` um 17:04 Uhr, danach automatisch `e2_3_stress` und `e2_3_obs_chain`; E2.6 ist bereits vollständig ausgewertet und auditiert; keine Zeitmessung aktiv, keine zweite Kette gestartet).
- **Plan-P9-[R2]-Referenzhülle & Schwellen-Sensitivität abgeschlossen (`analyze_reference_hull.py`, `tests/test_reference_hull.py` 4/4 bestanden, 6 CSVs + `diagnostics.json` + visuell geprüfte 2×2-Abbildung unter `e2_reference_hull/`, dokumentiert in [10_rq2_prior.md](10_rq2_prior.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §4.2/§10/§12; Status: explorativ, ungeprüft):**
  - **`dit630` dominiert `R_frozen` selbst bei 3 000 Adam-Schritten:** Obwohl `dit630` nur `4/16` (`25 %`) der Neustarts stellt (`ray` `50 %`, `rw` `25 %`), gewinnt es `61,3 %` (VAL) / `60,0 %` (CONF25) bei `E_arclen` und `85,3 %` / `74,7 %` bei `E_param`.
  - **Globale Best-known-Hülle (`0` unzulässige Unterbietungen, `0` Diskrepanzen bei Neuberechnung aller `thresholds.csv`):** Bei `E_param` unterbietet kein einziger Standardlauf (`≤ 1 000` Schritte) `R_frozen` (`0/75` VAL, `0/75` CONF25); bei `E_arclen` werden `16/75` (`21,3 %`) Zellen je Panel unterboten (`max −48,6 %` VAL, `−74,5 %` CONF25), wobei **6 der 7 tiefsten Unterbietungen auf `organic`-Formen** fallen (`tsp_fill`/`old500` — schließt den Kreis zur `4,05 %` Trainings-Unterrepräsentation von `organic`).
  - **Erklärung der F2b-Sättigung & strikte Invarianz:** Gepaarte Kreuzverhältnisse zweier Verfahren sind strikt referenzinvariant (`max |Δ| = 1,78·10⁻¹⁵`). Unter dem ursprünglichen `8×1000`-Budget (`R_1000`) wäre F2b (`1,5×R*`, `dit630` vs. `ray`) klar signifikant gewesen (`−333,3` Schritte, `p_Holm = 0,00050`); das strengere `16×3000`-Upgrade sättigt `1,5×R*`, während `2,0×R*` unter jeder Referenzdefinition (`R_1000`, `R_frozen`, `R_hull_standard`, `R_hull_all`) auf beiden Panels stabil bleibt (`p_Holm ≤ 0,0043`).
- **Letzter unvorbereiteter §7a-Parameter geschlossen — E2.8 Partikelzahl-Sensitivität & Varianzzerlegung präregistriert, implementiert und getestet (`run_particle_sensitivity.py`, `tests/test_particle_sensitivity.py` 4/4 bestanden inkl. bitidentischer Gleichheit zu `run_prior_quality.generate` bei `M = 256`):**
  - Alle vier Produktivmodelle (`dit630`, `unet630`, `old500`, `selfsup`) auf CPU für `M ∈ {32, 64, 128, 256, 512, 1024}` verifiziert; Single-Model-Resident-Design mit `max/min ≤ 2,0`-Paging-Guard, `--dry_run` für `sweep` (600 Zellen), `variance` (300 Zellen: Flow-Rauschen vs. Partikelziehung) und `timing` (240 Zellen) bestanden (~12–15 min GPU nach `gpu_sequence.ps1`, nicht gestartet; Status: ungeprüft).
- **Integrität:** Frei auf `C:` **67,58 GiB**; keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 17:15 MEZ · Antigravity #36 (wartet auf W8-Achsen/Volltrainings) & E2.6-Timing-Audit (WDDM-VRAM-Paging nachgewiesen, Abbildung & sauberer Re-Timer)

- **#36 (`W8.4` Bericht `07_architecture_study.md` & Ergebnisreview) wartet planmäßig** auf die 14 W8-Achsenläufe (`w8_axis_after_sequence.ps1`, PID 32168) und Volltrainings (#34/#35). `gpu_sequence.ps1` (PID 14692) rechnet aktuell planmäßig `e2_3_ood_chain` (`build_reference.py --exp_id e2_3_ref_stress`, **65/126** Zellen, frei auf C: **67,58 GiB**; keine Zeitmessung aktiv, keine zweite Kette gestartet).
- **Wichtiger Methoden-Fund im E2.6-Timing-Audit (`analyze_e26_audit_and_plot.py`, `tests/test_e26_audit_and_clean_timing.py` 6/6 bestanden, Ausgaben unter `e2_main/steps_val/`):**
  - **E2.6-Qualitätsdaten zu 100 % sauber:** Alle `steps = 16`-Zellen in `e2_6_steps_val` (`450/450` Zeilen, S1+S3) und `e2_6_pools_val` (`150/150` Zeilen) sind **bitidentisch** (`max |Δ| = 0,0`) zu `e2_1_curves_val`. `F-STEP` (`unet630` bestätigt `1,031×`, `dit630` knapp `1,080×`, `old500` verfehlt `1,155×`), `32`-Schritt-Konvergenz (`0,98–1,02×`) und `no saturation below 64` bleiben voll gültig.
  - **`e2_6_time_val` durch Windows-WDDM-VRAM-Paging kontaminiert (`timing_audit.csv`/`json`):** Alle `15/15` `N = 16, K = 0`-Zellen zeigen `max/min = 2,32–28,06×` bei engen Wiederholungs-CVs (`< 2 %`; z. B. `old500` 16 Schritte bis `13,81 s` statt `0,84 s`, 100 Schritte `83,77 s`; `dit630` 16 Schritte bis `9,37 s` statt `0,36 s`), während das Adam-Delta `t(25) − t(0)` sauber bei `+0,06–0,11 s` bleibt. Ursache ist `@lru_cache(maxsize=4)` auf `run_prior_quality.planner(method, steps, device)` (`150` Modellkopien über 5 Schrittzahlen ohne `torch.cuda.empty_cache()`).
  - **Alle vier übrigen kanonischen Zeitläufe (`e2_2t_time_val`, `e6_2_time_val`, `e2_7_time_conf_at`, `e2_7_time_conf_sun`) sind nachweislich zu 100 % sauber (`0` Auffälligkeiten, `max/min ≤ 1,38×`).**
- **Dokumentation, Abbildung & sauberer Re-Timer abgeschlossen:**
  - Verzerrte `e2_6_time_val`-Zeiten in [10_rq2_prior.md](10_rq2_prior.md) korrigiert, 2×2-Abbildung `e2_main/steps_val/fig_e2_6_steps_pools_audit.png` erzeugt und visuell geprüft, E2.6 sauber in [99_abschlussbericht.md](99_abschlussbericht.md) (§4.5, §5 C9, §9, §10, §12) eingepflegt und [reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md) ergänzt.
  - Eigenständiger Single-Model-Re-Timer `thesis_architecture/research_2026_12/time_e26_steps_clean.py` (ohne Änderung gesperrter Dateien; `--dry_run` und CPU-Smoke bestanden; ~5 min GPU nach `gpu_sequence.ps1`) bereitgestellt und in [decisions.md](decisions.md) protokolliert. **Status: ungeprüft (Nichtautor-Review offen).**

## 24.12.2026 16:50 MEZ · Antigravity #35 (wartet auf W8-Volltrainings) & Abschluss RQ3-Archivprüfung C21–C24, C27 (CPU)

- **#35 (`W8.3c` CONF25-Bestätigung & Downstream-Check) wartet planmäßig** auf die W8-Achsen- und Volltrainings (#33/#34). Die GPU-Folge (`gpu_sequence.ps1`, PID 14692) rechnet aktuell planmäßig `e2_3_ood_chain` (`build_reference.py --exp_id e2_3_ref_stress`, ~48/126 um 16:40 Uhr; keine Zeitmessung aktiv, keine zweite Kette gestartet).
- **Direkte RQ3-Archivprüfung der letzten fünf offenen Aussagen C21, C22, C23, C24 und C27 verifiziert, dokumentiert und committet** (`thesis_architecture/research_2026_12/rq3/audit_c21_c27.py`, `tests/test_rq3_c21_c27.py` **4/4 bestanden**, 10 CSVs + `diagnostics.json` + visuell geprüfte 2×2-Abbildung unter `rq3_c21_c27/`; dokumentiert in [05_rq3_reanalysis.md](05_rq3_reanalysis.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §5/§10/§12; **Status: explorativ, ungeprüft**). Damit sind nun **alle 30 prüfbaren RQ3-Aussagen (C1–C30)** direkt nachgerechnet (nur C31 `λ₀` liegt außerhalb des Auftrags).
  - **C21 bestätigt (`n = 8`-Vorbehalt, `7 920` Läufe, `max |Δ| ≤ 1,1·10⁻¹⁶`):** `mmd` (`η² = 0,954`), `kernel_erg` (`0,941`), `fourier_gd` (`0,904`), `svgd` (`0,832`), `sun_stein` (`0,804`) stark init-abhängig; `fourier_gn` (`0,472`), `tsvec` (`0,599`), `sun_sinkhorn` (`0,376`) stabiler (`0–0,11 %` Ausfall).
  - **C22 abgeschwächt (Zensierungsbias):** Historische Erfolgs-Mediane schönten `extreme`-Starts um `150–700` Schritte; korrekt rechtszensiert (`RMIT1000`) beschleunigen informierte Starts alle 9 Löser (`6–8/8` Ziele besser, `p_raw ≤ 0,031` für 8/9 Löser; Holm-Minimum bei `n = 8` über 9 Löser `0,0703`).
  - **C23/C24 präzisiert:** Unter `Sun 600` (`r1`, 24 Dichten) senkt `cfm_svgd` die Ergodizität auf `0,44×` (`p_Holm = 7,2·10⁻⁷`), der rohe Glattheitsanstieg (`1,67×`) verschwindet aber nach `L⁴`-Normierung (`0,97×`, `p_Holm = 0,58`); unter `Adam B-Spline` (`v6cont2`) ist `cfm_adam` auch roh glatter (`0,87×`). Der `W5`-Sweep basiert nur auf `n = 3` Zielen.
  - **C27 präzisiert (Regime-Trennung):** Auf geschlossenen Barrieren erreichen `dit630`/`old500` unter Adam `95–100 %` Zulässigkeit (`narrow_gate`, `diagonal_barrier`; `6–50×` besseres `E_arclen` als `linear_L35`), scheitern aber auf **`u_trap` zu `100 %`** (`0/20`). Im `obstacles_dice6`-Active-Sensing-Archiv (`4 550` Läufe, `0` Kollisionen) schlägt kein Netz `lintsvec`/`linadam` nach Holm im Hellinger-Abstand.
- **Integrität:** Keine Archiv-DBs verändert (`ro_connect`), keine gesperrten/fingerprinteten Dateien berührt.

## 24.12.2026 16:40 MEZ · Antigravity #33 (wartet auf GPU-Folge) & E2.6 (ODE-Schritte / Poolgröße) ausgewertet

- **#33 (`W8.3a` Achsen-Screening) wartet planmäßig** auf `w8_axis_after_sequence.ps1` (PID 32168), das hinter `gpu_sequence.ps1` (PID 14692) steht. `e2_6_steps_chain` endete um `16:04:35` mit **Exit `0`** (`e2_6_time_val` lief `12:47:13–16:04:25` mit **0 s CPU-/GPU-Überlappung**, in [reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md) nachgetragen); seit `16:05:13` läuft planmäßig `e2_3_ood_chain` (`build_reference.py --exp_id e2_3_ref_stress`, PID 42048).
- **E2.6 (ODE-Schritte `4/8/16/32/100` & Poolgröße `N = 1/4/16/64` auf VAL, `e2_main/steps_val/`) in [10_rq2_prior.md](10_rq2_prior.md) dokumentiert (Status: ungeprüft):**
  - **Präregistrierte Familie `F-STEP` (`16` vs. `100` Schritte, `N = 16`, Adam `K = 25`, Grenze `1,10`, Holm über 3):** `unet630` **bestätigt** (`1,031× [1,001; 1,091]`, `p_Holm = 0,00722`, `0,96 s` vs. `5,58 s` = **5,8×** schneller), `dit630` knapp verfehlt (`1,080× [1,019; 1,114]`, `p_Holm = 0,101`, `1,80 s` vs. `8,21 s`), `old500` klar verfehlt (`1,155× [1,049; 1,209]`, `p_Holm = 0,911`, `6,30 s` vs. `83,78 s`).
  - **4 und 8 Schritte brechen ein** (`2,32–3,47×` bzw. `1,51–1,76×` gegen `100` Schritte); **32 Schritte schließen die Lücke vollständig** (`0,980–1,019×` bei `K = 25`).
  - **Pool-Sättigungsregel:** `no saturation below 64` sowohl roh (`K = 0`) als auch bei `K = 25` (`N = 16` liegt bei `E_arclen, K = 25` noch `1,074–1,190×` über `N = 64`; bei `E_param` nur noch `1,024–1,029×` für `unet630`/`dit630`).

## 24.12.2026 10:55 MEZ · Antigravity #98 (wartet auf GPU-Folge) & zwei unabhängige Nichtautor-Reviews (`w8_planner.py`/`frozen_conf25` und E2.0b R*-Drift)

- **#98 (E2.6 & E2.3) läuft planmäßig automatisch in `gpu_sequence.ps1` (PID 14692):** `e2_6_steps_val` (`1 125/1 125`, Exit `0`) ist fertig, `e2_6_pools_val` steht um 10:53 Uhr bei `730/1 125` (~100 min Restzeit, Ende ~12:33 MEZ), gefolgt von `e2_6_time_val` (~45 min, Abschluss `e2_6_steps_chain` ~13:20 MEZ) sowie automatisch `e2_3_6_chain.ps1 -Stage ood` (~5 h) und `-Stage obs` (~5 h, Abschluss ~23:30 MEZ). Keine zweite Kette gestartet, keine CPU-Konkurrenz während Zeitmessungen erzeugt.
- **Unabhängiges Nichtautor-Review zu W8-Downstream (`w8_planner.py`), `w8/frozen_conf25/` und `w8_axis_after_sequence.ps1` abgeschlossen** ([reviews/w8_downstream_and_frozen_review_r1.md](reviews/w8_downstream_and_frozen_review_r1.md), Antigravity als Nichtautor von Commits `f0f5a5b26`/`5a1c88e21`):
  - **Blockierender Befund `B1` in `w8_planner.py` entdeckt und behoben:** Die drei dichten Condition-Encoder (`CE2` spectral, `CE3` hybrid, `CE4` patch) stürzten in `W8Planner.plan(parts, ...)` mit `RuntimeError: shape '[-1, 64, 64]' is invalid for input of size 2048` ab, weil `variants.pack(parts, phi)` fehlte. `W8Planner` setzt nun `wants_density`, packt `phi` über `variants.pack` (oder verlangt `phi` klar per `ValueError`) und meldet für direkte 1-Schritt-Formulierungen (`GF3`/`GF4`/`GF5`, `m1`) `steps = 1`. `w8_planner.py` liegt außerhalb von `w8/` und berührt keinen laufenden Fingerprint; `tests/test_w8_planner.py` **9/9 bestanden** (inkl. 6 neuer Tests für `CE2–CE4` und `GF3–GF5`).
  - **`w8/frozen_conf25/` (75 Zeilen) & `w8_axis_after_sequence.ps1` freigegeben:** `w8_confirm.load_frozen` besteht ohne Fehler, alle drei Checkpoint-Hashes stimmen bitgleich mit `e2_5_curves_conf` überein (`dit630 Q200 = 0,0985`, `old500 = 0,0955`, `selfsup = 0,1359`; `sampler_max_diff ≤ 3,4e-4`).
- **Unabhängiges Nichtautor-Review zu E2.0b R*-Drift (`reference_drift.py` und `runs/e2_0b_drift6000_val/`) abgeschlossen und freigegeben** ([reviews/e2_0b_drift_review_r1.md](reviews/e2_0b_drift_review_r1.md), Antigravity als Nichtautor von Commit `08a21d76b`): Alle 30 Minima aus `reference.csv` (`240/240` zulässig, `240/240` gepaarte Neustarts `0..7`), alle 30 Driftzeilen und `drift_summary.csv` mit `max |Δ| = 0,0` unabhängig reproduziert (`E_param +5,62 %`, `E_arclen +16,06 %`; nach 5 Formmitteln `+6,94 %` / `+12,99 %`; auf identischen 8 Neustarts `8×6000` vs. `8×3000` verbessern **15/15** Paare bei beiden Metriken, `+9,38 %` / `+16,65 %`); `tests/test_reference_drift.py` **10/10 bestanden**.
- **Speicher & Integrität:** Frei auf `C:` **68,16 GiB**. Alle offenen Nichtautor-Reviews (#120, #122, #123, #125–#131) stammen von Antigravity und warten auf Codex (ab 27.12. 02:43) oder Claude Code.

## 24.12.2026 10:47 MEZ · Antigravity #117 Teil 2a (Zwischenprüfung GPU-Folge) & Lehrerdaten/`organic`-Ursache/C18/C30 (CPU)

- **#117 (`gpu_sequence.ps1` Nichtautor-Review, Teil 2a) ohne Befund bestanden; Teil 2b bleibt bis Abschluss aller Stufen offen** ([reviews/gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md)): `e1_6_conf_chain` endete `03:32:30` (Exit `0`), `e1_6_followup` `03:35:05`, `e6_2_time_val` lief `03:37:58–04:10:40` (**0 s CPU-/GPU-Überlappung**, `m4` bestätigt), `w6_v2` endete `05:21:40` (Exit `0`), `probe` (`N = 64, 100` Schritte) lief `05:24:06–05:24:57` mit `3/3` Zellen (`m1`), Peak-VRAM `3 124 MiB` im Log (`n1`) und sauber gelöschter `.request` (`m2`); `e2_6_steps_val` endete `07:41:29` (Exit `0`), aktuell läuft `e2_6_pools_val` (~700/1 125; `e2_6_time_val` startet erst gegen ~12:15 MEZ — keine CPU-Konkurrenz während Zeitmessungen erzeugt); `w8_axis_after_sequence.ps1` (PID 32168) wartet unverändert.
- **Lehrerdaten-Audit (`ergodic_dataset_lm_nxi25.db` 7 032 Zeilen / `ergodic_dataset_775.db` 775 Zeilen), `organic`-Ursachenanalyse sowie direkte RQ3-Archivprüfungen für C18 (`3 600` Läufe) und C30 (`8 400` 3D-Läufe) per Read-only-CPU-Auswertung abgeschlossen** (`thesis_architecture/research_2026_12/analyze_teachers_c18_c30.py`, `7/7` Unit-Tests in `tests/test_teachers_c18_c30.py` bestanden; 8 CSVs + `diagnostics.json` + 2 visuell geprüfte 2×2-Abbildungen unter `teachers_c18_c30/`, dokumentiert in [10_rq2_prior.md](10_rq2_prior.md), [05_rq3_reanalysis.md](05_rq3_reanalysis.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §5/§9/§10/§12). **Status: explorativ, ungeprüft.**
  - **`organic`-Ursache geklärt:** In `ergodic_dataset_lm_nxi25.db` (`train`, 3 408 Wahrheitszeilen) entfallen nur **`4,05 %` (138)** auf `organic` gegenüber `51,32 %` `glyph`, `22,36 %` `gmm` und `22,27 %` `ana_poly` (bei `16,0–16,7 %` Eval-Anteil). Weder die Lehrerqualität (`E_arclen = 0,901`, `100 %` zulässig) noch der Hellinger-Abstand zum Training (`0,311` auf CONF25) sind schlechter → die `organic`-Schwäche von `dit630` gegen `tsp_fill` (CONF25 `2,46–3,30×`) ist ein klares **Trainingsdaten-Ungleichgewicht**.
  - **Lehrer-Benchmark (Startpunkte ungepaart, `0/72` Treffer, §3a.7):** `lm_teacher` erreicht `E_param = 0,050` (`2,18 × R*`), aber bei `E_arclen` `0,723–0,759` (`13,3–14,7 × R*`) — rohes `dit630 S1 (N = 16)` (`0,686`) trifft bereits die `E_arclen`-Decke seines eigenen Lehrers, weil dieser `E_param` optimierte; `dit630+A25/A100` (`0,247 / 0,138`) übertreffen den Lehrer um 3–5×. `ergodic_775` (Sun, `old500`-Basis) ist 7× rauer (`jerk_param = 27 426`) und nur `83,3 %` (`train`, `gmm 53,9 %`) zulässig.
  - **RQ3 C18 von „nicht direkt prüfbar“ auf „abgeschwächt (Längen-, Metrik- & Zeitartefakt)“ (`sweep.db`, 3 600 Läufe, `max |ΔRMSE| = 7,44·10⁻⁶`, `max |ΔE| = 3,63·10⁻⁵`):** Bei gleicher Planungszeit fährt `lintsvec` auf `24/24` Dichten `+7,6` bis `+11,5 m` länger (`32,9–33,4` vs. `24,3–25,5 m`); auf gleicher Länge schlagen `unet630@0` (`−1,95`, `p_Holm = 2,0·10⁻⁵`) und `dit630@0` (`−1,47`, `p_Holm = 9,7·10⁻⁴`) `lintsvec@500`. Bei `belief_rmse`/Hellinger liegt `lintsvec` zeitgleich nirgends vorn (`selfsup@0` schlägt es in allen 3 Maßen; mit moderner V2-Zeit `0,95 s` schlägt `dit630@0` `linadam@100`, `p_Holm = 1,7·10⁻⁴`, und liegt bei `belief_rmse` vor zeitgleichem `lintsvec`, `p = 0,021`).
  - **RQ3 C30 bestätigt mit Präzisierung (`flat3d` & `flat3d_dice6`, 8 400 Läufe, `max |ΔRMSE| = 1,18·10⁻⁵`):** Kein 3D-Netz schlägt `lintsvec` oder `tsp_fill` nach Holm bei `E_truth` oder decodiertem Hellinger (`tsp_fill` Rang 1 im AK-Hellinger); bei rohem `belief_rmse` schlagen `dit630`/`dits_old` `lintsvec` (`flat3d` AK/RBF auf längerer Bahn; `flat3d_dice6` AK `p_Holm = 0,0067` auf `−0,82 m` kürzerer Bahn).
- **Speicher & Integrität:** Keine Archiv-DBs verändert (`git status` auf `transfer/` sauber), keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 10:25 MEZ · Antigravity #106 (geparkt auf GPU-Folge) & Plan-Nachprüfungen P10, RQ2.3, P12, E3.11/P7 (CPU)

- **#106 (E1.8 `gpmi`-Baseline) wartet planmäßig in `gpu_sequence.ps1` (PID 14692):** Aktuell läuft E2.6 (`e2_6_pools_val` bei `630/1 125` um 10:20 MEZ, `e2_6_time_val` startet erst gegen ~12:00 MEZ — keine CPU-Konkurrenz während Zeitmessungen erzeugt); dahinter folgen automatisch E2.3 (`ood`, `obs`), E1.4, E1.5, W6 V3, **E1.8** und `w8_axis_after_sequence.ps1` (PID 32168). Alle offenen Nichtautor-Reviews (#120, #122, #123, #125–#129 sowie das neue Review dieser Plan-Nachprüfungen) stammen von Antigravity und warten auf Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung).
- **Vier offene Plan-Nachprüfungen (`02_research_plan.md` P10, RQ2.3, P12, E3.11 & P7) per Read-only-CPU-Auswertung abgeschlossen** (`thesis_architecture/research_2026_12/analyze_plan_gaps.py`, `7/7` Unit-Tests in `tests/test_plan_gaps.py` bestanden; 9 CSVs + 2 visuell geprüfte 2×2-Abbildungen unter `plan_gaps_audit/`, dokumentiert in [10_rq2_prior.md](10_rq2_prior.md), [08_rq1_e1_1.md](08_rq1_e1_1.md) §15, [05_rq3_reanalysis.md](05_rq3_reanalysis.md), [07_architecture_study.md](07_architecture_study.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §4.3/§4.4/§5/§10/§12). **Status: explorativ, ungeprüft.**
  - **Plan P10 (Zeitinterpolation & Mehr-Löser-Laufzeit, `5 760` E2.2T- + `2 160` E6.2T-Messungen):** Proportionale Zeitverteilung scheitert massiv (`30/144` Zellen ≤ 15 %, bis 88 % Fehler); lineare `0→500`-Interpolation besteht auf `89/96` Zellen (100 % der Netze), scheitert aber auf `7/96` Zellen bis `−20,3 %` (`adam tsp_fill K=100`, `sun N=1 K=25`) → gemessene Punkte bleiben maßgeblich. Unter langsamem **Sun FM-Stein** (`17,1–17,5 s` für 500 Schritte) amortisiert sich `dit630` (`0,36 s`) voll: `dit630@25` (`1,20 s`) schlägt `ray@100` (`3,38 s`, `E_arclen 0,28`, 10/10) und `tsp_fill@100` (`3,70 s`, `E_arclen 0,56`, 10/10); `dit630@100` (`3,95 s`) schlägt `tsp_fill@500` (`17,14 s`, `E_arclen 0,55`, 8/10).
  - **Plan RQ2.3 (Äquivalenzanteil `|log(E_Netz/E_Basis)| < log 1,1`, CONF25 `N = 16`, `E_arclen`):** Gegen `ray` gewinnt `dit630` bei Adam 25–100 auf `100 %` (`25/25`, `0 %` äquivalent; Adam 1 000 `92 %` / `8 %`); gegen `tsp_fill` auf `60–64 %` (`16–20 %` äquivalent, `20 %` schlechter; Adam 1 000 `36 %` / `24 %` / `40 %`; Sun 600 `72 %` > 10 % besser).
  - **Plan P12 (physikalische Geschwindigkeit `v = 1` & Randkontakte):** Pfadverlängerung (`L³ ≈ 1,41–1,64×`) erklärt über die Hälfte des `2,0–2,3×`-Anstiegs von `jerk_constant` (`T = 1`), aber ein echter physikalischer Rauheitsanstieg bleibt bestehen: **Adam 25** physikalisch neutral (`jerk_phys 0,97`, `acc_phys 0,98–0,99`), volle Verfeinerung (`Adam 1 000`, `TSVEC 1 000`, `Sun 600`) hebt `jerk_phys` auf **`1,20–1,40×`** (`acc_phys 1,10–1,17×`, `curv95 1,48–1,88×`; nur Sun hebt zusätzlich `jerk_param` auf `1,81–1,95×`). Adam und TSVEC erreichen `100 %` Zulässigkeit (`0,00` Randkontakte vs. `94,7–98,7 %` S1 und `96,0–98,7 %` Sun 600); gekoppeltes `TSVEC β = 100` (`N = 16`) verdreifacht `curv95` der Netze (`101–118`).
  - **Plan E3.11 (C19/C20 auf `3 300` sauberen E1.1/E1.6-Missionen / `43 589` Runden) & P7 (negative GP-Masse):** `71–77 %` aller Netzrunden sind diffus (`G0`, `area ≥ 50 %`), aber gerade dort schlägt `dit630@0` `dit630+A25` auf allen 4 `(Panel, Kernel)`-Zellen (`p ≤ 0,0067`), während in späten AK-Runden (`r = 7–11`) sowohl `dit630@0` als auch `dit630+A25` `lin+A100` auf VAL und CONF25 schlagen (`p ≤ 0,016`). Fester RBF schneidet `8,6–13,9 %` negative GP-Masse ab (Gipfel `12,9 %` in Runde 3), AK halbiert dies auf `4,7–6,2 %` (`3,2–4,2 %` in Runde 11).
  - **W8-Abgleich (`07_architecture_study.md`):** Die Tabelle „Welche Alternativen bleiben außerhalb des Trainings?“ wurde um die fünf verifizierten 2025/2026-Quellen aus `03_related_work.md` §6.7 (`SearchDiffusion`, `SafeFlowMatcher`, `AegisFlow`, `WarmPrior`, `Ergodic Generative Flows`) ergänzt.
- **Speicher & Integrität:** Frei auf `C:` **68,18 GiB**. Keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 08:47 MEZ · Antigravity #128 (geparkt für Nichtautor) & Vorbereitung E1.7 + RQ1-Sensitivitäten S1–S4, S6–S8 (CPU)

- **#128 (Nichtautor-Review Seed-Stabilität & RQ2/W6-Abbildungen, Commit `b79ff78e2`) nicht selbst geprüft und geparkt:** Antigravity ist Autor von `b79ff78e2`; die offenen Nichtautor-Reviews (#120, #122, #123, #125, #126, #127, #128 sowie neu das Implementierungsreview zu E1.7/S1–S8) bleiben für Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung) offen.
- **E1.7 (126 Stressformen OOD) und RQ1-Sensitivitäten S1–S4, S6–S8 präregistriert, implementiert und auf CPU getestet** ([decisions.md](decisions.md) 24.12. 08:45; **Status: vorbereitet, wartet auf unabhängiges Implementierungsreview — kein GPU-Lauf gestartet**):
  - **Nicht-invasiver Wrapper (`thesis_architecture/research_2026_12/run_blind_sensitivities.py`):** erweitert `run_blind_missions.py`, `as_reference.py` und `analyze_e1.py` ohne Änderung gesperrter/fingerprinteter Dateien um `--shape_set stress` (126 deterministische Stressformen über 7 Familien × 18 Formen inkl. `truth_sha256`), `--lengthscale` für S2 (Live-Override in `variant_runner.build_belief` für Missionen und `H_ref` inkl. AK-Guard) sowie `--start_mode truth` für S6 (wahrheitsbedingter Start über den getrennten `start`-Strom, gepaart über alle Verfahren).
  - **Auswertung & Kette (`analyze_e1_sensitivities.py`, `runs/logs/e1_sens_chain.ps1`):** `e17` (Gesamttabelle, 7-Familien-Aufschlüsselung, `F1_ood`/`F1_raw_ood`/`E1e_ood` mit Form-Wilcoxon + 7-Familien-Cluster-Bootstrap + exaktem 7-Familien-Sign-Flip, OOD-Fehlerfälle, Abbildung), `sens` (gepaarte Verschiebung gegen `e1_1_main_val` mit `A/greek_upper_0`-Merge auf `RMDT90` und `H(60)`, Stabilität der 4 RQ1-Kernaussagen, Abbildung) sowie gestufte Kette (`-Stage e17|s1|s2|s3|s4|s6|s7|s8`, `gpu_queue`, 20-GiB-Guard).
  - **Tests & Trockenläufe:** `tests/test_e1_sensitivities.py` **7/7 bestanden** (63,9 s CPU; prüft u. a. Live-S2-Längenskala + Replay-Gleichheit `< 1e-6`, S6-Rauschidentität über Planer, S1-`κ`-Skalierung, E1.7-End-to-End-Smoke, Duplikat-Merge), alle 8 Stufen `-DryRun` sowie `missions --dry_run` (`2 016`, `600`, `1 200` Missionen) bestanden.
- **Laufender Betrieb & Speicher:** `gpu_sequence.ps1` (PID 14692) rechnet planmäßig `e2_6_pools_val` (`315/1 125` um 08:45 Uhr; `e2_6_time_val` startet erst nach Abschluss von `e2_6_pools_val` gegen ~11:15 MEZ — keine CPU-Konkurrenz während Zeitmessungen erzeugt). Frei auf C: **68,62 GiB**. Keine gesperrten oder fingerprinteten Dateien verändert.

## 24.12.2026 08:35 MEZ · Antigravity #127 (geparkt für Nichtautor) & Abschnitt 7a: Seed-Stabilität/Varianzzerlegung + fehlende RQ2/W6-Abbildungen (CPU)

- **#127 (`E1.2r` Nichtautor-Review Archiv-Replay, Commit `5eb3288d6`) nicht selbst geprüft und geparkt:** Antigravity ist Autor von `5eb3288d6`; das Review (ebenso #120, #122, #123, #125, #126 und neu das Review dieser Auswertung) bleibt offen für Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung).
- **Abschnitt 7a · Seed-/Start-Stabilität, unbalancierte Varianzzerlegung (ICC) sowie fehlende RQ2- und W6-Syntheseabbildungen abgeschlossen** (`thesis_architecture/research_2026_12/analyze_seed_stability_and_rq2_figures.py`, `6/6` Unit-Tests in `tests/test_seed_stability_and_rq2_figures.py` bestanden; 7 CSVs + 4 visuell geprüfte Abbildungen unter `section7a_seed_rq2_figures/`, eingebunden in [10_rq2_prior.md](10_rq2_prior.md), [08_rq1_e1_1.md](08_rq1_e1_1.md) §13.5, [11_w6_varianten.md](11_w6_varianten.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §4.2/§9/§10/§12). **Status: ungeprüft.**
  - **Varianzzerlegung (Form vs. Seed/Start, unbalancierte Einweg-ANOVA):** `H(60)` in RQ1 ist zu **>90 % formbestimmt** (`ICC = 0,921` VAL / `0,900` CONF25; maximaler SE-Gewinn selbst bei unendlich vielen Seeds nur `1,4–1,8 %`), ebenso die gepaarten RQ2-Kernkontraste (`dit630 / tsp_fill` A25/A100 CONF25 `ICC = 0,79`, SE-Gewinn `4,2 %`; `dit630 / ray` `ICC = 0,57–0,64`, `8,2–10,6 %`). Bei gepaartem RQ1-`ΔRMDT90` dominiert dagegen die Seed-Varianz (S5 über 5 Seeds: Einzelarme `ICC = 0,58`, Differenz `dit630+A25 − lawn` nur **`ICC = 0,132`**, `σ_b = 4,45` vs. `σ_w = 11,44`).
  - **Einzel-Seed-, LOSO- und S5-`C(5,3)=10`-Stabilität:** Alle zehn 3-aus-5-Teilmengen von S5 spannen `−3,33` bis `+0,33` um `−1,20` (`1/10` unbereinigt `p < 0,05`), was die Schwankung grenzwertiger AK-Kontraste erklärt; sämtliche bestätigten starken RQ1- und RQ2-Effekte (`ak dit630+A25 vs igreedy`, alle 4 `F1-raw`, `F2a old500`, `dit630 / ray`, alle 3 `F2c`-Ruckanstiege) erreichen dagegen **`3/3` Einzel-Seed- und `3/3` LOSO-Übereinstimmung** (`RMDT90`-Rangkorrelation `ρ = 0,94–0,95` auf AK).
  - **Fehlende RQ2- & W6-Abbildungen geschlossen:** `fig_rq2_anytime_and_time.png` (2×2: VAL/CONF25 Anytime-Kurven, CONF25-`E_param`-Metrikkonflikt, E2.2T-Laufzeit-Pareto), `fig_rq2_smoothness_pareto.png` (1×2: `E_arclen/R*` vs. Ruck über `K = 0..1 000` für Adam, Sun und TSVEC β=100/ungekoppelt), `fig_w6_v1_v2_summary.png` (E6.2T-V2-Speedup + 15 CONF25-V1/V2-Urteile) und `fig_seed_stability_variance.png`.
- **Laufender Betrieb:** `gpu_sequence.ps1` (PID 14692) rechnet planmäßig `e2_6_pools_val` (~250/1 125; `e2_6_time_val` startet erst gegen ~11:15 MEZ — keine CPU-Konkurrenz während Zeitmessungen erzeugt). Keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 08:22 MEZ · Antigravity #126 (geparkt für Nichtautor) & Plan E1.2: Read-only Archiv-Replay der Belief-Metriken (127 550 Runden, CPU)

- **#126 (Nichtautor-Review Alternative Erklärungen, Commit `cccdf427b`) nicht selbst geprüft und geparkt:** Antigravity ist Autor von `cccdf427b`; das Review (ebenso #120, #122, #123, #125 und neu E1.2) bleibt offen für Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung).
- **Plan E1.2 · Read-only Archiv-Replay der Belief-Metriken abgeschlossen** (`thesis_architecture/research_2026_12/replay_archive_beliefs.py`, `4/4` Unit-Tests in `tests/test_replay_archive_beliefs.py` bestanden; 7 CSVs + `e1_2_summary.json` + 2 Abbildungen unter `e1_2_archive_replay/`, dokumentiert in [08_rq1_e1_1.md](08_rq1_e1_1.md) §14 und [99_abschlussbericht.md](99_abschlussbericht.md) §3.5/§9/§10/§12). **Status: ungeprüft.**
  - **Umfang & Integrität:** Alle **9 kanonischen Active-Sensing-Archivdatenbanken** (`25 510` Läufe, **`127 550` Runden**: `val2d_L61`, `val2d_budget5`, `screen_s13/s14/s15`, `stress_active` mit 126 OOD-Formen/7 Familien, `obstacles_dice6`, `flat3d`, `flat3d_dice6`) streng read-only über `ro_db.ro_connect` decodiert (`0` fehlende Blobs, `max |ΔRMSE| = 1,91·10⁻⁵` gegen gespeichertes `belief_rmse`, Archive unverändert).
  - **Qualitativer Abgleich über alle 11 Datensätze (E1.1, E1.6 + 9 Archive):** `uncertainty_proxy` korreliert überall positiv mit Hellinger (`ρ = +0,20` bis `+0,92`), `KL(p_t ‖ p_{t−1})` nirgends positiv (`ρ = −0,67` bis `0,00`), und `E_truth` bleibt von `H` entkoppelt (`ρ = −0,11` bis `+0,53`; `gpgoal` am Ende der Hellinger-Rangfolge in 2D, Hindernissen und 3D).
  - **Erklärung der quantitativen Archiv-Abweichungen bei `D = 20`:** Die im `L = 6,1`-Archiv höheren Hellinger-Werte (`+0,018` bis `+0,076` vs. E1.1) beruhen auf dem Runden-Nachlauf der Regel „letzte abgeschlossene Runde ≤ D“ (`lag_D ≈ 2–5`) und der `thin(64)`-Messdichte-Verzerrung (`8,4–10,8 obs/m` bei `L = 6,1` vs. `16,1–16,3` bei `L = 4,0` und `30,5` bei `tsp` in `stress_active` gegenüber exakt `12,80 obs/m` unter P5).
- **Laufender Betrieb:** `gpu_sequence.ps1` (PID 14692) rechnet planmäßig `e2_6_pools_val` (~190/1 125; `e2_6_time_val` startet erst gegen ~11:15 MEZ — keine CPU-Konkurrenz während Zeitmessungen erzeugt). Keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 08:08 MEZ · Antigravity #125 (geparkt für Nichtautor) & Abschnitt 7a: Prüfung alternativer Erklärungen abgeschlossen (CPU)

- **#125 (`#124r` Nichtautor-Review Nicht-Fourier-Metrikprüfung & 25-Formen-Panels, Commit `10745e57f`) nicht selbst geprüft und geparkt:** Antigravity ist Autor von `10745e57f`; das Review (ebenso #120, #122, #123 und neu das Review dieser Audit-Auswertung) bleibt offen für Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung).
- **Abschnitt 7a · Systematische Prüfung alternativer Erklärungen für RQ1 und RQ2 abgeschlossen** (`thesis_architecture/research_2026_12/analyze_alternative_explanations.py`, 7/7 Unit-Tests in `tests/test_alternative_explanations.py` bestanden; 8 CSVs + 2×2-Abbildung unter `section7a_alt_explanations/`, dokumentiert in [10_rq2_prior.md](10_rq2_prior.md), [08_rq1_e1_1.md](08_rq1_e1_1.md) §13.4 und [99_abschlussbericht.md](99_abschlussbericht.md) §9–§12). **Status: ungeprüft.**
  - **RQ2 Pool-Vielfalt & Selektionsbeitrag (`16 800` gespeicherte S1-Kandidaten, `max_rel_err = 0,0` gegen `curves.csv`):** Gegen `tsp_fill` beruht der `N = 16`-Vorteil von `dit630` bei 0–100 Adam-Schritten auf **15-facher Pool-Vielfalt + Best-of-16-Selektion** (Selektions-Delta `0,672` VAL / `0,681` CONF25 auf `49/49` Dichten, `p ≤ 1,2·10⁻⁷`; bei `N = 1` ohne Pool-Selektion liegen `dit630` und `tsp_fill` auf CONF25 bei `0,98–1,02`, alle `p ≥ 0,41`). Gegen `ray` wirkt Best-of-16 dagegen zugunsten von `ray` (`1,15–1,22`), und `dit630` schlägt `ray` schon bei `N = 1` auf `49/49` Dichten (`0,04–0,52×`, `p ≤ 1,2·10⁻⁷`).
  - **RQ2 Pfadlänge & S0→S1:** Gegen `ray` sind `dit630`-Bahnen 15–40 % kürzer; auf `organic` verliert `dit630` trotz längerer Bahnen (`1,07–1,11×`) gegen `tsp_fill`. S0→S1 kostet bei `dit630` `+10–17 %` `E_arclen` (trotz `0,000` Startfehler) und bei `selfsup` `1,65–1,95×` (steigt bei fernen Starts auf `1,94–2,27×`, `p ≤ 0,027`).
  - **RQ1 Startposition, P5-Sensor & Wiederbesuchs-Mediation (`3 300` VAL/CONF25-Missionen):** `0/24` Startpositions-Tests `p < 0,05` (alle Kernaussagen bei nahen und fernen Starts richtungsgleich); exakt `12,80` Messungen/m bei jedem Verfahren; `raw > +A25` bleibt auch bei gleicher Rundenlänge bestehen (RBF `ΔL̄ ≈ 0`, AK längengematchte Hälfte `−6,3 bis −8,7`, OLS-Achsenabschnitt `−9,6 bis −10,6`), begleitet von `−2,1` bis `−5,3` Prozentpunkten weniger `r = 0,04`-Wiederbesuchen (`p ≤ 1,8·10⁻⁵`).
- **Laufender Betrieb:** `gpu_sequence.ps1` (PID 14692) rechnet `e2_6_pools_val` (~75/1 125; `e2_6_time_val` erst deutlich später — keine CPU-Konkurrenz während Zeitmessungen erzeugt). Keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 07:50 MEZ · Antigravity #123 (geparkt für Nichtautor) & #124 abgeschlossen (Nicht-Fourier-Metrikprüfung & 25-Formen-Panels, CPU)

- **#123 (Nichtautor-Review RQ3-Nachtrag `811839383`) nicht selbst geprüft und geparkt:** Antigravity ist Autor von `811839383`; das Review (ebenso #120, #122 und neu #124r) bleibt offen für Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung).
- **#124 abgeschlossen (Read-only-CPU-Auswertung, 6/6 Unit-Tests in `tests/test_nonfourier_and_panels.py` bestanden; Ausgaben unter `section7a_nonfourier_panels/`, dokumentiert in [10_rq2_prior.md](10_rq2_prior.md), [08_rq1_e1_1.md](08_rq1_e1_1.md) §13.3 und [99_abschlussbericht.md](99_abschlussbericht.md) §9–§12). Status: ungeprüft.**
  - **Nicht-Fourier-Metrikprüfung (Sinkhorn W2² 32×32 & RBF-MMD 64×64 über `5 250` gespeicherte VAL/CONF25-Gewinnerbahnen):**
    - `E_arclen` korreliert über alle fünf Regime hinweg extrem eng mit beiden Nicht-Fourier-Maßen (form-interner Spearman-Median `ρ = 0,979–0,983` für Sinkhorn, `0,973–0,979` für MMD; auch nach 1 000 Adam-Schritten noch `0,787–0,856`). **`E_param` bricht dagegen nach 1 000 Adam-Schritten auf `ρ = 0,220–0,277` ein** — ein starkes empirisches Argument für `E_arclen` bei konstanter Fahrgeschwindigkeit.
    - Alle RQ2-Prior-Schlussfolgerungen bleiben unter Sinkhorn und MMD unverändert (**59/59 = 100 %** Richtungsübereinstimmung auf allen `E_arclen`-Kontrasten mit `p_raw < 0,05`; `75/80` bzw. `74/80` über alle 80 Kontraste).
  - **Vollständige 25-Formen-Panels & Mean/Median/Max-CSVs (Auftrag §2):** 5×5-Panels im `CLAUDE.md`-Stil für alle 25 VAL- und 25 CONF25-Formen für RQ2 (`dit630@0` vs. `dit630+A100`) und RQ1 (AK, `D ≤ 60`, `dit630@0` vs. `igreedy`) sowie `table_panel25_rq2_stats.csv` und `table_panel25_rq1_stats.csv`.
- **Laufender Betrieb:** `gpu_sequence.ps1` (PID 14692) hat `e2_6_steps_val` (1 125/1 125) beendet und rechnet `e2_6_pools_val` (`e2_6_time_val` erst gegen ~09:20 MEZ — keine CPU-Konkurrenz während Zeitmessungen erzeugt). Keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 07:30 MEZ · Antigravity #122 (geparkt für Nichtautor; unabhängiger W1-Literatur-Gegencheck & W2-Cleanup-Review abgeschlossen)

- **#122 (`#121r` Ergebnisreview Formfamilien/RQ1-Fehlerfälle) nicht selbst geprüft und geparkt:** Antigravity ist Autor von Commit `21ef25eed`; das Nichtautor-Review (ebenso #120 und #123) bleibt offen für Codex (ab 27.12. 02:43) oder Claude Code (nach OAuth-Erneuerung).
- **W1d · Unabhängiger Literatur-Gegencheck (`03_related_work.md`) abgeschlossen und freigegeben** ([reviews/related_work_crosscheck_r1.md](reviews/related_work_crosscheck_r1.md), Antigravity als Nichtautor von W1a–W1c):
  - Keine erfundenen Quellen; die Neuheitslücke (amortisierter B-Spline-Flow-Prior für ergodische Abdeckung + Stein-Verfeinerung + belief-getriebene Neuplanung) bleibt auch im unabhängigen 2025/2026-Web-Gegencheck bestehen.
  - **5 verifizierte 2025/2026-Arbeiten ergänzt (§6.7):** `SearchDiffusion` (arXiv:2611.24375, nächster Nachbar zu V3-Belief-Guidance), `SafeFlowMatcher` (ICLR 2026, arXiv:2509.24243) und `AegisFlow` (arXiv:2610.39825, nicht-kurzsichtige Sicherheits-Guidance für Flow Matching), `WarmPrior` (arXiv:2605.13959, zeitliche Flow-Priors über Runden) sowie `Ergodic Generative Flows` (ICML 2025, arXiv:2505.03561, begriffliche Abgrenzung).
  - **10/11 `?`-Zellen** in der Positionierungstabelle (§6.4) gegen Primärquellen geklärt; Abgleich auf den Projektstand 24.12. und Hinweis auf die noch offene sample-basierte Nicht-Fourier-Metrikprüfung (§1.2) ergänzt; [99_abschlussbericht.md](99_abschlussbericht.md) §7/§10 aktualisiert.
- **W2r · Unabhängiges Review der Aufräum- und Test-Diffs (`b9e61336e`, `5f5e20ef5`) abgeschlossen und freigegeben** ([reviews/w2_cleanup_review_r1.md](reviews/w2_cleanup_review_r1.md), Antigravity als Nichtautor von W2a/W2b):
  - Keine Solver-/Modellnumerik berührt; alle 17 Archiv-Umzüge per `git mv` mit erhaltener Historie und 0 aktiven Referenzen; Lock-Datei aus dem Index ohne lokale Löschung; `ergodic_dataset_775.db` im Rollback-Journal-Modus (`mode=ro` ohne WAL-Beifang).
  - Alle 13 historischen + 15 neuen `research_2026_12/`-Einstiegspunkte gegen `--help` geprüft (`thesis_architecture/README_entry_points.md` um den Stand 24.12. ergänzt); `test_run_all_tests.py` (7/7), `test_svgd_convergence.py` (1/1, Verzeichnisse in `results/` unverändert 170), `test_policy.py` (11/11) und `test_solver_unroll.py` (12/12) bestanden.
- **Laufender Betrieb:** `gpu_sequence.ps1` (PID 14692) rechnet planmäßig E2.6 (`e2_6_steps_val` > 1 000/1 125; `e2_6_time_val` erst ab ~09:30 MEZ — keine CPU-Konkurrenz während Zeitmessungen erzeugt). Keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 07:22 MEZ · Antigravity #99 (geparkt auf GPU-Folge; Tagesbericht 24.12. & offene RQ3-Archivprüfungen C2/C11–C13/C29)

- **#99 (E1.4/E1.5) wartet planmäßig in `gpu_sequence.ps1` (PID 14692):** E1.4 (1 650 Missionen) und E1.5 (`dice6`, 1 200 Missionen) starten automatisch nach E2.6 und E2.3 (Start E1.4 voraussichtlich heute Abend ~21:00, Ende E1.5 voraussichtlich 26.12. früh). Aktuell läuft E2.6 (`e2_6_steps_val` bei ~935/1 125; `e2_6_time_val` erst gegen ~09:40 MEZ). Keine zweite Kette gestartet.
- **Tagesbericht Tag 6 ([24.12.2026](tagesberichte/2026-12-24.md)) erstellt** (deckt 23.12. 07:00 bis 24.12. 07:15 MEZ ab, inkl. Hinweis auf Codex-Limit bis 27.12. 02:43 und Claude-Code-OAuth-Fehler um 07:10 Uhr).
- **Alle bislang offenen RQ3-Aussagen (C2, C11–C13, C29 + C25-Stress) read-only auf der CPU nachgeprüft** (`thesis_architecture/research_2026_12/rq3/audit_open_claims.py`, 6/6 Tests in `tests/test_rq3_open_claims.py` bestanden; 7 CSVs + `diagnostics.json` unter `rq3_open_claims/`; dokumentiert in [05_rq3_reanalysis.md](05_rq3_reanalysis.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §5/§10/§12). **Status: ungeprüft** (Nichtautor-Review folgt).
  - **C2 abgeschwächt (126 Stressformen, `stress_L40_with_isvgd.db`):** `unet630` schlägt `dit630` und `lintsvec_full` über alle 7 Stressfamilien (auch gleichlang gekürzt, `p_Holm ≤ 3,2·10⁻¹⁰`), ist aber gegen `smc` weder final (`Δ = +0,014`, 61/126 Formen, 3/7 Familien, `p = 0,56`) noch gleichlang gekürzt (`p = 0,073`) nachweislich besser; gegen `linadam_full` überlappt das 7-Familien-KI null (`p_Holm = 0,081`). `isvgd` (C25) bringt auch auf 126 Stressformen keinen Gewinn (`p ≥ 0,79`).
  - **C29 bestätigt mit Präzisierung (7 560 Läufe, `stress_active.db`, inkl. decodiertem 64×64-Hellinger `max |ΔRMSE| = 1,44·10⁻⁵`):** `gpgoal` erreicht Rang 1/15 bei `E_truth` auf beiden Kerneln, fällt aber bei `belief_rmse` auf Rang 15/15 (RBF) bzw. 14/15 (AK, nur vor `rw`) und im Hellinger-Abstand auf Rang 13/15 (signifikant schlechter als alle 8 adaptiven Gegner, `p_Holm ≤ 0,011`).
  - **C11–C13 (`phase2_pilot.csv`, 24 gemergte VAL-Dichten, Holm über 6 Zellen):** In Phase 2 selbst schlägt `dit630` `linear` in 6/6 Zellen bei `swept06` (`p_Holm ≤ 0,0047`) und 2/2 Sun-Zellen bei `E_truth` (unter Protokollmängeln); `old500` ist in 3 Zellen schlechter, aber bei `ak/sun` signifikant besser (`−1,04`, `p_Holm = 0,0023`); `selfsup` führt bei `E_truth` nur in 4/6 Zellen (0/6 Holm-sig. vs `linear`) und verliert bei `belief_rmse` in 6/6 Zellen signifikant gegen `dit630` (`p_Holm ≤ 0,0039`).
- **Speicher & Integrität:** Keine Archiv-DB verändert (`git status` auf `transfer/` sauber), keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 07:10 MEZ · Antigravity #121 (Formfamilien-Auswertung & RQ1-Fehlerfallanalyse, CPU)

- **Zwei offene Punkte der Robustheits-Checkliste (§7a) per Read-only-CPU-Auswertung geschlossen** (`thesis_architecture/research_2026_12/analyze_families_and_failures.py`, 6/6 Unit-Tests in `tests/test_families_and_failures.py` bestanden; Ausgaben unter `section7a_families_failures/`, dokumentiert in [08_rq1_e1_1.md](08_rq1_e1_1.md) §13, [10_rq2_prior.md](10_rq2_prior.md) und [99_abschlussbericht.md](99_abschlussbericht.md) §9/§10/§12). **Status: ungeprüft** (unabhängige Ergebnisprüfung durch Nichtautor folgt).
- **Kernbefunde Formfamilien (VAL `n = 7/6/7/4`, CONF25 `n = 8/6/7/4`, explorativ, `small_n`):**
  - **RQ1:** Der `igreedy`-Vorsprung vor `dit630@0` bei AK konzentriert sich auf **multimodale GMMs** (VAL `+20,67`, CONF25 `+6,00`), während beide auf Glyphs (`+1,33 / 0,00`) und Polygonen (`+2,67 / +4,67`) nahe beieinanderliegen. **`dit630@0` schlägt `dit630+A25` (F1-raw) in jeder einzelnen Formfamilie auf beiden Panels** (`−1,67` bis `−14,17` bei AK).
  - **RQ2:** Gegen `tsp_fill` (Adam 25–100, `N = 16`) liegt `dit630` in `glyph`, `gmm` und `ana_poly` auf beiden Panels vorn (`0,53–0,84×` bei `E_arclen`, `0,49–0,83×` bei `E_param`), verliert aber konsistent auf **`organic` (`n = 4`)** bei `E_arclen` (VAL `1,16×`, CONF25 `3,07×`; roh `3,30×`), was den schwächeren Gesamttest auf CONF25 (`p = 0,063`) mitträgt. Gegen `ray` gewinnt `dit630` in allen vier Familien auf `24/24` VAL- und `25/25` CONF25-Dichten (`0,08–0,30×`), und der Ruckanstieg nach Adam 1 000 (F2c) gilt familieneinheitlich (`1,91–2,35×` auf `49/49` Dichten).
- **Kernbefunde RQ1-Fehlerfallanalyse (alle 3 300 Missionen + 4×3-Diagnosepanel `rq1_failure_cases.png`):**
  - Alle **5 vorzeitigen 20-Runden-Abbrüche** (`2` VAL `organic_30`, `3` CONF25 `conf_ana_poly_complex_900011`) betreffen ausschließlich `ak old500@0` (kurze Schleifen `L̄ = 2,79–3,00` auf kompaktem Träger); **4/5** hatten bereits `r_max = 0,92–0,99` erreicht und sind rein administrativ bei `D = 60` zensiert.
  - **Geometrische Ursache für `+A25 < @0` und GMM-Schwäche ergodischer Planer:** Bei `D = 60` ist die grobe Zielmasse fast vollständig besucht (`mass_uncovered_r08 ≤ 0,3 %`), aber ergodische Verfeinerung hinterlässt **1,6–2,7× größere feinskalige Domänenlücken (`r = 0,04`)** als rohe Netze und **3–6× größere** als `igreedy` (AK: `igreedy 3,9 %`, `dit630@0 8,7–9,0 %`, `dit630+A25 14,3–14,9 %`; RBF: `igreedy 1,6 %`, `dit630@0 4,0–4,1 %`, `dit630+A25 10,5–10,9 %`).
  - Unter festem RBF erreichen feinstrichige Glyphs (`cjk_0`, `conf_U0428`) `0 %` Erholung über alle 6 Kernverfahren trotz dichter Abdeckung (`dom04 = 1,6–4,2 %`); unter AK führen späte Kernel-Neuanpassungen zu Rückfällen (`47` VAL / `33` CONF25 Missionen).
- **Laufender Betrieb & Speicher:** `gpu_sequence.ps1` (PID 14692) rechnet planmäßig E2.6 (`e2_6_steps_val` bei ~870/1 125; `e2_6_time_val` erst ab ~09:50 MEZ — keine CPU-Konkurrenz erzeugt). Keine gesperrten oder fingerprinteten Dateien berührt.

## 24.12.2026 05:38 MEZ · Antigravity #97 (W6 V2 ausgewertet, V3 offen)

- **W6 V2 (billigere Inferenz: CFG 1 + einmal berechnete Konditionierung) auf VAL und CONF25 ausgewertet und dokumentiert** ([11_w6_varianten.md](11_w6_varianten.md), [99_abschlussbericht.md](99_abschlussbericht.md) §4.6). `w6_chain.ps1 -Stage v2` lief um 05:21 Uhr planmäßig mit Exit 0 durch (`e6_2_time_val` ohne CPU-Konkurrenz, `e6_2_cfg_val`, `e6_2_cfg_conf` mit 10 Starts, `e6_2_pool_conf`). **Status: ungeprüft** (unabhängiges Nichtautor-Ergebnisreview folgt gemeinsam mit V3).
- **Kernbefunde V2 (vorläufig bis Prüfung):**
  - **Registrierte Annahme (`accept_v2 = True` für alle drei Netze auf CONF25 und VAL):** Rohzeit bei N = 16 auf 0,291× (`old500`, `unet630`: 0,229 vs. 0,786–0,787 s) und 0,562× (`dit630`: 0,189 vs. 0,337 s) gesenkt (alle ≤ 0,60). Fließt die gesparte Zeit abgerundet in Adam-Schritte (K = 200 bzw. 75 statt 25, damit 4,6–12,8 % kürzer als Original), sinkt E_arclen auf **25/25** CONF25-Dichten auf **0,187** (`old500_c1`), **0,582** (`dit630_c1`) und **0,325** (`unet630_c1`, alle p_Holm = 8,9·10⁻⁸; auch gegen gecachtes CFG 2 auf 25/25 Dichten 0,297–0,582).
  - **V2a (Äquivalenz bei K = 25) nicht belegt** (weder ±5 % noch ±10 % auf CONF25): Bei `old500` ist CFG 1 durchgehend besser als CFG 2 (0,836), während CFG 2 bei multimodalen GMMs (n = 6) allen drei Netzen hilft (`dit630` 1,700, `unet630` 1,397, `old500` 1,239; unter V2b auf allen 6 GMMs überkompensiert, max. 0,738). **Metrikvorbehalt:** Bei E_param verschlechtert sich `unet630_c1` durch die 200 E_arclen-Adam-Schritte (CONF25 1,147, VAL 1,261).
  - **V1 mit schnellem Sampler (`w6/v1_conf_c1`, explorativ):** V1a bleibt erfüllt (0,512–0,535), V1b scheitert weiter für alle drei Netze (p_Holm = 1; U-Nets 1,48–1,68× bei nur 2,6–4,8 % Aufrundung; `dit630_c1` 1,12 bei K = 50 gegen 0,68 bei K = 25 für K′ = 34,4, exakt zeitgleich offen).
- **Laufender Betrieb & Speicher:** `gpu_sequence.ps1` (PID 14692) hat den N = 64 / 100-Schritte-VRAM-Test bestanden (Exit 0, Peak 3 124 MiB) und rechnet seit 05:25 Uhr **E2.6** (`e2_6_steps_val`, aktuell ~59/1 125). Dahinter folgen automatisch E2.3 (ood, obs), E1.4, E1.5, **W6 V3**, E1.8 und `w8_axis_after_sequence.ps1`. Frei auf C: **70,1 GiB**. #97 bleibt bis zum Abschluss von V3 offen.

## 24.12.2026 04:20 MEZ · Antigravity #69, #100, #110

- **E1.6 (RQ1-Bestätigung auf 25 neuen CONF25-Dichten) vollständig ausgewertet und dokumentiert** ([08_rq1_e1_1.md](08_rq1_e1_1.md) §9, §4 Punkte 5–6, §12.7; [99_abschlussbericht.md](99_abschlussbericht.md)). Alle 1 200 Missionen ohne CPU-Konkurrenz vollständig (`0` Ausfälle; drei vorzeitige Enden bei `ak old500@0` auf `conf_ana_poly_complex_900011` am 20-Runden-Limit bei D = 55,9–58,8). **Status: ungeprüft (unabhängige Ergebnisprüfung durch Nichtautor folgt).**
- **Kernbefunde auf CONF25 (vorläufig bis Prüfung):**
  - **F1 gerichtet:** `igreedy` schlägt `dit630+A25` auf beiden Kerneln bestätigt (RBF +3,67, p_Holm 0,00021; AK +10,33, p_Holm 0,00013). `ak lin+A100 vs lawn` (−6,33) und `ak dit630+A25 vs lawn` (−4,67) sind nur auf CONF25 signifikant (VAL n. s.). Zwischen `dit630+A25` und `lin+A100` bleibt kein Unterschied nachweisbar.
  - **F1-raw & K1/K2:** Alle 4 vorab registrierten Tests „roh schneller als +A25“ bestätigt (`dit630@0`, `old500@0` auf RBF und AK: −3,33 bis −10,67, alle p_Holm ≤ 0,00035); alle 4 Planungsfrequenz-Kontrollen K1@12 und K2 a(45) liegen klar unter null (p_Holm ≤ 0,0020).
  - **Rohe Netze gegen Baselines & E_truth (#100):** Bei `E1e_RMDT90` (25/25 Dichten) sind **9/12** Kontraste bestätigt (beide Netze besser als `lawn` auf beiden Kerneln und als `lin+A100` auf RBF; `dit630@0` besser als `lin+A100` auf AK; `igreedy` bei AK vor beiden Netzen), 1 `conf_only`, 2 `not_confirmed`, 0 Widersprüche. Bei `E1e_logE60` lösten die drei vorzeitigen Enden von `ak old500@0` (24/25 Dichten) die strenge Standard-Stoppregel aus; mit der dokumentierten konservativen Opt-in-Option `--incomplete_unit_policy p1` (16 Tests bestanden) sind alle 7 vollständigen VAL-signifikanten Kontraste bestätigt (p_Holm ≤ 1,3·10⁻⁶), 2 `conf_only` und die 3 unvollständigen `ak old500@0`-Zellen formal `not_confirmed` (Worst-Rank-Sensitivität p_Holm = 0,000135). Die 8-Verfahren-Rangkorrelation `E_truth(60)` vs `H(60)` bleibt schwach (0,14 auf beiden Kerneln).
  - **Runden & Informationsmaße (#110):** Bei K = 12 bestätigt `E1f_R1` beide `igreedy`-Kontraste (2/10), `E1f_R2` bestätigt 9/12 (+1 `conf_only`, 0 Widersprüche). Alle 12 VAL-zutreffenden beschreibenden Aussagen treffen auch auf CONF25 zu; zusätzlich korreliert bei AK der Gesamt-Informationsgewinn auf CONF25 positiv mit geringerem Endfehler (+0,36 [+0,12; +0,57]).
- **Laufender Betrieb & Speicher:** `gpu_sequence.ps1` (PID 14692) rechnet planmäßig W6 V2 (`e6_2_time_val` um 04:10 Uhr ohne CPU-Konkurrenz mit Exit 0 beendet; `e6_2_cfg_val` aktuell bei ~167/450); danach folgen automatisch E2.6, E2.3, E1.4, E1.5, V3, E1.8 und `w8_axis_after_sequence.ps1`. Frei auf C: **70,3 GiB**. Keine laufenden Ketten oder gesperrten Dateien berührt.

## 24.12.2026 02:25 MEZ · Claude Code #69

- **E1.6 (Bestätigung Active Sensing auf 25 neuen Formen) ist durchgerechnet.** Alle 1 200 Missionen liegen seit 1:53 Uhr vollständig vor. Ergebnisse gibt es noch keine, zuerst läuft die Auswertung auf der CPU.
- **Die Auswertung dauert länger als geplant**, rund 2,5 Stunden statt 35 Minuten. Solange wartet die GPU. Ein zweiter Prozess rechnet deshalb von hinten mit, das verkürzt es auf etwa 3:30 Uhr.
- **Danach** folgen die vorab festgelegten Bestätigungstests automatisch, bis etwa 4 Uhr. W6 V2 startet erst dann, damit dessen Zeitmessung nicht gestört wird. Alle späteren Stufen rücken um etwa zwei Stunden nach hinten.
- **Keine Probleme.** Der Bericht in 08 §9 folgt in der nächsten Sitzung zu #69.

## 23.12.2026 18:50 MEZ · Claude Code #99

- **E1.4 (Netzstart × Verfeinerung) und E1.5 (Hindernisse) sind freigegeben, aber noch nicht gestartet.** Vor ihnen laufen E1.6, W6 V2, E2.6 und E2.3. Die GPU-Folge startet beide danach von selbst, einschließlich Auswertung.
- **Geschätzter Ablauf** · E1.6 bis 24.12. gegen 2 Uhr, V2 bis 5 Uhr, E2.6 bis 8 Uhr, E2.3 bis zum Abend. E1.4 endet dann am 25.12. gegen Mittag, E1.5 in der Nacht zum 26.12. Für E2.3 mit Hindernissen gibt es noch keine GPU-Zeitmessung.
- **Rechenstand** · E1.6 um 18:45 Uhr bei 646 von 1 200 Missionen, 71,9 GiB auf C: frei. Keine Probleme.

## 23.12.2026 18:40 MEZ · Antigravity #119

- **Unabhängiges Ergebnisreview E2.1-T (TSVEC-Neumessung) abgeschlossen und nach Korrekturen freigegeben** ([reviews/e2_1t_result_review_r1.md](reviews/e2_1t_result_review_r1.md), Antigravity als Nichtautor). Alle fünf Ausgabedateien (`e21t_residual.csv`, `e21t_settings.csv`, `e21t_late_rise.csv`, `e21t_arms.json`, `pool_spread.csv`) bytegleich per SHA-256 reproduziert; alle 96 Restfehler-, 420 Einstellungs-, 96 Anstiegs- und 24 VAL-Rangzeilen unabhängig aus den Rohkurven bestätigt (`0` Abweichungen, `0/16 800` unzulässige S3-Gewinner); `test_e21t.py` und `test_pool_spread.py` 4/4 bestanden (232,9 s).
- **Korrekturen in den Berichten** · In [09_e2_7.md](09_e2_7.md) wurden die fehlende Metrikeinschränkung `E_arclen` im Adam-Vergleich (bei `E_param` liegt ungekoppeltes TSVEC nach 100 Schritten hinter Adam: VAL 1,14, CONF25 1,07), die Skalenbeschreibung des TSVEC-Kerns (`KERNEL_LENGTH = 0,05` ist der Nenner des quadrierten Abstands gerenderter Bahnpunkte, Längenskala √0,05 ≈ 0,22; Off-Diagonal-k_ij der überwachten Netze 0,42–0,54), die Sensitivitätswerte der Streuungskorrelation (24 Dichten: +0,93 / −0,81; CONF25 6 Arme: +0,94 / −0,60), die Arm-Heterogenität beim späten Anstieg bei β = 100 sowie der β-Hinweis für den ungekoppelten Lauf ergänzt. In [10_rq2_prior.md](10_rq2_prior.md) und der Rangfolge-Tabelle von `09_e2_7.md` wurde der `ray`-Vorbehalt für den ungekoppelten Lauf nachgetragen; [99_abschlussbericht.md](99_abschlussbericht.md) (§4.2, §10, §12) aktualisiert.
- **Rechenstand** · E1.6 (`e1_6_conf`) um 18:37 Uhr bei 635 von 1 200 Missionen; danach laufen GPU-Folge (W6 V2, E2.6, E2.3, E1.4, E1.5, V3, E1.8) und W8-Achsenläufe automatisch weiter. Keine laufenden Läufe oder fingerprinteten Dateien berührt.

## 23.12.2026 18:30 MEZ · Claude Code #60 und #97

- **TSVEC-Neumessung (E2.1-T) ausgewertet: Ob der gelernte Start hilft, hängt an der Schwarmkopplung.** Im gekoppelten Schwarm ist dit630 auch mit β = 100 ab 100 Schritten schlechter als der TSP-Start, auf beiden Formsätzen (CONF25: 2,3-facher Restfehler). Rechnen die 16 Kandidaten unabhängig, liegt dit630 vorn (0,73-facher Restfehler nach 100 Schritten).
- **Einschränkung** · Gegen den besten konventionellen Start ohne Kopplung (Strahlen) bleibt bei E_arclen nur der frühe Vorteil nach 25 Schritten. Alles explorativ, die Prüfung durch einen anderen Agenten steht aus ([09_e2_7.md](09_e2_7.md)).
- **Rechenstand** · E1.6 (Bestätigung Active Sensing) hat die RBF-Hälfte fertig, 609 von 1 200 Missionen um 18:17 Uhr. Die langsamere AK-Hälfte braucht bis etwa 1:30 Uhr. Danach startet die GPU-Folge von selbst mit W6 V2.

## 23.12.2026 14:30 MEZ · Antigravity #36 (Zwischenstand 9/9 Backbones)

- **Bericht 07 ([07_architecture_study.md](07_architecture_study.md)) und Abschlussbericht (§6, §10) auf das vollständige 9-Backbone-Screening aktualisiert.** Alle Tabellen enthalten jetzt auch BB1 (altes U-Net, 87,5 Mio. Parameter, Q = 0,102, gepaart 0,96 [0,86; 1,03] bei 2,04× Trainings- und 2,10× Inferenzzeit; Q_param 1,11 [1,06; 1,22]) und BB5 (MM-DiT, 20,3 Mio., 20,14 Mio. aktiv, Q = 0,110, gepaart 1,01 [0,87; 1,16], aber 2,67 h / 388 ms langsamer als BB0 wegen quadratischer Attention über 281 Tokens; Q_param 1,09 [1,02; 1,19]). `R = BB2` ist als eingefrorene Arbeitsreferenz eingetragen, die #111-Auflagen (`AG-M1`–`AG-M3`, `AG-m1`–`AG-m4`) sind im Bericht dokumentiert, ebenso die 9-Backbone-Bootstrap-Häufigkeiten (BB2 36,8 %, BB0 25,4 %, BB1 13,8 %, BB5 10,1 %) und die vorläufige Vollbudget-Liste (`BB0, BB2, BB1, BB6` nach Q; `BB0, BB6, BB4, BB5` nach Q_param).
- **Unabhängige Prüfung des 9-Backbone-Stands (Antigravity als Nichtautor von #33 und Auswertungsskripten):** Alle 10 Ergebnisdateien in `w8/screen/` über den aktualisierten Reproduktionsblock in `07_architecture_study.md` bytegleich reproduziert; 204/204 Tabellenzellen unabhängig gegen `VAL_full_raw/rows.csv` geprüft (0 Abweichungen); 510 Intervallzeilen, 48 Snapshot- und 90 Endstand-Kontraste, Trainingsuhren, Startfehler (= 0 auf allen 750 Punkten) und 24/24 W8-Auswertungs-/Achsen-Tests bestanden. Trockenlauf des Wrappers `w8_axis_after_sequence.ps1` (14 Jobs auf BB2 inkl. TR1) bestanden.
- **#36 bleibt offen** für die 14 Achsenläufe (#33), Volltrainings (#34), CONF25-Bestätigung (#35) und das abschließende Nichtautor-Ergebnisreview (`reviews/w8_result_review_r1.md`).
- **Rechenstand** · `e2_5t_tsvec_b100_conf` bei 297/450 (E2.1-T insgesamt voraussichtlich gegen 16:00 Uhr fertig), dahinter E1.6, GPU-Folge und die 14 W8-Achsenläufe; 72,3 GiB auf `C:` angezeigt (~66,6 GiB nachhaltig frei).

## 23.12.2026 14:20 MEZ · Claude Code #118

- **Auf C: sind 18,4 GiB mehr frei, zusammen rund 66,6 GiB.** 14,1 GiB kommen aus verlustfreier Kompression alter Datenbanken, 4,4 GiB aus Testläufen, die geprüft nach G: verschoben sind. Die Datenbanken liegen am selben Ort und haben denselben Inhalt.
- **Problem** · Die Achsenläufe passen. Für die Volltrainings fehlen mit der vorläufigen Auswahl (BB0, BB2, BB1, BB6) rund 18 GiB, vor allem wegen BB1. Ohne BB1 reicht es gerade so. G: ist voll.
- **Reserve** · Weitere 19,7 GiB sind reine Testausgaben. Gelöscht wird davon erst etwas, wenn die Auswahl feststeht und der Platz wirklich fehlt ([Liste](speicher_kandidaten.md)).
- **Rechenstand** · Der erste von vier Läufen in E2.1-T (TSVEC mit beta = 100 auf VAL) ist seit 14:09 Uhr durchgerechnet. Die übrigen folgen automatisch.

## 23.12.2026 13:45 MEZ · Claude Code #33

- **Backbone-Screening abgeschlossen: BB2 (schmales U-Net) ist die Referenz für die Varianten.** Bei Q liegen BB0 (0,102), BB1 (0,102) und BB2 (0,105) innerhalb von 5 %. Nach der vorab festgelegten Regel entscheidet dann die Inferenzzeit: 142 ms für BB2, 367 ms für BB0, 771 ms für BB1. Das ist eine Arbeitsentscheidung. Mit einem Seed und kurzem Training lassen sich die Netze außer BB7 nicht trennen.
- **BB1 (altes U-Net)** hat denselben Median Q wie BB0 (ein Seed, Gleichwertigkeit nicht gezeigt), aber mit 87 Mio. Parametern die doppelte Größe und die doppelte Trainingszeit.
- **14 Variantenläufe sind eingereiht**, einschließlich TR1. Sie starten automatisch nach der GPU-Folge, etwa am 26.12. gegen 17 Uhr, und dauern grob einen Tag. Danach folgt die Auswahl für das Volltraining.
- **Problem Speicherplatz** · Auf C: sind 47,7 GiB frei. Für die Volltrainings reicht das nicht, abgeschlossene Checkpoints müssen vorher nach G: verschoben werden.
- **Rechenstand** · E2.1-T rechnet seit 13:27 Uhr, danach E1.6 und die GPU-Folge.
## 23.12.2026 11:58 MEZ · Antigravity #111 / #117 (Teil 1)

- **#111 formell abgeschlossen** (Review [w8_backbones_review_antigravity_r1.md](reviews/w8_backbones_review_antigravity_r1.md) in Commit `c8c81113c` verifiziert: BB4–BB8, TR1 und TR3b freigegeben, 144/144 W8-CPU-Tests bestanden).
- **#117 (Teil 1 · Skriptprüfung der GPU-Folge vor Stufenstart): freigegeben** ([gpu_sequence_review_r1.md](reviews/gpu_sequence_review_r1.md), Antigravity als echter Nichtautor). Registrierte Reihenfolge (`V2 → probe → E2.6 → E2.3 ood/obs → E1.4 → E1.5 → V3 → E1.8`), Exit-Code-Logik (`0/2/3/4`), Probe-CLI gegen `run_prior_quality.py --help`, Überlappungsschutz gegen `w8_axis_chain.ps1` (`120 s > 47 s`), Lock und 20-GiB-Speicher-Guard geprüft; `test_gpu_sequence.ps1` **7/7 PASS** (39 s). Keine blockierenden Fehler, die laufende Instanz (PID 14692) läuft unverändert weiter. Vier geringfügige Prüfpunkte (`m1`–`m4`) für Teil 2 dokumentiert; **#117 bleibt offen** für die Protokoll- und Überlappungsprüfung nach Abschluss aller Stufen (~26.12. 17:00 Uhr).
- **Rechenstand** · Alle vier Ketten aktiv (`w8_screen_chain` PID 28888 trainiert BB1, `e2_1t_chain` PID 9528, `e1_6_conf_chain` PID 34860, `gpu_sequence` PID 14692); `49,36 GiB` frei auf `C:`.

## 23.12.2026 11:55 MEZ · Antigravity #111

- **W8 · BB4–BB8, TR1 und TR3b unabhängig geprüft und freigegeben** ([Review #111](reviews/w8_backbones_review_antigravity_r1.md), Antigravity als echter Nichtautor). Alle 144 W8-CPU-Tests (11 Suiten, `test_w8_backbones` unmaskiert 29/29) bestanden. Kein blockierender Fehler, kein Backbone muss neu gerechnet werden; der Vorbehalt für das Einfrieren von `R` entfällt.
- **TR1 entsperrt (mit Deutungsauflage `AG-M3`):** Technisch sauber (0/7 680 Rückfälle, 0/6 816 unzulässige Trainingsbahnen, 0,03 % leichte Partikel geklemmt) und darf per `-IncludeTR1` / `--include_tr1` im Achsen-Screening laufen. Unsere Sonde auf den echten LM-Daten zeigt aber: **39,9 %** aller Beispiele (und **51–52 %** bei `flat`, `gmm`, `gmm_complex`) landen im geschrumpften 7. Versuch (`scale ∈ [0,75; 0,80]`, `rot ∈ ±5°`), wodurch die mediane Bahnskala über alle Familien von ~1,00 auf 0,80–0,86 sinkt. TR1 prüft damit das geänderte Gesamtrezept, keine isolierte Clamping-Ablation; Anteil `tries >= 7` je Familie aus `train_log.jsonl` mitberichten.
- **Neue Nebenbefunde BB5 / BB8 / TR3b:** In BB5 haben die 384 verworfenen Query-Zeilen im letzten Kontextblock (`blocks.3.c_stream.qkv[:384]`, 147 840 Parameter) dauerhaft Gradient 0 (unkritisch, 20,14 Mio. aktive Parameter), und QK-Norm fehlt (in FP32 stabil). Bei BB8 ist die gemessene Laufzeit (`3,57 s/Update`) als reiner PyTorch-Schleifen-Overhead abzugrenzen. `ArcLoss` (TR3b) bleibt auch auf Null-Längen-Segmenten gradientenstabil (0 NaNs).
- **Rechenstand** · BB1 um 11:47 Uhr bei 9 415 von 13 320 Updates (`1,295 s/Update`, Trainingsende gegen 13:12 Uhr, Screening gegen 13:30 Uhr). Freier Speicher auf C: 49,4 GiB. Keine Kette geändert oder gestartet, keine fingerprintete Datei bearbeitet.
- **Nächste Schritte** · Nach BB1 `R` einfrieren (#33), während E2.1-T, E1.6 und die automatische GPU-Folge (`V2 → E2.6 → E2.3 → E1.4 → E1.5 → V3 → E1.8`) laufen. #117 (Review der GPU-Folge) wartet auf die abgeschlossenen Stufenprotokolle.

## 23.12.2026 10:15 MEZ · Claude Code #117

- **Das unabhängige Review der automatischen GPU-Folge steht noch aus.** Claude Code hat das Skript geschrieben und gibt es deshalb nicht selbst frei. Codex ist ab 27.12. gegen 2:45 Uhr wieder verfügbar. Bis dahin sollten auch die Protokolle aller Stufen vorliegen, an denen Reihenfolge und Überschneidungen geprüft werden.
- **Zwischenstand** · Die Folge läuft und wartet wie vorgesehen auf E1.6. Im Code geprüft: Ein Neustart nach einem Fehler übernimmt keinen veralteten Exit-Code. BB1 trainiert weiter, neue Ergebnisse gibt es nicht.

## 23.12.2026 10:10 MEZ · Claude Code #106

- **Die freigegebenen GPU-Läufe starten jetzt ohne Pause nacheinander.** Nach E1.6 folgen automatisch V2, E2.6, E2.3, E1.4, E1.5, V3 und E1.8. Bisher musste jede Stufe von einer eigenen Sitzung gestartet werden. Bei einem Fehler hält die Folge an. Selbsttest mit sieben Fällen bestanden, kein unabhängiges Review.
- **E1.8 (informationsbasierte Vergleichsmethode) wartet als letzte Stufe.** Trockenlauf mit 300 Missionen besteht. Noch keine Ergebnisse.
- **Zeitplan (Schätzung)** · E1.6 endet am 24.12. gegen 8 Uhr, V2 gegen 11 Uhr, E2.6 gegen 14 Uhr, E2.3 gegen 23:30 Uhr. E1.4 folgt bis 25.12. gegen 17:30 Uhr, E1.5 bis 26.12. gegen 7:30 Uhr, V3 bis etwa 14:30 Uhr, E1.8 bis etwa 17 Uhr.
- **Rechenstand** · BB1 um 10:05 Uhr bei 5 045 von 13 320 Updates. Übrige Arbeiten unverändert.
## 23.12.2026 09:55 MEZ · Claude Code #35

- **Die CONF25-Bestätigung der Architekturstudie (#35) wartet weiter auf die Volltrainings (#34).** Diese haben noch nicht begonnen, das Volltraining setzt Screening und Netzauswahl voraus. Laut Kalender ist #35 vom 10. bis 12.01. an der Reihe. Die vorgezogenen Teile (Vergleichszeilen der bisherigen Netze auf CONF25, Adapter für den Einsatz in RQ1/RQ2) sind fertig.
- **Rechenstand** · BB5 ist trainiert und ausgewertet, die Deutung folgt in #33. BB1 trainiert als letztes Netz, um 09:52 Uhr bei 4 442 von 13 320 Updates.
- **Zeitplan (Schätzung)** · Das Screening endet gegen 13:20 Uhr statt 12:30 Uhr. E2.1-T und E1.6 verschieben sich entsprechend auf heute gegen 19:20 Uhr und den 24.12. gegen 8 Uhr.
- Freier Speicher auf C: 52,9 GiB. Keine neue Kette gestartet.

## 23.12.2026 06:52 MEZ · Claude Code #100

- **RQ1-Bestätigung auf CONF25 wartet auf E1.6.** Noch keine Ergebnisse. Regel (22.12., 18:18 Uhr) und geprüfte Auswertung bleiben unverändert, die 12 zugehörigen CPU-Tests bestehen. E1.6 endet voraussichtlich am 24.12. gegen 7 Uhr.
- **Rechenstand** · BB5 um 06:47 Uhr bei 8 073 von 13 320 Updates, danach BB1. Die Ketten für E2.1-T und E1.6 laufen und warten. Keine neue Kette gestartet, übrige Arbeiten unverändert.

## 23.12.2026 06:50 MEZ · Claude Code #99

- **E1.4 und E1.5 warten.** Beide sind unabhängig freigegeben. Die Trockenläufe der Missionsbefehle bestehen mit 1 650 und 1 200 geplanten Missionen. Der Start folgt in der registrierten Reihenfolge nach E1.6, W6 V2, E2.6 und E2.3.
- **Zeitplan (Schätzung)** · E1.4 ab 24.12. gegen 22:30 Uhr für rund 18 h, danach E1.5 für rund 14 h bis 26.12. gegen 6:30 Uhr. Das gilt nur, wenn jede Stufe ohne Pause auf die vorige folgt.
- **Rechenstand** · BB5 trainiert weiter, danach BB1. E2.1-T und E1.6 warten in ihren Ketten. Keine neue Kette gestartet, übrige Arbeiten unverändert.

## 23.12.2026 06:32 MEZ · Claude Code #98

- **E2.6 und E2.3 warten.** Beide sind unabhängig freigegeben, die Trockenläufe der drei Stufen bestehen. Der Start setzt den Abschluss von E1.6 und W6 V2 voraus, voraussichtlich am 24.12. gegen 10 Uhr. Vorher fehlt noch der Speichertest mit N = 64 und 100 Schritten auf der freien GPU.
- **Rechenstand** · BB5 trainiert weiter, danach BB1. Die Ketten für E2.1-T und E1.6 laufen und warten. Keine neue Kette gestartet, übrige Arbeiten unverändert.

## 23.12.2026 06:15 MEZ · Claude Code #116, #115

- **W8-Bericht unabhängig geprüft** · [Review #116](reviews/w8_report_analysis_review_r1.md). Alle elf Ergebnisdateien byteweise reproduziert, 162 Berichtszellen nachgerechnet, kein falscher Wert.
- **Korrektur** · BB2 reproduziert den Piloten schwächer als am 22.12. vermerkt. Der Median liegt bei gleicher Regel 43 % höher, gepaart ist kein Unterschied erkennbar (1,02 [0,92 bis 1,27]). Der Median eines einzelnen Trainingsstands streut damit stärker als die Q-Abstände der sechs vorderen Netze. Das Screening allein begründet keine Architekturwahl.
- **Volltraining** · Lernraten- und Abschlussprüfung [freigegeben (#115)](reviews/w8_full_budget_review_115.md). Offen vor dem Start sind Auswahl, Achsenläufe und Speicherplatz.
- **Rechenstand** · BB5 um 06:01 Uhr bei 4 274 von 13 320 Updates, Trainingsende etwa 07:50 Uhr. Danach BB1 bis etwa 12:30 Uhr. E2.1-T und E1.6 warten bereits. Keine Kette gestartet.
- **Übrige Arbeiten** · W0–W2 und W5 unverändert. W3, W4 und W6 warten auf die GPU. W7 §6 ergänzt. #111 bleibt Antigravity vorbehalten.

## 23.12.2026 05:53 MEZ · Codex #115

- **W8** · [Autorenprüfung](reviews/w8_full_budget_precheck_115.md) mit echtem BB7-Manifest und zwei simulierten Rettungsgewinnern. 32 CPU-Tests bestanden. Die Prüfung erkennt jetzt auch eine geänderte Lernrate bei altem Fingerabdruck und falsche Generierungsschritte. Die unabhängigen Prüfungen #115 und #116 durch Claude Code oder Antigravity stehen aus. #111 bleibt Antigravity vorbehalten.
- **Rechenstand** · BB5 um 05:52 Uhr bei 3 482 von 13 320 Updates, Trainingsende ungefähr 07:50 Uhr. Danach BB1 bis voraussichtlich 12:30 Uhr. E2.1-T und E1.6 warten bereits. Keine Kette neu gestartet.
- **Übrige Arbeiten** · W0–W2, W5 und W7 unverändert. W3, W4 und W6 warten auf die GPU. Vor W8-Volltraining bleiben Auswahl, unabhängige Prüfung und Speicherbedarf offen.

## 23.12.2026 05:47 MEZ · Codex #36

- **W8** · [Bericht 07](07_architecture_study.md) umfasst sieben von neun Backbones und beide BB7-Lernraten. BB2 bleibt nach Bogenlänge vorläufig vorn unter der Zeitregel, BB6 nach Parameterzeit. Der zweite BB7-Lauf verbessert Q nicht. BB8 benötigt 13,23 Stunden reine Updatezeit und 801 ms je 16er-Pool.
- **Unsicherheit** · BB2 schlägt BB0 nach 200 Adam-Schritten auf 15, 14 und zuletzt 6 von 24 Dichten. Gepaarter Faktor am letzten Stand 1,18 [1,01 bis 1,38], über alle drei 0,98 [0,92 bis 1,18]. Ein Seed, explorativ. Keine Auswahl eingefroren. 24 CPU-Tests bestanden. Unabhängiges Review der Berichtsauswertung offen.
- **Rechenstand** · BB5 um 05:46 Uhr bei 3 017 von 13 320 Updates, Ende des Trainings etwa 07:50 Uhr. Danach BB1 bis voraussichtlich 12:30 Uhr. E2.1-T und E1.6 warten bereits. Keine Kette neu gestartet.
- **Übrige Arbeiten** · W0–W2 und W5 unverändert. W3, W4 und W6 warten auf die GPU. W7 §6 aktualisiert. Vor dem Volltraining fehlen Auswahl, Prüfung #115 und erneute Platzrechnung. #111 bleibt Antigravity vorbehalten.

## 23.12.2026 05:35 MEZ · Codex #114

- **W8** · [Volltrainingskette nach Korrekturen freigegeben](reviews/w8_full_chain_review_r2.md). Die Kette prüft den Abschluss der Achsenläufe, Lernraten aus Rettungsversuchen und alle 17 VAL-Messreihen je Lauf. 46 CPU-Tests bestanden. Windows meldete beim DiT-Test trotz Exit 0 erneut eine Speicherzugriffsverletzung.
- **Speicher** · Im Vier-Kandidaten-Beispiel fehlen etwa 13 GiB bis zur Reserve, mit BB1 etwa 30 GiB. Die frühere Prognose ließ die GPU-Kurztests außer Acht. Bei der Auswahl neu rechnen. Keine Checkpoints gelöscht.
- **Rechenstand** · BB5 erreichte um 05:34 Uhr 2 006 von 13 320 Updates, Ende voraussichtlich gegen 07:50 Uhr. BB1 folgt bis etwa 12:30 Uhr. E2.1-T und E1.6 warten bereits. Keine Kette gestartet und keine Kandidaten ausgewählt.
- **Übrige Arbeiten** · W0–W2 und W5 unverändert. W3, W4 und W6 warten auf die geplanten Läufe. In W7 ist die Speicherprognose in §11 aktualisiert. #111 bleibt Antigravity vorbehalten.

## 23.12.2026 05:30 MEZ · Claude Code #34

- **Volltraining (W8.3b) wartet auf das Screening**, frühestens ab 27.12. Die Startkette ist an die Korrekturen aus #113 angeglichen, der Trockenlauf mit 12 Läufen besteht.
- **Rechenstand:** BB8 ist fertig, BB5 trainiert bis etwa 07:45 Uhr, danach BB1 bis etwa 12:30 Uhr. E2.1-T und E1.6 warten dahinter.
- **Speicher wird im Januar knapp.** Auf C: sind 59 GB frei, die Volläufe würden die Schranke von 20 GB voraussichtlich unterschreiten. Die Kette hält dann an. Abhilfe ist das Löschen von 14,8 GB Test-Checkpoints, dafür braucht es deine Freigabe (Abschlussbericht §11).

## 23.12.2026 04:43 MEZ · Codex #113

- **W8** · [Achsenläufe nach Korrekturen freigegeben](reviews/w8_axis_review_r1.md). 45 CPU-Tests und die Trockenläufe bestanden. Die 13 vorgesehenen Läufe umfassen zwölf Varianten und eine Wiederholung mit anderem Seed. TR1 bleibt bis zur Prüfung #111 gesperrt.
- **Netzwahl offen.** Die unabhängige Nachrechnung der sechs fertigen Backbones ergibt vorläufig BB2. Der zweite BB7-Versuch verbessert Q nicht. BB1, BB5 und BB8 fehlen noch. Der Vergleich prüft nun auch Lernrate, Seed und vollständige Messreihen.
- **Rechenstand** · BB8 hat 13 182 von 13 320 Updates erreicht. Danach folgen BB5 und BB1 bis voraussichtlich 12:30 Uhr, E2.1-T bis etwa 18:30 Uhr und E1.6 bis 24.12. gegen 07:00 Uhr. Keine neue GPU-Kette gestartet. Weitere Rettungsversuche und Achsenläufe warten auf E1.6 und geben der Warteschlange Vorrang.
- **Übrige Arbeiten** · W0–W2 und W5 unverändert. W3, W4 und W6 warten auf die eingeplanten Läufe. Der geprüfte W7-Zwischenbericht wird nach E1.6 ergänzt.

## 23.12.2026 04:02 MEZ · Claude Code #102, #113

- **AK-Kontrolle (#102) abgeschlossen.** Das unabhängige Review von Codex ist übernommen, seine korrigierten Zahlen habe ich nachgerechnet. Die AK-Auswertung bleibt gültig, Rangfolgen vor dem ersten Kernel-Fit werden nicht gedeutet.
- **Achsen-Skripte für W8 (#113) noch nicht freigegeben.** Codex hat Fehler gefunden und behoben, wurde aber vor dem Urteil vom Nutzungslimit gestoppt. Ohne die Korrektur wären die Zusatzauswertungen von R mit 1, 2 und 4 Schritten vom Auswertungsskript abgelehnt worden. Die Tests bestehen, die sechs fertigen Backbones werden akzeptiert. Die Kette startet erst nach dem Urteil.
- **Rechenstand:** BB8 trainiert noch, danach BB5 und BB1 bis etwa 12:30 Uhr.

## 23.12.2026 03:55 MEZ · Codex #102

- **RQ1** · [AK-Kontrolle unabhängig freigegeben](reviews/ak_refit_control_review_r1.md). Der Median über 2 700 Werte beträgt 0,602 % bei einer Grenze von 5 %. E1.1 und E1.6 behalten das volle Streckengitter.
- **Einschränkung** · Bei Strecke 5 liegt die Abweichung für `lawn` in der Kontrolle noch bei 8,60 %. Alle 75 VAL-Missionen dieser Methode sind dort vor dem ersten Fit. Die frühe Rangfolge ist entsprechend eingeschränkt. Ein Wechsel zur Zensierung wurde in [08 §6.1](08_rq1_e1_1.md) klargestellt.
- **Rechenstand** · W8 läuft weiter. E2.1-T und E1.6 warten wie unten angegeben. Die unabhängige Prüfung der Achsen-Skripte folgt als Nächstes.

## 23.12.2026 03:50 MEZ · Claude Code #33

- **Das Architektur-Screening läuft noch.** BB8 trainiert bis etwa 04:45 Uhr. BB5 und BB1 folgen bis etwa 12:30 Uhr. Eine Netzauswahl gibt es deshalb noch nicht.
- **Der nächste Schritt ist vorbereitet.** Nach dem Screening wird das beste Netz festgelegt und darauf werden 13 Varianten verglichen (Eingabekodierung, Lernverfahren, Training). Skripte und Kette sind getestet, die Kette ist nicht gestartet. Sie beginnt frühestens nach E1.6. Grobe Schätzung: 21 GPU-Stunden Training plus Auswertung.
- **Fehler gefunden und behoben:** Eine Trainingsvariante zählte in der Auswahlregel als eigene Familie und hätte dadurch zu Unrecht ins Volltraining kommen können. Bisherige Ergebnisse sind nicht betroffen.
- Ein unabhängiges Review der neuen Skripte ist angefordert.
## 23.12.2026 01:50 MEZ · Claude Code #95, #69

- **AK-Kontrolle bestanden (#95).** Die Auswertung mit dem Attentive Kernel nutzt zwischen zwei Rundenenden eine Näherung. Gegen eine echte Neuanpassung weicht sie im Median um 0,6 % ab, erlaubt waren 5 %. Die bisherigen AK-Kurven bleiben gültig.
- **Ausnahme:** Vor dem Ende der ersten Runde sind es 7,5 %. AK-Werte bei Strecke 1 bis 4 werden deshalb nicht interpretiert. Einzelne Erholungszeitpunkte verschieben sich um bis zu sechs Einheiten, die mittleren Unterschiede zwischen den Verfahren in der Stichprobe um höchstens eine. Details in [08, §6.1](08_rq1_e1_1.md). Die unabhängige Prüfung (#102) kann jetzt beginnen, durch Codex oder Antigravity.
- **E1.6 (#69) hat noch nicht begonnen.** Die Kette wartet auf W8 und E2.1-T. Das Ergebnis wird am 24.12. gegen 07:00 Uhr erwartet.
- **Läuft:** BB8 auf der GPU, Trainingsende voraussichtlich gegen 04:35 Uhr. Auf der CPU läuft nichts mehr.

## 23.12.2026 01:32 MEZ · Codex · Übergabe #111

- **W8** · Für #111 fehlt weiterhin das unabhängige Urteil von Antigravity. Die [Gegenprüfung von BB4–BB8](reviews/w8_backbones_review_r1.md) gilt für das Screening. [TR1](reviews/w8_tr1_precheck_55.md) bleibt gesperrt. Codex und Claude Code haben an den zu prüfenden Änderungen mitgearbeitet.
- **Laufende Rechnungen** · BB8 hat um 01:22 Uhr 10 048 von 13 320 Updates abgeschlossen. Das nächste Segment läuft, die Prognose für das Trainingsende bleibt etwa 04:35 Uhr. Die AK-Kontrolle hat 44 von 45 Missionen gespeichert. Bei zuletzt 10–11 Minuten pro Mission ist die Zusammenfassung gegen 01:45 Uhr zu erwarten. #102 beginnt erst nach Vorliegen von `verdict.json`.

## 23.12.2026 00:55 MEZ · Claude Code #60

- **E2.1-T (TSVEC neu messen) hat noch nicht begonnen.** Die Kette wartet auf das Ende des W8-Screenings. BB8 steht bei 9 481/13 320 Updates und endet gegen 04:35 Uhr. Danach folgen BB5 und BB1 bis etwa 12:30 Uhr. E2.1-T braucht geschätzt 6 Stunden, das Ergebnis liegt also gegen 18:30 Uhr vor. E1.6 folgt und endet am 24.12. gegen 07:00 Uhr.
- **Review #112 übernommen und committet.** Die Tests dazu und zur Auswertung von E2.1-T bestehen (30 CPU-Tests).

## 23.12.2026 00:31 MEZ · Codex #112

- **RQ1** · [Bestätigungsregel für E1.1f nach Korrekturen freigegeben](reviews/e1_info_conf_review_r1.md). Die Prüfung erkennt veraltete Kontraste und berücksichtigt exakte Gleichstände. Alle 28 CPU-Tests bestanden. Beide VAL-Tabellen sind bytegleich mit den eingefrorenen Fassungen. Die Bestätigung auf CONF25 bleibt bis nach E1.6 offen.
- **W8** · #111 bleibt Antigravity vorbehalten. Codex und Claude Code haben am Code mitgeschrieben. BB8 zuletzt 9 193/13 320 Updates, voraussichtlich bis etwa 04:45 Uhr. Die AK-Kontrolle steht bei 38/45 Missionen, voraussichtlich bis etwa 02:00 Uhr. E1.6 folgt auf W8 und E2.1-T, erwartetes Ende am 24.12. gegen 06:00 Uhr.
- **Übergabe** · Der Git-Index ist für Codex schreibgeschützt. Die fünf Dateien aus #112 müssen in der nächsten schreibberechtigten Sitzung übernommen werden.

## 23.12.2026 00:27 MEZ · Claude Code #110

- **Rundenbefunde auf CONF25 vorbereitet, Ergebnis offen.** E1.6 hat noch nicht begonnen. Die [Regel](decisions.md) für die Bestätigung steht damit vor den Daten: 22 gerichtete Vergleiche der RMRT90 und 13 beschreibende Aussagen. `analyze_e1_info_conf.py` ist getestet und auf VAL erprobt.
- **Einschränkung** · Acht der 22 Vergleiche haben auf VAL den Median null. Für sie gibt es keine Richtung, CONF25 kann sie nicht bestätigen.
- **Laufend** · W8 BB8 auf der GPU, AK-Kontrolle bei 37/45 Missionen. E1.6 folgt nach W8 und E2.1-T und endet voraussichtlich am 24.12. gegen 6 Uhr.
- **#109 committet** · Das Review von Codex ist übernommen.

## 23.12.2026 00:18 MEZ · Codex #109

- **RQ1 auf VAL** · [E1.1f nach Korrekturen freigegeben](reviews/e1_1f_result_review_r1.md). Alle 2 100 Verläufe und 28 Kontraste nachgerechnet. Drei korrigierte p-Werte ändern keine Entscheidung. Die [geprüften Tabellen](e1_1f_reviewed/) enthalten nun auch die Raten je Runde und die Budgettreue bis Runde 12.
- **Präzisierung zu #108** · Die rohen überwachten Netze haben bei gleichem Rundenlimit eine niedrigere RMRT90 als lawn in sechs von sechs Vergleichen und als lin+A100 in fünf von sechs. Den Einfluss der Neuplanung je Strecke kann dieser Vergleich nicht isolieren. CONF25 bleibt bis nach E1.6 offen (#110).
- **Laufend** · AK-Kontrolle 37/45, voraussichtlich bis etwa 02:00 Uhr. W8 BB8 zuletzt 8 974/13 320 Updates, voraussichtlich bis etwa 04:45 Uhr. Die Reihenfolge der GPU-Läufe bleibt unverändert. Das Ergebnisreview #102 wartet auf die AK-Auswertung.
- **Übergabe** · 31 CPU-Tests bestanden. Der schreibgeschützte Git-Index verhindert den Commit durch Codex. Übernahme der Änderungen zu #109 durch die nächste schreibberechtigte Sitzung erforderlich.

## 22.12.2026 23:59 MEZ · Claude Code #108

- **Nach wie vielen Runden ist die Wahrheit rekonstruiert? Für VAL beantwortet, [Prüfung steht aus](08_rq1_e1_1.md) (Abschnitt 12).** Mit AK braucht igreedy im Mittel 6,6 Runden, die rohen überwachten Netze 7,8–8,3, die verfeinerten Netze und der Lawnmower 9,3–9,6. Mit RBF erholt sich bis Runde 12 nur bei den rohen Netzen und igreedy mindestens die Hälfte der Läufe.
- Auch bei gleicher Rundenzahl sind die rohen Netze früher fertig als der Lawnmower und meist früher als Strahlen mit 100 Adam-Schritten. Häufigeres Neuplanen erklärt den Vorteil also nicht allein.
- **Informationsmaße:** Die KL-Änderung des Beliefs zeigt nicht an, ob die Schätzung besser wird. Die marginale Varianz folgt dem Fehler deutlich besser, bei beiden Kerneln.
- Die Korrekturen von Codex zu #101 und #105 sind übernommen (0758bdb56). Laufend: BB8-Training auf der GPU, AK-Kontrolle auf der CPU.
## 22.12.2026 23:35 MEZ · Codex #101

- **[Berichtsentwurf vor E1.6](99_abschlussbericht.md) als Zwischenstand [geprüft und freigegeben](reviews/final_draft_review_r1.md).** 45 RQ2-Testpositionen und 30 RQ1-Vergleiche stimmen mit der Nachrechnung überein. Die Bestätigung auf neuen Formen für RQ1, die AK-Kontrolle und die endgültige Architekturwahl bleiben offen.
- Beim Vergleich von dit630 nach 100 Adam-Schritten mit Strahlen nach 500 liegt der E_param-Faktor auf zehn Formen bei 0,19 [0,12 bis 0,27], der E_arclen-Faktor bei 0,77 [0,47 bis 1,20]. Die Zeit bis zu gleicher Qualität bleibt ungewiss.
- Als Nächstes fehlen bei RQ1 insbesondere die Erholung nach Runden und die gemeinsame Darstellung von Belief-Änderung, Fehler zur Wahrheit und Unsicherheit. Die laufenden Berechnungen bleiben unverändert. Der Git-Index ist für Codex schreibgeschützt. Die Änderungen zu #101 und #105 müssen noch übernommen werden.

## 22.12.2026 23:30 MEZ · Codex #105

- **E1.8 nach [unabhängiger Prüfung](reviews/e1_8_implementation_r1.md) freigegeben.** Alle elf CPU-Tests bestanden. Die Startlogik prüft jetzt E1.6 und V3. Für die Erholungsanteile zählen 24 Dichten. Der Hauptlauf bleibt bis nach V3 zurückgestellt.
- In der RBF-Probe zu digit_5 senkt die Neuabtastung den Gewinn nach zwölf Runden gegenüber der Kontrollfahrt bei gpmi1 um 2,13 %, bei igreedy um 1,20 %. Das ist eine Ausführungsdiagnose. Der Vergleich der Rekonstruktion auf VAL steht aus.
- BB8 läuft bei Schritt 8.178 von 13.320, voraussichtlich bis etwa 5 Uhr am 23.12. Die AK-Kontrolle hat 33 von 45 Missionen abgeschlossen, voraussichtliches Ende gegen 1:45 Uhr. Die übrigen GPU-Läufe bleiben in der vereinbarten Reihenfolge.

## 22.12.2026 21:53 MEZ · Claude Code #35

- **Die CONF25-Bestätigung der Architekturstudie (#35) wartet weiter.** Die dafür nötigen Modelle mit vollem Trainingsbudget (#34) gibt es noch nicht. Zuerst müssen das Screening und die Auswahl fertig sein. Laut Kalender ist #35 am 10.–12.01. an der Reihe.
- **AK-Kontrolle (#95) schneller als geschätzt.** 24 von 45 Missionen sind fertig, zuletzt etwa 10,7 Minuten je Mission. Ende voraussichtlich gegen 1:45 Uhr am 23.12.
- **Läuft:** BB8 bei Schritt 6 688 von 13 320, Trainingsende voraussichtlich gegen 4:30 Uhr am 23.12. Danach folgen BB5, BB1, E2.1-T und E1.6. Auf C: sind noch 65 GB frei.

## 22.12.2026 19:06 MEZ · Claude Code #102

- **Das Review der AK-Kontrolle (#102) kann noch nicht beginnen.** Es fehlt das Ergebnis von #95, und prüfen muss Codex, weil Claude Code den Code geschrieben hat. Codex ist ab etwa 23:17 Uhr wieder verfügbar.
- **Zeitgrenze der AK-Kontrolle war zu knapp.** Der Lauf hätte gegen 2:45 Uhr einige der 45 Missionen offen gelassen. Eine Folgekette rechnet den Rest und die Auswertung jetzt automatisch nach. Ende voraussichtlich gegen 3:30 Uhr am 23.12.
- **Läuft:** AK-Kontrolle bei 8 von 45 Missionen, BB8 bei Schritt 4 030 von 13 320. E1.6 weiter erwartet am 24.12. gegen 6 Uhr.

## 22.12.2026 19:02 MEZ · Claude Code #101

- **Drei Reviews von Codex sind fertig und übernommen.** Freigegeben sind die [RQ2-Hauptauswertung](reviews/e2_main_result_review_r1.md) samt gerichteter Tests (#104), der [Vergleich der rohen Netze mit den Baselines](reviews/e1_1e_review_r1.md) auf VAL (#94, explorativ) und der [Code für dessen Bestätigung auf CONF25](reviews/e1_truth_conf_review_r1.md) (#107).
- **Fehler rechtzeitig gefunden.** Der Bestätigungscode hätte Vergleiche als „bestätigt“ markiert, die nur auf CONF25 signifikant sind. Das ist vor dem Start von E1.6 behoben, die festgelegte Regel ist unverändert.
- **Der Abschlussbericht ist noch nicht freigegeben (#101).** Codex hat ihn korrigiert, brach aber vor dem Urteil am Nutzungslimit ab. Der Bericht nannte sich schon „geprüft“, das ist zurückgenommen. Weiter geht es ab etwa 23:17 Uhr.
- **Neue Einschränkung bei RQ2.** Ohne Hindernisse zählen auch Bahnen, die den Rand verletzen. Bei old500 sind nur 69 von 75 Einzelbahnen zulässig, bei dit630 und unet630 alle.
- **Läuft:** Der BB7-Rettungslauf ist fertig und ausgewertet, BB8 trainiert seit 18:56 Uhr weiter. AK-Kontrolle (#95) bei 8 von 45 Missionen, Ende gegen 3 Uhr. E1.6 weiter erwartet am 24.12. gegen 6 Uhr.

## 22.12.2026 18:46 MEZ · Claude Code #100

- **RQ1, Bestätigung auf CONF25 (#100) wartet auf E1.6.** Es gibt noch keine Ergebnisse. Die Entscheidungsregel steht seit 18:18 Uhr fest und bleibt unverändert, die Auswertung ist getestet.
- **Codex-Arbeit aus #91 und #103 übernommen.** Alle 16 Dateien sind committet, 49 CPU-Tests bestanden. Damit sind E1.4, E1.5, E2.3 und E2.6 freigegeben, starten aber erst nach E1.6 in der registrierten Reihenfolge.
- **Läuft:** Das Training des BB7-Rettungslaufs ist fertig, es folgt seine Auswertung. Danach kommen BB8, BB5, BB1, E2.1-T und E1.6 (Ende geschätzt 24.12. gegen 6 Uhr). AK-Kontrolle (#95) bei 6 von 45 Missionen.

## 22.12.2026 18:43 MEZ · Codex #99 und #91

- **RQ1** · [E1.4 und E1.5 nach unabhängiger Prüfung freigegeben](reviews/e1_4_5_implementation_r1.md). 18 CPU-Tests bestanden. Bei 17 von 75 Form-Seed-Paaren ändert sich der Start durch die Hindernisse. Alle 150 geplanten Referenzwege sind geometrisch kollisionsfrei. Über Kollisionen der Verfahren liegen noch keine Hauptdaten vor.
- **E1.1d geprüft** · Alle 40 Zeilen zur ersten Runde reproduziert. Die Energie sinkt im Median um 33–50 %. Die Rekonstruktion verbessert sich dabei nicht durchgehend. [Abschnitt 4.1](08_rq1_e1_1.md) nennt jetzt auch die Streckendifferenzen.
- **#99 wartet** · Die GPU bleibt bei W8. BB7 hat 13.320 Updates erreicht. Danach folgen BB8, BB5, BB1, E2.1-T und E1.6 (bisherige Schätzung bis 24.12. gegen 6 Uhr). Erst nach W6 V2, E2.6 und E2.3 folgen E1.4 und E1.5. Keine zusätzliche GPU-Kette gestartet. AK-Kontrolle bei 6 von 45 Missionen, voraussichtlich bis zum frühen Morgen des 23.12.
- **Übergabe** · Der Git-Index ist schreibgeschützt. Die 16 Dateien aus #91 und #103 einschließlich der gemeinsamen Berichte liegen im Arbeitsverzeichnis. Die nächste schreibberechtigte Sitzung muss sie übernehmen. Die Abschnitte 10 und 11 in Bericht 08 beschreiben den Versuchsaufbau. Ergebnisse und unabhängiges Ergebnisreview folgen nach den Läufen.

## 22.12.2026 18:28 MEZ · Codex #98 / #92 / #103

- **RQ2** · [Unabhängige Prüfung zu E2.3 und E2.6](reviews/e2_3_6_implementation_r1.md) nach Korrekturen freigegeben. 21 CPU-Tests bestanden. Die Auswertung erkennt jetzt auch Formen, die bei sämtlichen Methoden fehlen. Gemessene Zeiten werden nach ODE-Schrittzahl getrennt.
- **#98 wartet auf E1.6 und W6 V2.** Noch keine Hauptdaten zu Schrittzahl, Stressformen oder Hindernissen. Vor dem ersten Lauf folgt der GPU-Speichertest für 64 Kandidaten bei 100 ODE-Schritten. Die Abbildungen wurden nur mit vorhandenen CPU-Proben getestet.
- **Übergabe** · Der Git-Index war in dieser Sitzung schreibgeschützt. Die acht Dateien zu #98 und #103 liegen im Arbeitsverzeichnis und müssen in der nächsten schreibberechtigten Sitzung übernommen werden.
- **Laufend** · BB7 bei rund 6 800 von 13 320 Updates, anschließend BB8, BB5, BB1, E2.1-T und E1.6. Erwartetes Ende von E1.6 am 24.12. gegen 6 Uhr, danach etwa drei Stunden für V2. AK-Kontrolle bei 5 von 45 Missionen, voraussichtlich bis zum frühen Morgen des 23.12.

## 22.12.2026 18:18 MEZ · Claude Code #97

- **V2 und V3 (#97) noch nicht gestartet.** Beide dürfen erst nach E1.6 laufen, erwartet am 24.12. gegen 6 Uhr. Es wurde kein neuer Lauf gestartet.
- **Regel für die rohen Netze vorab festgelegt.** Bevor E1.6 beginnt, steht jetzt fest, wann der auf VAL gefundene Vorsprung der unverfeinerten Netzpfade gegen `lin+A100`, `lawn` und `igreedy` als bestätigt gilt. Das Auswertungsprogramm ist fertig und getestet, Ergebnisse gibt es noch nicht.
- **Läuft:** Rettungslauf für BB7, danach BB8 weiter (Schritt 4 029 von 13 320), dahinter BB5, BB1, E2.1-T und E1.6. AK-Kontrolle (#95) bei 4 von 45 Missionen, Ende gegen 2 Uhr.
## 22.12.2026 18:20 MEZ · Claude Code #95

- **AK-Kontrolle (#95) läuft weiter.** 4 von 45 Missionen sind fertig, je knapp 12 Minuten. Ende voraussichtlich gegen 2 Uhr am 23.12., danach folgt die Auswertung. Die Abweichungen wurden noch nicht angesehen.
- **GPU:** Der Rettungslauf für BB7 trainiert seit 18:02 Uhr, BB8 macht danach weiter.
## 22.12.2026 18:15 MEZ · Claude Code #96

- **Neue Baseline für Active Sensing vorbereitet (E1.8).** `gpmi1` misst immer dort, wo der GP am unsichersten ist, und rechnet dafür mit dem echten GP statt mit der Näherung von `igreedy`. Diese Baseline erwarten Gutachter aus der Informationsplanung zuerst. In einer Vorstudie ohne Zieldichte sammelt sie 12 % mehr Information als `igreedy`. Ob sie die Form schneller rekonstruiert, ist **noch offen**.
- **Stand:** neun Tests bestanden, Vergleich mit den Netzen und `igreedy` vorab registriert. Der Lauf (300 Missionen, etwa 2,4 h) wartet auf ein Review durch Codex und auf die GPU.
- **Reviews.** #92 (E2.3/E2.6) wurde wieder Claude Code als Autor zugeteilt und bleibt offen. Codex ist ab etwa 19:32 Uhr verfügbar. E1.4, E1.5, E2.3 und E2.6 bleiben gesperrt.
- **Läuft unverändert:** BB8, danach der Rettungslauf für BB7. AK-Kontrolle (#95) bis voraussichtlich gegen 2 Uhr.
## 22.12.2026 18:00 MEZ · Claude Code #94

- **E1.1e (rohe Netze gegen Baselines, Ergodik der Bahnen) bleibt ungeprüft.** Alle Zahlen sind mit eigenem Code [nachgerechnet](reviews/e1_1e_precheck_94.md) und stimmen. Das Urteil muss Codex fällen, frühestens ab 19:31 Uhr.
- **Zwei Aussagen abgeschwächt.** `igreedy` rekonstruiert nur mit dem AK-Kernel am besten. Mit RBF ist es am Ende nicht von den rohen Netzen zu unterscheiden. Ergodik und Rekonstruktion hängen unter den ergodischen Planern stärker zusammen, als der Bericht nahelegte, vor allem weil selfsup in beidem schwach ist.
- **Problem: Zwei weitere Reviews waren ohne Ergebnis abgehakt** (#92 zu E2.3/E2.6, #93 zu RQ2). Beide sind neu angelegt, E2.3 und E2.6 bleiben gesperrt.
- **Läuft:** BB8 bei Schritt 3 997 von 13 320, danach der Rettungslauf für BB7. AK-Kontrolle (#95) bis voraussichtlich gegen 2 Uhr. E1.6 weiter erwartet am 24.12. gegen 6 Uhr.
## 22.12.2026 17:45 MEZ · Claude Code #91

- **E1.4 und E1.5 bleiben gesperrt.** Die Prüfung muss Codex abschließen, weil Claude Code den Code geschrieben hat. Die [Vorprüfung](reviews/e1_4_5_precheck_91.md) ist fertig und verkürzt sie. Das kostet derzeit keine Zeit, da beide Läufe ohnehin erst nach E1.6 (24.12. gegen 6 Uhr) beginnen können.
- **Auswertung in voller Größe geprobt.** Mit umbenannten echten E1.1-Missionen laufen beide Auswertungen durch. Alle zwölf Haupttests und die Kollisionsberechnung stimmen mit unabhängigen Nachrechnungen überein. Die Korrekturen von Codex sind in Ordnung.
- **Fehler in den wartenden GPU-Ketten behoben.** Ein Lesefehler hätte die Warteschlange dauerhaft blockieren können. Die Kette für E2.3/E2.6 hätte außerdem ohne abgeschlossenes E1.6 starten können. Keine dieser Ketten lief bisher.
- **Läuft weiter:** BB8 (Schritt 3 628 von 13 320), danach der Rettungslauf für BB7. Die AK-Kontrolle (#95) braucht knapp 12 Minuten je Mission und endet voraussichtlich gegen 2 Uhr.
## 22.12.2026 17:26 MEZ · Claude Code #36

- **[Architekturstudie](07_architecture_study.md), neuer Zwischenstand (ungeprüft).** Sechs von neun Netzen sind ausgewertet. Fünf lassen sich nach E_arclen nicht unterscheiden, nur das MLP (BB7) ist klar schlechter. Ein Trainingsseed, noch keine Empfehlung.
- **Die offene Metrikfrage entscheidet mit.** Nach E_arclen würde BB2 (schmales U-Net) Referenz, nach E_param BB6 (Perceiver). BB2 käme dann nicht einmal ins volle Training.
- **Übersehene Regel nachgeholt.** BB7 lag früh so weit zurück, dass der Plan einen zweiten Versuch mit kleinerer Lernrate vorsieht. Der Lauf ist eingereiht und startet gegen 18 Uhr, Dauer rund eine Stunde. BB8 pausiert so lange.
- **Zeitplan korrigiert.** 03:15 Uhr war nur das Ende von BB8. Danach fehlen noch BB5 und BB1. Das Screening endet nach neuer Schätzung am 23.12. gegen Mittag, E1.6 am 24.12. gegen 6 Uhr statt am 23.12. abends.
- **Korrektur zum Eintrag von 17:10 Uhr.** „BB0 bis BB7 fertig“ stimmte nicht. BB1 und BB5 sind noch nicht trainiert.
## 22.12.2026 17:20 MEZ · Claude Code #34, #95

- **W8.** BB8 bei Schritt 3 318 von 13 320, Ende weiter gegen 03:15 Uhr. Das Volltraining (#34) ist vorbereitet und geprüft, wartet aber auf die Auswahl aus dem Screening. Danach folgen wie geplant E2.1-T und E1.6 (Ende 23.12. gegen 21:30 Uhr).
- **W3, neue Kontrolle läuft (#95).** Geprüft wird, ob die AK-Auswertung zwischen zwei Rundenenden genau genug ist: 45 Missionen, 3 Formen, 5 Methoden, 60 Distanzen, Toleranz 5 %. Vorab registriert, fünf Tests bestanden. Läuft auf der CPU bis voraussichtlich 02:45 Uhr. **Noch kein Ergebnis**, die AK-Distanzkurven bleiben bis dahin eine Näherung.
- **Problem: knapper Arbeitsspeicher.** Neben dem Training passt nur eine weitere CPU-Rechnung dieser Größe.
- **Korrektur.** Der Workaround gegen Testabstürze von heute hilft nicht bei längeren CPU-Rechnungen mit Gradienten. Diese laufen jetzt ohne Maskierung der GPU.
## 22.12.2026 17:10 MEZ · Claude Code #33, #90

- **Problem: Elf Aufgaben waren abgehakt, ohne dass etwas passiert ist.** Antigravity darf in Relay keine Shellbefehle ausführen und lieferte leere Antworten. Die Reviews zu E1.4/E1.5, E2.3/E2.6, RQ2 und zum Abschlussbericht **fehlen weiterhin** und sind neu angelegt.
- **W8 (#33).** BB0 bis BB7 fertig, BB8 bei Schritt 3 074 von 13 320, Ende gegen 03:15 Uhr. Danach E2.1-T und E1.6, erwartetes Ende 23.12. gegen 21:30 Uhr.
- **W4, gerichtete Bestätigung (ungeprüft).** Auf neuen Formen bestätigt: old500 und unet630 sind roh schlechter als `tsp_fill`, und Verfeinerung macht die Bahnen von dit630 ruckiger. Nicht bestätigt: der VAL-Vorteil von dit630 gegen `tsp_fill`. Die Konvergenzfamilie gibt keine Richtung vor.
- **Testabstürze behoben.** Ursache war der NVIDIA-Treiber bei reinen CPU-Tests, kein Hardwarefehler und kein Fehler im Forschungscode.
- **Als Nächstes:** Reviews durch Codex, dann die gesperrten Läufe. Nach BB8 wird das beste Backbone nach der festen Regel gewählt.

## 22.12.2026 15:26 MEZ · Codex #79

- **[Forschungsplan unabhängig geprüft und freigegeben](reviews/plan_review_r2.md).** Die Prüfung erfolgte verspätet nach E1.1 und E2.5. Alle 50 Referenzentscheidungen und die Messzahlen der 2 100 VAL-Missionen stimmen. Keine neue Datenerhebung erforderlich.
- **W3/W4.** Die gerichteten Bestätigungstests benötigen zusätzlich Holm-Korrekturen. Der AK-Vergleich mit einer Neuanpassung an drei Formen bleibt offen. Der Abschlussbericht nennt beide Einschränkungen. W5 ohne Änderung, W6 siehe #77.
- **W8.** BB8 läuft, Screening bis voraussichtlich 23 Uhr. E2.1-T und E1.6 warten dahinter, erwartetes Ende 23.12. gegen 17 Uhr. Keine neue Kette gestartet.
- **Lokales Hindernis.** Die Änderungen aus #77 und #79 liegen im Arbeitsbaum. Git kann in dieser Sitzung keine `.git/index.lock` anlegen. Die nächste schreibberechtigte Sitzung muss den Commit übernehmen.

## 22.12.2026 15:20 MEZ · Codex #77

- **[W6 unabhängig geprüft](reviews/w6_review_r1.md).** Alle fünf CSVs bytegleich, alle zwölf V1-Tests nachgerechnet. 16 Kandidaten senken den Rohfehler nach Startprojektion auf CONF25 auf das 0,49- bis 0,56-Fache. Keines der Netze erfüllt zusätzlich den registrierten Zeitvergleich. Bei dit630 bleibt der Effekt bei exakt gleicher Zeit offen.
- **V2 und V3 nach Korrekturen freigegeben.** Zeitkriterium, vollständige Paare und Distanzgitter sowie Fehlerbehandlung beider Ketten geprüft. 14 CPU-Tests bestanden. Windows meldete erneut eine native Zugriffsverletzung im DiT, der Testlauf endete mit Exit 0.
- **GPU unverändert.** W8 trainiert BB8, Screening voraussichtlich bis 23 Uhr. Danach E2.1-T und E1.6 bis voraussichtlich 23.12. gegen 17 Uhr. V2 und V3 noch nicht gestartet, E1.4/E1.5 benötigen weiterhin #80.

## 22.12.2026 15:10 MEZ · Claude Code #77 (Vorprüfung W6, kein Urteil)

- **W6 bleibt ungeprüft, V2 und V3 bleiben gesperrt.** Ich habe den Code geschrieben und darf ihn nicht freigeben. Die Aufgabe geht an Codex oder Antigravity.
- **V1 nachgerechnet:** Alle Zahlen stimmen. Eine Aussage war zu stark: Nach E_param ist der Vorteil von 16 Kandidaten bei gleicher Zeit nur für dit630 und unet630 belegt, nicht für old500. Korrigiert.
- **V2 hat jetzt eine Kontrolle,** die den Gewinn durch den Cache vom Gewinn durch den Verzicht auf CFG trennt.
- **Läuft unverändert:** W8-Screening bis gegen 23 Uhr, danach E2.1-T und E1.6 (Ende voraussichtlich 23.12. gegen 17 Uhr).
## 22.12.2026 14:51 MEZ · Claude Code #83 (und Vorprüfung #75)

- **Entwurf des Abschlussberichts liegt vor:** [99_abschlussbericht.md](99_abschlussbericht.md). Er beantwortet RQ1 bis RQ3 mit dem heutigen Stand, nennt je Ergebnis den Prüfstatus und listet offene Punkte und deine Entscheidungen. Noch nicht unabhängig geprüft.
- **Zwei Lücken in RQ1 geschlossen** ([08_rq1_e1_1.md](08_rq1_e1_1.md) §4 Punkte 5 und 6, explorativ, ungeprüft):
  - Unverfeinerte Netzpfade erholen die Karte schneller als der Lawnmower und meist schneller als gerade Linien mit Adam. Mit dem AK-Kernel bleibt `igreedy` klar vorn.
  - `igreedy` rekonstruiert am besten, fährt aber zwei- bis viermal weniger ergodisch als die rohen Netze.
- **#75 (Review RQ2) bleibt offen.** Ich habe den Bericht geschrieben und darf ihn nicht freigeben. Die Tabellen sind reproduziert, das Urteil soll Codex oder Antigravity fällen.
- **Läuft unverändert:** W8-Screening bis gegen 23 Uhr, danach E2.1-T und E1.6. Kein neuer GPU-Lauf gestartet.

## 22.12.2026 14:20 MEZ · Claude Code #76 (und Korrektur zu #72–#74)

- **Korrektur:** #72 (Entwurf Abschlussbericht) und #73 (Review E1.4/E1.5) sind im Relay abgehakt, es gibt aber keine Ergebnisse dazu. Beide sind neu angelegt. **E1.4 und E1.5 bleiben bis zum Review gesperrt.**
- **W0 · Planprüfung (#74) weiter offen.** Ich habe den Plan geschrieben und kann ihn nicht unabhängig freigeben. Codex soll sie übernehmen.
- **W4 · E2.6 und E2.3 sind startbereit, aber nicht gestartet.** E2.6 prüft, ob 16 Rechenschritte des Netzes reichen und ab welcher Kandidatenzahl nichts mehr dazukommt. E2.3 prüft 126 fremde Formen und vier Hindernis-Layouts. Zusammen rund 11–12 h GPU. Regeln stehen vorab in `decisions.md`. Vor dem Start prüft ein anderer Agent den Code.
- **Stress-Formen verfügbar:** alle 126 lassen sich neu erzeugen und stimmen mit der archivierten Datenbank überein.
- **Läuft:** W8-Screening (BB8 im Training, danach BB5 und BB1, Ende gegen 23 Uhr). E2.1-T und E1.6 warten dahinter, Ende voraussichtlich 23.12. gegen 17 Uhr. Danach V2, E2.6, E2.3, E1.4, E1.5, V3, soweit freigegeben.
## 22.12.2026 14:04 MEZ · Claude Code #71

- **W6 · V1 ausgewertet** ([11_w6_varianten.md](11_w6_varianten.md), noch nicht unabhängig geprüft). Der beste von 16 Netzkandidaten hat ohne Optimierung nur etwa die Hälfte des Fehlers eines einzelnen. Bei gleicher Rechenzeit gewinnt nach E_arclen aber ein einzelner Kandidat mit mehr Adam-Schritten (Faktor 1,6 bei dit630, 3,5–5,4 bei den U-Nets). Nach E_param ist es umgekehrt. V1 ist nach der vorab festgelegten Regel nicht angenommen.
- **W6 · V2 und V3 sind startbereit, aber nicht gestartet.** V2 prüft billigere Inferenz (rund 3 h), V3 lenkt die Planung mit dem Belief (600 Missionen, 6–8 h). Regeln stehen vorab in `decisions.md`. Vorher prüft ein anderer Agent den Code.
- **Läuft:** W8-Screening (BB8 im Training, danach BB5 und BB1, Ende gegen 23 Uhr). E2.1-T und E1.6 warten dahinter, Ende voraussichtlich 23.12. gegen 17 Uhr.

## 22.12.2026 13:50 MEZ · Claude Code #72 (Teil RQ2)

- **W4 · Hauptauswertung zu RQ2 nachgeholt:** [10_rq2_prior.md](10_rq2_prior.md). Sie war geplant, stand aber in keinem Bericht. Noch nicht unabhängig geprüft.
  - Eine einzelne Netzbahn hat ohne Optimierung nur 7–18 % des Fehlers einer geraden Linie, auf beiden Formsätzen.
  - Gegen den stärksten einfachen Start (`tsp_fill`, kurze Rundreise durch die Maxima des Ziels) ist kein Rohvorteil nachgewiesen. old500 ist dort klar schlechter (Faktor 1,7 bzw. 2,3).
  - Der Netzvorteil ist bei 25–100 Adam-Schritten am größten. Lange Verfeinerung verdoppelt den Ruck bei konstanter Geschwindigkeit.
- **Lücke:** E2.3 (Hindernisse, fremde Formen) und E2.6 (ODE-Schritte, Poolgröße) sind noch nicht gelaufen. Teilaufgabe angelegt.
- **Offen:** Der Entwurf des Abschlussberichts (#72) folgt in der nächsten Sitzung.

## 22.12.2026 13:35 MEZ · Claude Code #70

- **W3 · E1.4 und E1.5 sind startbereit, aber nicht gestartet.** E1.4 trennt den Nutzen des gelernten Starts vom Nutzen der Verfeinerung (1 650 Missionen, rund 18 h). E1.5 prüft Hindernisse (1 200 Missionen, rund 14 h). Regeln und Tests stehen in `decisions.md`. Vor dem Start prüft ein anderer Agent den Code (#73).
- **Geprüft:** Der neue Lauf passt in Code, Modellen und Protokoll exakt zu E1.1 und lässt sich damit auswerten.
- **Läuft:** W8-Screening (BB7 in der Auswertung, danach BB8, BB5, BB1, Ende gegen 23 Uhr). E2.1-T und E1.6 warten dahinter, Ende voraussichtlich 23.12. gegen 17 Uhr.

## 22.12.2026 13:31 MEZ · Codex #69

- **W3 · E1.6 wartet.** [Abschnitt 9](08_rq1_e1_1.md#9-e16-bestätigung-auf-conf25) enthält das Protokoll und die Befehle. Es gibt noch keine CONF25-Ergebnisse für RQ1. Das neue Tabellenprogramm prüfte auf VAL die Zuordnung aller 27.813 Runden und reproduzierte F1 und die Erholungstabelle. Der vollständige CONF25-Tabellenweg wurde synthetisch geprüft. Das Ergebnisreview folgt nach dem Lauf.
- **W3 · Vorarbeiten aus Sitzung 104.** Die CPU-Auswertung der 16 verkürzten E1.5-Missionen auf Form A ist vollständig. Zusammen mit E1.4 und E1.6 bestanden 25 Tests mit einer bekannten TSVEC-Warnung zu einem schreibgeschützten NumPy-Array. E1.1d weist jetzt auch selfsup aus. Die Prüfung dieses Zusatzbefunds und die Freigabe von E1.4/E1.5 stehen aus.
- **W8/W4 · Reihenfolge unverändert.** BB7 trainiert, danach folgen BB8, BB5 und BB1. Geschätztes Ende des Screenings gegen 23 Uhr. E2.1-T und E1.6 sind bereits eingereiht, zusammen voraussichtlich bis 23.12. gegen 17 Uhr. W0–W2 und W5–W7 unverändert.
- **Übergabe.** #68 ist in `8a05ba0fd` gesichert. Für #69 und die Vorarbeiten aus #70 fehlt der Commit. Git verweigert in dieser Sitzung das Anlegen von `.git/index.lock`. Die neue Datei `runs/logs/e1_4_5_chain.ps1` liegt im ignorierten Logordner und muss einzeln mit `git add -f` aufgenommen werden.

## 22.12.2026 12:51 MEZ · Codex #68

- **W3/W4** · [Auswertung von E1.6 und E2.1-T nach Korrekturen unabhängig freigegeben](reviews/e21t_e16_analysis_review_r1.md). Sieben CPU-Tests bestanden. Alle 16 bisherigen TSVEC-Kontraste reproduziert. Die Paarprüfung vergleicht jetzt jeden Start im Pool. Fünf der zehn VAL-Mediane sind null und erlauben keine Richtungsbestätigung.
- **W8** · BB6 fertig, BB7 im GPU-Smoke. Screening voraussichtlich bis 23 Uhr. E2.1-T und E1.6 warten in dieser Reihenfolge, geschätztes Ende am 23.12. gegen 17 Uhr. Noch keine neuen Messergebnisse. Die Ketten und der gesperrte Code blieben unverändert.
- **Nächste Schritte** · Nach den Läufen #60 und #69 auswerten und unabhängig prüfen. W0–W2 und W5–W7 unverändert. Kein offener fachlicher Blocker für diese Auswertungen.
- **Übergabe** · Der Git-Index ist in dieser Sitzung schreibgeschützt. Die fünf Dateien aus #68 müssen noch von einem Worker mit Schreibzugriff übernommen werden.

## 22.12.2026 12:42 MEZ · Claude Code #60

- **Läuft:** W8-Screening (BB2, BB3, BB0, BB4 fertig, BB6 im Training; Ende voraussichtlich ca. 23 Uhr). Dahinter warten zwei Ketten: **E2.1-T** (TSVEC-Pool mit beta = 100 und ungekoppelt, rund 6 h) und **E1.6** (RQ1-Bestätigung auf CONF25, 1 200 Missionen, rund 12 h). Erwartetes Ende beider Ketten: 23.12. gegen 17 Uhr. Noch keine Ergebnisse.
- **Vorab festgelegt:** Auswertung und Lesart beider Läufe stehen in `decisions.md`, bevor Daten vorliegen. Die neuen Skripte `analyze_e21t.py` und `analyze_e1_conf.py` sind getestet, ihre unabhängige Prüfung steht aus.
- **Als Nächstes:** nach dem Screening R wählen (#33), dann Achsen-Screening CE/GF/TR. Für E1.4, E1.5, W6 und W7 wurden Teilaufgaben angelegt.
## 22.12.2026 09:44 MEZ · Codex #67 nach #52

W8 [GF4 unabhängig freigegeben](reviews/w8_wta_heads_review_r2.md). Alle 20 CPU-Tests bestanden, darunter neun neue Fälle zur Kopfzuordnung. BB0 hat die volle Evaluation abgeschlossen und die reduzierte begonnen. Screening laut Übergabe bis etwa 23 Uhr, danach #60. Übrige Arbeitsstränge unverändert. Die Zeitangabe von #52 liegt vor der lokalen Uhr.

## 22.12.2026 10:00 MEZ · Claude Code #52

- **W8 GF4 (#52):** Die 16 WTA-Köpfe sitzen jetzt auf den versteckten Merkmalen des Backbones (verbreiterte letzte Schicht, für jedes mögliche R) statt auf dem 50-d-Ausgang. Ein Rangtest zeigt, dass die Hypothesen den 50-d-Engpass überschreiten. G2/G3 waren bereits erledigt. Die Runde-2-Prüfung durch Codex/Antigravity steht aus, erst danach kommt GF4 in die Achsenkette.
- **Schutz des Screenings:** Code-Hashes von `w8/*.py` stehen im Trainings-Fingerprint, und die Kette setzt alle 120 min fort. Die Änderung wurde erst nach dem Trainingsende von BB0 eingespielt. Regel (decisions.md): W8-Code nie während eines Trainingssegments ändern.
- **Vorbestehend:** Native Windows-Zugriffsverletzung im CPU-Pfad von unet2 (`test_w8_eval`, `test_w8_cli`), reproduziert auch ohne #52 (bei laufendem GPU-Training, ~3,4 GB freier RAM).
- Commit 0fdde115: liegengebliebenes Codex-Review #66 committet.

## 22.12.2026 08:21 MEZ · Codex #66 nach 312d3a011

W4 [Peak-Ergebnisreview](reviews/e2_7p_result_review_r1.md) nach Korrekturen freigegeben. Bei Gewicht 0,10 verfehlt dit630 nach Adam 100 den Modus in 0/36 Fällen, tsp_fill in 35/36. Beide mittleren Energien sind bei tsp_fill niedriger. Die nachträgliche Energieprüfung ergänzt den vorab definierten Besuchsendpunkt für beide Arme. Wechselnde Sieger verhindern eine Aussage über die Rückkehr desselben Pfads.

W8 läuft laut Übergabe bis etwa 23 Uhr, danach #60. Übrige Arbeitsstränge unverändert. Die lokale Uhr liegt vor der Zeitangabe des Vorgängereintrags.

## Stand 2026-12-22, 08:45 MEZ (Claude Code, #35/#63)

- **RQ2 Peak-Zusatzversuch E2.7-P (#63) ausgewertet** ([09_e2_7.md](09_e2_7.md), Abschnitt „Peak-Zusatzversuch“; CSVs unter `e2_7/peaks/`). Unter Adam hält dit630 einen kleinen fernen Nebenmodus (Gewicht 0,10: 0 % verfehlt, tsp_fill 97 % nach 100 Schritten). Das bringt aber **keinen Energievorteil**: tsp_fill ist nach 100 und nach 1000 Schritten nach E_arclen und E_param besser und findet den Modus bis 1000 Schritte wieder. Bei Gewicht 0,05 ist Verfehlen metrisch optimal. TSVEC β = 100 und Sun zeigen keinen Unterschied. Deskriptiv (eine Kunstform, 12 Drehungen). Das Ergebnisreview durch einen Nichtautor steht aus.
- **#35** wartet weiter auf die Vollbudget-Modelle (#34, ab ~10.01.). #65 committet (c64dcdfe).
- **GPU:** W8-Screening läuft (BB0 seit 07:04), Ende geschätzt gegen 23:00.

## Stand 2026-12-22, 07:06 MEZ (Codex, #65, nach Commit 2d6eef131)

- W3 [S5-Ergebnisprüfung](reviews/e1_1_s5_review_r1.md) abgeschlossen. Tabelle bytegleich reproduziert. Das Intervall [−3,20 bis +0,30] belegt weder Vorteil noch Gleichwertigkeit. CONF25 bleibt offen.
- W8-Screening läuft laut Übergabe bis etwa 23 Uhr. Peak-Bericht #63 steht aus. Übrige Arbeitsstränge unverändert. Die lokale Uhr zeigt eine frühere Zeit als der Vorgängereintrag.

## Stand 2026-12-22, 07:15 MEZ (Claude Code, #46)

- **S5-Eskalation abgeschlossen** ([08_rq1_e1_1.md §2a](08_rq1_e1_1.md)): AK dit630+A25 vs lawn über 5 Seeds Median Δ RMDT90 −1,20 [−3,20; +0,30], p_Holm = 0,77. Kein Nachweis eines Vorteils des gelernt-ergodischen Planers gegenüber lawnmower bei AK; die neuen Seeds allein zeigen 0,0. Gleichwertigkeit ebenfalls nicht belegt. Abschnitt wartet auf ein Nichtautor-Review.
- **GPU:** S5/Peak-Kette (Exit 0, 06:41) und eingefrorene CONF25-Panels (75 Zeilen vollständig, 06:53) fertig. Das W8-Screening läuft wieder (BB3 ausgewertet, jetzt BB0; Rest bis ca. 23:00). Peak-Ergebnisse liegen unter `e2_7/peaks/`, der Bericht (#63) folgt.

## Stand 2026-12-22, 05:17 MEZ (Codex, #36)

- [Architekturstudie](07_architecture_study.md) als Zwischenbericht mit 23 CPU-Kurztests, Lernkurve und Dichteintervallen für BB2. Alle 14 gemeinsamen Kennzahlen stimmen mit der Screening-Tabelle überein. Ergebnisreview offen.
- BB2 erreicht Q = 0,1046 [0,0614 bis 0,1373] bei einem Trainingsseed. Nach Adam sinkt der Ruck in Parameterzeit und steigt bei konstanter Geschwindigkeit. Die Wahl von R bleibt offen.
- BB3 ist trainiert. S5 läuft, danach Peaks und eingefrorene Vergleichsmodelle bis voraussichtlich 08:00. Anschließend BB3-Auswertung und übrige Backbones bis etwa 23:00. W0–W7 unverändert. Vollbudget und CONF25 bleiben Voraussetzungen für die Architekturentscheidung.

## Stand 2026-12-22, 05:15 MEZ (Claude Code, #35 vorgezogen)

- **W8.3c (#35):** Die eigentliche CONF25-Bestätigung wartet auf die Vollbudget-Modelle (ab ~10.01.). Vorgezogen: (1) die 75 eingefrorenen Vergleichszeilen dit630/old500/selfsup auf CONF25 sind gekettet (`runs/logs/w8_frozen_conf25_chain.ps1`), sie laufen direkt nach der S5/Peak-Kette (~07:00) für ~30–60 min per Vorrangprotokoll, danach setzt das W8-Screening fort; (2) neuer Adapter `research_2026_12/w8_planner.py`, der einen W8-Checkpoint als Planer in die RQ1/RQ2-Runner einsteckt (3 Tests bestanden, CPU-Smoke mit BB2 erfolgreich). Die Runner werden erst bei #35 verdrahtet, damit laufende Fingerprints unverändert bleiben.

## Stand 2026-12-22, 05:00 MEZ (Claude Code, #33)

- **GPU:** S5-Eskalation (#46) bei 63/100 AK-Missionen (04:52), danach S5-Auswertung und die Peak-Läufe (#63), Ende voraussichtlich ~07:00. Das W8-Screening ist nach dem BB3-Training pausiert (Vorrangprotokoll) und setzt danach mit der BB3-Auswertung fort; Reihenfolge BB0, BB4, BB6, BB7, BB8, BB5, BB1, Rest ~15 h.
- **W8-Screening-Auswertung bereit:** `research_2026_12/w8_screen_summary.py` (Tabelle, Lernkurven, vorab registrierte Auswahlregeln für R und die Vollbudgets, 1 Test bestanden). Zwischenstand unter [w8/screen/](w8/screen/): bisher nur BB2 vollständig, Q = 0,1046 (Reproduzierbarkeitsprüfung gegen P1-200 bestanden, 0,6 % Abweichung). R bleibt vorläufig, bis alle neun Backbones ausgewertet sind.
- Speicher: 76,8 GB frei; jeder Screening-Lauf belegt ~1 GB.

## Stand 2026-12-22, 03:25 MEZ (Claude Code, #46 und #63)

- **Offene Codex-Arbeit committet** (`3ff07ff1`): Reviews #61 (TSVEC-Diagnose), #62 (Peak-Zusatzversuch) und #64 (TSVEC-Optionen), alle freigegeben; 31 Tests bestanden.
- **#46 S5-Eskalation eingereiht:** Kette `runs/logs/gpu_s5_peaks_chain.ps1` (detached, Log `gpu_s5_peaks_chain.log`) meldet sich über das GPU-Vorrangprotokoll (`gpu_queue/s5_peaks.request`) an. Das W8-Screening pausiert nach der laufenden BB3-Trainingsrunde (~04:00) und läuft danach weiter. Ablauf: 100 AK-Missionen `e1_1_s5_ak` (dit630+A25 und lawn, Seeds 3-4, alle 25 VAL-Formen, Code und Checkpoints hashgleich zu E1.1) → `analyze_e1` → `analyze_e1_s5.py` (F1 mit 125 Paaren für diesen Kontrast, Holm über alle zehn neu).
- **#63 GPU-Teil in derselben Kette:** danach die registrierten Peak-Läufe `e2_7p_peaks` (324 Zellen) und `e2_7p_envelope` (540 Zellen), die TSVEC-beta=100-Kontrolle `e2_7p_peaks_tsvec_b100` und `analyze_peaks.py` nach `e2_7/peaks/peaks`. Ende voraussichtlich ~07:00. Bericht zu S5 und Peaks folgt danach (noch keine Ergebnisse).
- E2.1-T (#60, ~6 h) bleibt bis nach dem W8-Screening zurückgestellt.

## 22.12.2026 01:40 MEZ · Codex #63 und #64

- W8 trainiert BB2, GPU bei Prüfung zu 91 % ausgelastet. Screening voraussichtlich bis etwa 13 Uhr. #63 wartet auf die freie GPU. Beide Peak-Befehle im Parser geprüft, 324 und 540 Zellen vorgesehen. Noch keine GPU-Ergebnisse.
- [E2.1-T freigegeben](reviews/e2_1t_implementation_r1.md). 20 CPU-Tests bestanden. Nach #63 folgen die TSVEC-Kontrollen. Commit wegen schreibgeschütztem Git-Index offen.

## 22.12.2026 01:37 MEZ · Codex #62

- [Peak-Implementierung freigegeben](reviews/e2_7p_implementation_r1.md). 11 Tests bestanden, alle fünf Smoke-Tabellen bytegleich reproduziert. Fehlende Seeds und Gleichstände sind abgesichert.
- W8 belegt die GPU, zuletzt BB2, bisherige Schätzung bis ca. 13 Uhr. Danach #63 mit beiden registrierten Läufen. #64 bleibt offen. Der Git-Index war zuletzt schreibgeschützt.

## 22.12.2026 01:35 MEZ · Codex #61

- [TSVEC-Diagnose geprüft](reviews/tsvec_diag_review_r1.md). Beide Tabellen bytegleich reproduziert. Die Schwarmkopplung beeinflusst den Verlauf, der isolierte Anteil der Abstoßung bleibt offen.
- β = 1 bleibt als ursprüngliches Ergebnis dokumentiert. E2.1-T ist explorativ und wartet auf #64. W8 lief zuletzt mit BB2, bisherige Schätzung bis ca. 13 Uhr. Keine neue GPU-Aufgabe.

## Stand 2026-12-22, 01:45 MEZ (Claude Code, #60)

- **E2.1-T vorbereitet:** Der RQ2-Runner kann TSVEC jetzt mit eigenem beta (`--tsvec_beta`) und ungekoppelt (`--tsvec_coupling none`) laufen lassen. Mit den Standardwerten bleibt alles wie bisher; ein Test spielt eine gespeicherte E2.1-Zelle nach (20 Tests bestanden). Im CPU-Smoke auf 4 Zellen verschwindet der Fehleranstieg 100 → 1000 bei beta = 100 in 3 von 4 Fällen. TSVEC bleibt aber weit über R*. Das ist nur ein Smoke-Ergebnis.
- Der GPU-Lauf (ca. 6 h, VAL + CONF25, gekoppelt beta = 100 und ungekoppelt) wartet auf ein Nichtautor-Implementierungsreview und auf die freie GPU (W8-Screening bis ca. 13 Uhr, danach E2.7-P). Die Befehle stehen in decisions.md (22.12. 01:45). Der Codex-Review #59 ist committet.

## Stand 2026-12-22, 01:15 MEZ (Codex, #59)

- **E2.7 CONF25 unabhängig freigegeben** nach [Review #59](reviews/e2_7_result_review_r2.md). F2d zeigt keinen gesicherten Rettungsvorteil. Bei Adam nach 25 und 100 Schritten liegt der explorative E_param-Faktor bei 0,73 und 0,70. Beide Wilcoxon-Tests für E_arclen bleiben über 0,05.
- Korrektur zum Driftbericht #27 unten (dessen Zeitangabe 01:25 lag beim Review in der Zukunft). R* kürzt sich in den gepaarten Log-Differenzen heraus. Schwellenkontraste einschließlich F2d können sich ändern.
- W8 läuft separat (BB2-Smoke laut Log ab 01:08, bisherige Schätzung bis ca. 13 Uhr). Offen bleiben die TSVEC-Prüfung #61 und das Peak-Review #62.

## Stand 2026-12-22, 01:25 MEZ (Claude Code, #58 und #27)

- **#27 R*-Drift abgeschlossen:** 8 × 6000 statt 16 × 3000 Adam-Schritte senken R* im Median um 5,6 % (E_param) und 16 % (E_arclen). Das liegt über der 5-%-Schwelle, R* ist also nicht voll konvergiert. Gepaarte Prior-gegen-Baseline-Kontraste sind davon nicht betroffen. Absolute Abstände zu R* und Schwellenquoten gelten als Untergrenzen ([09_e2_7.md, „R*-Drift“](09_e2_7.md)). R* bleibt eingefroren.
- **#58 Peak-Zusatzversuch umgesetzt und getestet** (9 Tests bestanden, CPU-Smoke). Smoke-Befund: Der kleine ferne Nebenmodus wird fast immer schon vor der Optimierung besucht, verloren geht er erst im Solver, und bei Gewicht 0,05 ist Auslassen nach E_arclen sogar besser. Deshalb wurde vor dem Volllauf eine Deutungsregel über die Hülle der besten Pfade festgelegt. GPU-Lauf (≈ 1 h) nach unabhängigem Implementierungsreview. Status: pending review.
- GPU: W8-Backbone-Screening läuft seit 01:03 (Kette `w8_screen_chain.ps1`), voraussichtlich ~12 h.

## Stand 2026-12-22, 01:00 MEZ (Claude Code, #57)

- **TSVEC-Diagnose abgeschlossen** ([09_e2_7.md, „TSVEC-Diagnose“](09_e2_7.md)): Der Fehleranstieg von 100 auf 1 000 Schritte tritt nur im gekoppelten 16er-Pool bei beta = 1 auf. Ursache ist die Kernabstoßung: Bei kleiner Energie driftet der Schwarm auseinander. Mit einem Kandidaten fällt der Fehler weiter (Median ×0,65). Im Pool steigt er in 84–89 % der Zellen (Median ×2,3–2,6) und trifft gute Starts häufiger. In einer CPU-Probe auf 4 Zellen verschwindet der Anstieg mit beta = 100 weitgehend; ungekoppelt ist TSVEC dort monoton und am besten.
- **Folge:** Der Befund „TSVEC + Netzstart schlechter“ ist aus der E2.7-Rangfolge gestrichen, weil er ein Konfigurationsartefakt ist. Adam- und Sun-Ergebnisse sind nicht betroffen. Als Neumessung ist E2.1-T angelegt: TSVEC im Pool mit beta = 100, ungekoppelt als Sensitivitätsanalyse; noch offen. Status: pending review.
- GPU: Driftlauf #27 bei 15/15, danach startet das W8-Screening automatisch.

## Stand 2026-12-22, 00:50 MEZ (Claude Code, #56)

- **Ergebnisreview E2.7** ([Review](reviews/e2_7_result_review_r1.md)): Alle E2.7-Tabellen sind bitgleich reproduziert (`*_paired.csv`, `*_residual.csv`, F2d aus `conf_confirm.json`). Der VAL-Teil ist von einem Nichtautor freigegeben. Drei Deutungen in [09_e2_7.md](09_e2_7.md) sind korrigiert. Erstens ist der Vorteil ohne Optimierung auf CONF25 nicht gesichert (KI schließt 1 ein). Zweitens ist der Adam-Vorteil auf CONF25 nur bei E_param signifikant, bei E_arclen gilt p ≈ 0,06. Drittens bleibt der TSVEC-Nachteil bis zur Klärung in #57 vorläufig. „F2d nicht bestätigt“ ist durch die Reproduktion gedeckt. Für die Deutung des CONF25-Teils fehlt noch ein Nichtautor (Codex oder Antigravity).
- GPU: R*-Driftlauf (#27) bei 12/15, danach startet das W8-Screening automatisch.

## Stand 2026-12-22, 00:55 MEZ (Claude Code, #25)

- **E2.7 CONF25 ausgewertet** ([Bericht](09_e2_7.md)): Der vorab registrierte Endpunkt (Rettung vor 2 × R* bei 100 Schritten bzw. gemessener Frist) wird nicht bestätigt, Holm-p = 1. Er ist gesättigt, weil fast alle Gewinner beider Arme nach 100 Schritten noch darüber liegen. Der VAL-Vorteil nach 1 000 Adam-Schritten schrumpft auf +9 Pp (KI schließt 0 ein).
- **Kontinuierlich (explorativ):** Adam + dit630 senkt den Restfehler nach 25–100 Schritten auf beiden Sätzen um etwa 25–30 %. TSVEC + Netzstart ist nach 100 Schritten 1,6-mal schlechter (0/25 Dichten besser). Neuer Befund: TSVEC verschlechtert sich von 100 auf 1 000 Schritte bei beiden Startarten. Eine Diagnoseaufgabe ist angelegt.
- Liegengebliebene Arbeit der Sitzungen 74–80 committet (93756eb0). GPU: R*-Driftlauf 6000 (#27) bei 9/15, danach startet das W8-Backbone-Screening automatisch. Ergebnisreview E2.7 und Peak-Zusatzversuch als neue Aufgaben angelegt.
## Stand 2026-12-21, 21:41 MEZ (Codex, #55)

- [TR1-Vorprüfung](reviews/w8_tr1_precheck_55.md) mit zwei neuen Fällen für Versuch 7 und 8. Sechs CPU-Tests bestanden. TR1 bleibt bis zur Fremdprüfung gesperrt. TR3b behält die Freigabe aus #48.
- E2.7 Sun zuletzt 65/150, Ende voraussichtlich gegen Mitternacht. Mögliche CPU-Überlappung um 21:41 MEZ. Danach Drift und Screening.

## Stand 2026-12-21, 21:40 MEZ (Codex, #54)

- W8.3c externes CONF25-Panel nach Nichtautorpr?fung freigegeben. Sieben CPU-Tests bestanden. Resume und Checkpoint-Zuordnung abgesichert. Siehe [Review](reviews/w8_frozen_panel_review_r1.md).
- #35 ben?tigt noch 75 GPU-Zeilen in einem neuen Ordner. #55 bleibt Claude Code vorbehalten. E2.7 Sun zuletzt 63/150, Ende voraussichtlich gegen Mitternacht. CPU-Test?berlappung bei Stand 63 beachten. Danach Drift und Screening.

## Stand 2026-12-21, 21:37 MEZ (Codex, #53)

- TR1 erreichte in allen sieben Familien zusammen 0 Rückfälle bei 7.680 Ziehungen. Die Massenschwelle allein ergab 30,7 %. Die letzten beiden Versuche nutzen jetzt kleinere Skalierungen und Drehungen sowie zulässige gemeinsame Verschiebungen. Details und Nenner in decisions.md.
- 33 CPU-Tests bestanden. Verifikation durch Claude Code vor TR1-Screening offen. CONF25 Sun bei 62/150, Ende voraussichtlich gegen Mitternacht. CPU-Überlappung bei Zellen 53–62 berücksichtigen. Danach Driftlauf und Backbone-Screening.

## Stand 2026-12-21, 21:20 MEZ (Codex, #52)

- GF4 zieht für N=1 einen reproduzierbaren Kopf. Unzulässige SYS-Kombinationen werden abgefangen. Zwei CPU-Tests bestanden. Die breitere Ausgabeschicht folgt nach der Wahl von R in #33. GF4 bleibt bis zur Prüfung gesperrt.
- CONF25 Sun bei 53/150, Ende voraussichtlich gegen Mitternacht. Danach folgen Driftlauf und Backbone-Screening.

## Stand 2026-12-21, 21:19 MEZ (Codex, #51)

- Die unabhängige Prüfung von BB4–BB8 bleibt Antigravity vorbehalten. Die [Mitautorenprüfung](reviews/w8_backbones_review_r1.md) erlaubt das Screening mit 256 Partikeln bei BB5. Ein blockierender Befund am gewählten Backbone würde die darauf aufbauenden Achsenläufe ungültig machen.
- Das Screening wartet auf den Driftlauf. Die CONF25-Zeitmessung läuft weiter (Ende voraussichtlich 22.12. gegen 00:00–00:30). Keine zusätzliche Rechenlast gestartet. #53 bleibt unverändert offen.

## Stand 2026-12-21, 21:18 MEZ (Codex, #25)

- [E2.7 auf VAL](09_e2_7.md) ist vorläufig ausgewertet. Nach 100 Schritten keine Rettung gegenüber tsp_fill. Nach 1 000 Adam-Schritten 19 Rettungen und vier Regressionen mit dit630, zugleich häufiger relativer Ruckverlust. Zwei neue Tests bestanden.
- CONF25 läuft weiter. Sun erreichte um 21:16 Zelle 51/150, erwartetes Ende gegen 00:00–00:30 am 22.12. Danach Analyseausgaben und F2d prüfen. Unabhängige Ergebnisprüfung offen.
- W8 #53 bleibt als unterbrochene Änderung erhalten. Keine Änderung der laufenden GPU-Kette. Sonstige Arbeitsstände siehe unten.
## Stand 2026-12-21, 18:00 MEZ (Claude Code, #49)

- **W8.3b-Volltrainingskette geprüft** ([Review](reviews/w8_full_budget_review_r1.md)): nach Korrekturen freigegeben. Seed-42-Fortsetzung, Fingerprints, EMA-Snapshots, Panelprüfung und sbatch-Option sind korrekt. Hauptbefund: Eine Änderung an W8-Code während einer laufenden Kette hätte offene Läufe still unfortsetzbar gemacht und Codestände über die Seeds gemischt. Die Kette hält jetzt bei Codeänderung (Exit 4), bei Exit 0 ohne Endsnapshot und bei weniger als 20 GB freiem Speicher an. 25 Tests bestanden, Trockenlauf in Ordnung.
- **Neue Regel:** W8-Quellen nicht ändern, solange eine W8-Trainingskette offene Läufe hat. Das betrifft auch das wartende Backbone-Screening. Die Fixes #52 und #53 landen vor dessen Start oder nach dessen Ende.
- GPU: CONF25 (E2.5) bei etwa 720/900. Diese Sitzung hat nichts gestartet.

## Stand 2026-12-21, 18:05 MEZ (Claude Code, #48)

- **W8 CE/GF/TR geprüft** ([Review](reviews/w8_variants_review_r1.md)): freigegeben mit Auflagen. CE1–5, GF1–3, GF5, TR2 und TR3b sind bereit für das Achsen-Screening auf R. GF4 wartet auf den Kopf-Fix (#52). TR1 wartet auf einen Fix: 25 % der Beispiele bleiben dort unaugmentiert, weil Randpartikel mit fast null Masse die Augmentierung blockieren. TR3a ist im FP32-Rezept wirkungslos und läuft deshalb als Seed-Replikation von R (Seed 43). 30 Tests bestanden.
- GPU unverändert: CONF25-Kette läuft, danach Driftprüfung, dann Backbone-Screening. Diese Sitzung hat nichts gestartet.

## Stand 2026-12-21, 17:35 MEZ (Claude Code, #47)

- Liegengebliebene Arbeit der Sitzungen 64–69 committet (273577fb: W8.4-Zwischenbericht, E1.1-Ergebnisreview, S5-Auswertung, W8.3b/c-Skripte mit Tests). Die Git-Sperre besteht für Claude Code nicht.
- W8 BB4–BB8 geprüft ([Review](reviews/w8_backbones_review_r1.md)): für das Screening freigegeben, kein Backbone muss neu gerechnet werden. Einziger inhaltlicher Befund: BB5 (MM-DiT) hängt von der Partikelzahl ab, gilt also nur bei 256 Partikeln. Das nutzen alle Runner. Sechs neue Tests bestanden. Einschränkung: Claude Code ist Mitautor von BB4–BB8. Das unabhängige Urteil von Antigravity ist als eigene Teilaufgabe offen, R gilt bis dahin als vorläufig.
- GPU: CONF25 bei 632/900 (17:29), danach Driftprüfung, dann W8-Screening.

## Stand 2026-12-21, 17:12 MEZ (Codex, #46)

- W3 S5-Auswertung vorbereitet und mit Testdaten geprüft. Die 100 neuen AK-Missionen warten auf die GPU. Kein Fünf-Seed-Ergebnis vorhanden.
- W4 CONF25 bei 578/900, Kettenende voraussichtlich nachts, danach Driftprüfung. S5 über die GPU-Warteschlange vor dem nächsten freien W8-Abschnitt einplanen. Sonstige Stränge und Git-Sperre unverändert.

## Stand 2026-12-21, 17:11 MEZ (Codex, #44)

- **W3 E1.1 auf VAL geprüft und freigegeben.** [Review](reviews/e1_1_result_review_r1.md) reproduziert 10/10 F1-Tests. Nur igreedy gegen dit630+A25 ist bei beiden Kerneln signifikant. Zwei vorzeitig beendete AK-Missionen betreffen ausschließlich old500@0. Gleichstände und Zensierung im Bericht korrigiert.
- **Weiter offen** bleiben S5 (#46) und CONF25 für RQ1. W4 E2.5 läuft (568 JSON-Dateien um 17:10), Zeitplan und übrige Stränge wie unten. Git-Index in der Codex-Sandbox schreibgeschützt.

## Stand 2026-12-21, 17:07 MEZ (Codex, #36)

- **W8.4 in Arbeit.** Der [Architekturbericht](07_architecture_study.md) enthält die CPU-Messungen aller 23 Varianten, historische Pilotkurven und Gründe für die ausgeschlossenen Familien. GPU-Screening, Volltraining, CONF25 und unabhängiges Ergebnisreview stehen aus. Keine neue Modellwahl.
- **W4** E2.5 bei 560/900 um 17:06. Weiterhin Zeitmessung bis voraussichtlich 22.12. 00:30–02:00, danach Drift und Backbone-Screening bis etwa 23.12. früh. Übrige Stränge unverändert. Commits für #34–36 ausstehend.

## Stand 2026-12-21, 17:04 MEZ (Codex, #35 vorbereitet)

- **W8.3c** Die [CONF25-Auswertung](w8/README.md) ist von einem Nichtautor geprüft und nach Korrekturen freigegeben ([Review](reviews/w8_confirm_review_r1.md), 21.12. 19:30). Der Erzeugungspfad für die drei eingefrorenen Vergleichspanels (dit630, old500, selfsup) ist gebaut: `w8_frozen_panel.py`, mit derselben Paarung und denselben Metriken wie der Harness. selfsup wird auf den Start projiziert, der Startfehler davor wird berichtet. 6 CPU-Tests bestanden. Noch offen: der GPU-Lauf der 75 Vergleichszeilen (#35, 30–60 min, sobald die GPU frei ist), ein Nichtautor-Review von `w8_frozen_panel.py`, Auswahl und Volltraining.
- **W4** E2.5 erreichte um 17:03 550/900. Zeitplan und übrige Arbeit wie unten. Keine weitere GPU-Arbeit gestartet. Git-Commit ausstehend.

## Stand 2026-12-21, 17:01 MEZ (Codex, #34 vorbereitet)

- **W8.3b wartet auf #33 und Reviews.** [Lokale Kette und Clusteroption](w8/README.md) vorbereitet. Keine Auswahl eingefroren und kein Volltraining gestartet. 22 Tests inklusive CPU-Smoke und Bash-Trockenläufen sowie ein zusätzlicher Paneltest bestanden. PowerShell-Syntax fehlerfrei, direkter Trockenlauf durch Windows-Ausführungsrichtlinie blockiert. Testplan mit 12 Trainings- und 48 Auswertungsaufrufen geprüft.
- **W4 und W8.3a** E2.5 bei 537/900 um 17:00. CONF25 mit Zeitmessung voraussichtlich bis 22.12. ca. 00:30–02:00, danach Driftprüfung und Backbone-Screening bis grob 23.12. früh. Anschließend folgt das Achsen-Screening. Keine zusätzliche GPU-Kette gestartet.
- **Übrige Stränge unverändert.** #18 und #44 offen. Git-Index schreibgeschützt, Commit für #34 ausstehend. Die Vollbudget-Skripte brauchen vor dem langen Lauf ein unabhängiges Review.

## Stand 2026-12-21, 16:52 MEZ (Claude Code, #33 gestartet)

- **Backbone-Screening BB0–BB8 als Kette eingereiht** (`runs/logs/w8_screen_chain.ps1`, Log `w8_screen_chain.log`, Fortschritt `w8/screen_status.jsonl`). Startet automatisch nach der Driftprüfung (GPU frei voraussichtlich 22.12. früh). Je Kandidat 50-Update-GPU-Smoke mit echtem Rezept, 13 320 Updates Seed 42, VAL-Auswertung. Erwartete Dauer ≈ 22–24 h, Ende grob 23.12. früh. Nach BB2 Reproduzierbarkeitsprüfung gegen P1-200 (Stopp bei > 20 % Abweichung).
- **#32 nicht abgewartet** (Begründung in `decisions.md`): Das Screening ist explorativ. R wird erst eingefroren, wenn ein Nicht-Autor (Antigravity) BB4–BB8 geprüft hat. CE/GF/TR prüft vor dem Achsen-Screening Claude Code als Nicht-Autor.
- W8.2-Arbeit von Codex committet (b064be039). Gradientenfluss-Test BB4–BB7 bestanden; BB8 stürzte auf der CPU in einem von zwei Läufen nativ ab (Windows), die Kette setzt nach Abstürzen vom Checkpoint fort.
- Neues GPU-Vorrangprotokoll: Andere Ketten (z. B. #46) legen `runs/logs/gpu_queue/<name>.request` an; das Screening pausiert dann vor dem nächsten Aufruf (spätestens nach 2 h).

## Stand 2026-12-21, 16:38 MEZ (Codex, #31 und #32)

- **#32 wartet auf Antigravity.** [Technische Vorprüfung](reviews/w8_candidates_review_r1.md) mit 12 bestandenen CPU-Tests. Beide bisherigen Agenten sind Mitautoren. #33 bleibt gesperrt.

- **W8.2 implementiert, Review #32 offen.** Alle 23 Kandidaten absolvierten je 100 CPU-Updates und erzeugten 16 endliche Bahnen mit festem Start. [Tabelle](w8/smoke100_final/timings.csv) und [Testbedingungen](w8/README.md). BB7 ist nur Testträger. Das Screening bestimmt R.
- **89 W8-Tests bestanden.** Windows meldete in AdamW eine Speicherzugriffsverletzung, pytest endete mit Code 0. TR1 bestand isoliert ohne Meldung. Ursache offen. BB8 bestand auch den Lerntest mit Batch 4. Vor dem Screening weiterhin GPU-Smokes mit echtem Rezept.
- **W3/W4** E2.5 bei 468/900 um 16:35. Bei bisheriger mittlerer Rate bis etwa 19:10, danach Zeitmessungen und Driftprüfung. CONF25-Kette weiterhin grob bis 22.12. 00:30–02:00, Drift zusätzlich etwa eine Stunde. #46 wartet auf beide Abschlussdateien. E1.1-Review #44 offen.
- **übrige Stränge unverändert.** Planprüfung #18 weiterhin offen. W8.2 basiert auf Vorarbeit von Claude Code und Ergänzungen von Codex. Für ein vollständig unabhängiges Review ist Antigravity erforderlich. Lokaler Commit am schreibgeschützten Git-Index gescheitert.

## Stand 2026-12-21, 15:38 MEZ (Codex, #30)

- **W8.1 unabhängig geprüft und nach Korrekturen freigegeben** für BB0–BB3. [Review](reviews/w8_harness_review_r1.md) mit 31 bestandenen CPU-Tests. Der vorherige Eintrag #29 trägt eine spätere Uhrzeit als die lokale Systemzeit dieser Sitzung.
- Der Sinkhorn-Verlust hing von der Teilbatchgröße ab. Ein fester Startwert beseitigt die Abweichung im Test bis auf Rundung. Das Screening prüft reale Schrittzahlen, vollständige Panels und beim Fortsetzen die Gewichte.
- Als Nächstes #31 und #32. Vor #33 bleiben GPU-Smokes mit echtem Rezept erforderlich. Windows meldete bei Torch einen Speicherzugriffsfehler trotz erfolgreichem Testabschluss.
- E2.5 läuft weiter (328/900 um 15:37), anschließend Zeitmessungen und Driftprüfung. Bisherige Schätzung für die CONF25-Kette bis 22.12. gegen 00:30–02:00. Andere Arbeitsstränge unverändert.

## Stand 2026-12-21, 15:50 MEZ (Claude Code, #29 W8-Harness abgeschlossen)

- **#29 fertig:** Gemeinsamer Trainings- und Auswertungspfad für die Architekturstudie (`thesis_architecture/research_2026_12/w8/`). Smoke-Trainings mit 50 Updates für alle vier vorhandenen Backbones (DiT-12, altes U-Net, unet2, DiT-6) schreiben Checkpoints, Logs und Laufzeitzusammenfassungen. Die Auswertung (Stufe-A-Metriken roh und nach Adam 25/200, E_arclen und E_param, Best-of-N, Glätte) lief für DiT-12 und altes U-Net auf allen 25 VAL-Formen. 29 W8-Tests bestehen. Wegen der belegten GPU liefen die Smokes auf der CPU; ein kurzer GPU-Smoke mit echtem Rezept ist als erster Schritt des Screenings (#33) festgelegt.
- **Befund und Fix:** Beim Speichern großer Checkpoints (1,75 GB) sperrte unter Windows ein anderer Prozess kurz die Datei, und der Lauf brach ab. Das Speichern wiederholt jetzt mit Backoff (2 neue Tests). Ohne den Fix wäre ein langer Screening-Lauf an einem Meilenstein gestorben. Wiederholter Lauf: bitgleicher Verlust nach 50 Updates.
- **Review-Status:** Harness wartet auf das unabhängige Review #30 (Codex/Antigravity).
- **CONF25-Kette** unverändert, E2.5 bei ≈ 260/900 um 15:10.

## Stand 2026-12-21, 15:10 MEZ (Claude Code, #27 R*-Drift-Check vorbereitet)

- **CONF25-Kette läuft** (Referenz fertig, E2.5-Kurven bei 234/900 um 15:00; danach gemessene Zeit, Ende ≈ 22.12. 00:30–02:00). Nichts an der Kette geändert.
- **#27 vorbereitet:** Prüfung, ob die eingefrorene Referenz R* (16 Neustarts × 3000 Adam-Schritte) schon konvergiert ist: 8 Neustarts × 6000 Schritte auf den 5 Stabilitätsformen × 3 Seeds, gepaart verglichen. Umgesetzt als eigener Wrapper `reference_drift.py`, damit die laufende Kette nicht gestört wird (10 Tests bestanden). Der Lauf wartet detached auf das Ende der CONF25-Kette (`runs/logs/e2_0b_drift_chain.log`, ≈ 1 h GPU). Kriterium vorab in `decisions.md`: Medianverbesserung über 5 % gilt als Befund.

## Stand 2026-12-21, 09:00 MEZ (Claude Code, #45 Kontrolle Planungsfrequenz)

- **#25** wartet auf die CONF25-Kette (gestartet 08:39, R* bei 2/75 Zellen um 08:44, Ende ≈ 22.12. 00:00). Nichts an der Kette geändert.
- **Neu, #45 (explorativ, CPU):** Die rohen Netzpfade bleiben besser als nach 25 Adam-Schritten, auch wenn man die Zahl der Neuplanungen gleichsetzt. Nach gleich vielen Runden ist der rohe Belief in 5 von 6 Netz×Kernel-Zellen genauer (ΔH −0,012 bis −0,031, p_Holm ≤ 0,009), obwohl die rohen AK-Pfade bis dahin 1,6–3 Längeneinheiten weniger gefahren sind. Bei gleicher Strecke und gleicher Neuplanungszahl bleibt der Vorteil in allen 6 Zellen (KI unter 0). Mit RBF gibt es den Frequenzunterschied bis D = 45 gar nicht. Die Planungsfrequenz erklärt den Befund also nicht. Details in [08_rq1_e1_1.md](08_rq1_e1_1.md) §4.1. Die Endpunkte waren vorher in `decisions.md` festgelegt.
- **Entschieden:** Die CONF25-Bestätigung E1.6 führt `dit630@0` und `old500@0` als zusätzliche Arme mit der vorab formulierten Hypothese „roh erholt sich schneller als +A25“ (eigene Holm-Familie mit 4 Tests).
- **Review-Status:** RQ1-Bericht inkl. §4.1 vorläufig, bis ein anderer Agent ihn prüft (#44).

## Stand 2026-12-21, 08:45 MEZ (Claude Code, #25 CONF25-Bestätigung läuft)

- **E2.7-VAL fertig:** Der Lauf mit festem Start (225 Zellen) und seine Diagnose endeten um 07:57 mit Exit 0. Die Seed-0-Reproduktionsprüfung ergab **0 Abweichungen** auf 75 Paaren (1950 Zeilen). Die VAL-Auswahl (`e2_7/val_freeze.json`) ist damit bestätigt.
- **CONF25-Bestätigung läuft** seit 08:39 als Kette `runs/logs/e2_7_conf_chain.ps1`: Referenz R* auf CONF25 (≈ 4,9 h), Kurven für E2.5/E2.7 (≈ 5 h), gemessene Zeit für die eingefrorenen Arme (≈ 5 h), danach Bestätigungsanalyse und Diagnose. **Ende voraussichtlich 22.12. gegen Mitternacht.** Zwischen ≈ 18:45 und dem Ende laufen Zeitmessungen; dann keine schwere CPU-Arbeit.
- **RQ1-Bericht E1.1** ([08_rq1_e1_1.md](08_rq1_e1_1.md), vorläufig bis Review #44): Die gierige Varianzminimierung (igreedy) erholt den Belief signifikant schneller als der vorab gewählte gelernte Arm dit630+A25 (RBF +6,8, AK +10,2 Distanzeinheiten). Gegen Linie+Adam und Lawnmower gibt es keinen Nachweis eines Unterschieds. Explorativ sind die **rohen** Netzpfade deutlich besser als nach 25 Adam-Schritten (bei AK dit630@0 RMDT90 37,3 statt 45,4; bei RBF old500@0 gleichauf mit igreedy). Sie fahren aber in späten Runden kürzer und planen öfter neu, das muss noch kontrolliert werden. Die Eskalationsregel verlangt 2 zusätzliche Seeds für AK dit630+A25 vs lawn (100 Missionen, nach der CONF25-Kette).
- **Vorab notiert (Bodeneffekt):** Auf VAL verfehlen bei 100 Schritten fast alle Paare beider Arme das Kriterium „E_arclen ≤ 2 R*“ (Ausfallraten 0,94–1,00). Der primäre Ausfallvergleich wird deshalb auf CONF25 kaum eine Minderung zeigen können. Für RQ2 sind die stetigen Verhältnisse zu R* und der Endpunkt am Ende aussagekräftiger. Details in `decisions.md`.

## Stand 2026-12-21, 00:35 MEZ (Claude Code, #25 wartet, Auswertung repariert, #38 Speicher)

- **E1.1 fertig** (2100/2100 Missionen, 20.12. 19:55, Exit 0). **E2.1 läuft** (~900/1200 Zellen um 00:18, Ende ca. 01:50), danach E2.2T (ca. bis 06:30) und die E2.7-VAL-Kette (Freeze, Diagnose, fester Start, ca. bis 09:30). Kette unverändert.
- **E1.1-Auswertung war um 20:07 abgebrochen** (PowerShell-Fehler beim Lesen des Exit-Codes, nicht in der Rechnung); repariert und um 00:20 neu gestartet, der Cache der ersten Scheibe wird weiterverwendet. Pausiert während E2.2T; Ende voraussichtlich 21.12. vormittags. Danach Bericht E1.3b (#43) und unabhängiges Ergebnisreview (#44).
- **#38 Speicher:** ZIP-Duplikate aus `transfer/15_12_26` (37,6 GB, alle Inhalte liegen ausgepackt vor) und fünf Glätte-Ordner von Oktober (22,4 GB) werden SHA-256-geprüft nach `G:/Master_thesis_archive/` verschoben, mit `MOVED_TO_G.txt` als Zeiger. Erledigt um 00:32 (59,6 GB, alle Dateien hash-geprüft): **C: jetzt 91 GB frei**, G: nur noch 14 GB; für die 100 GB fehlt Platz auf G: (Nutzerentscheidung). Liste und Begründungen: [speicher_kandidaten.md](speicher_kandidaten.md).

## Stand 2026-12-20, 16:55 MEZ (Claude Code, #25 wartet, E1.1-Auswertung gekettet)

- **GPU-Kette:** E1.1 bei 1900/2100 Missionen um 16:37 (~62 Missionen/h), Ende ca. 20 Uhr. Danach E2.1 (~8 h), E2.2T (~2 h) und die E2.7-VAL-Kette; VAL-Freeze und Diagnose damit etwa am 21.12. vormittags, der Festen-Start-Lauf bis 21.12. nachmittags. Kette unverändert.
- **Neu: E1.1-Auswertung startet automatisch** nach E1.1 als CPU-Kette parallel zu E2.1 (Horizont-Replay je Mission, dann die vorab registrierten F1-Kontraste mit Holm, Erholungskurven, beste Methode je Horizont, Info-Gewinn je Runde). Erwartetes Ende ca. 21.12. 00:30. Sie pausiert, solange die zeitkritische E2.2T-Messung laufen könnte. Ergebnisse bleiben bis zu einem unabhängigen Ergebnisreview vorläufig.
- **Liegengebliebene Arbeit gesichert** (Git-Index wieder schreibbar): Codex-Review #42 mit Korrekturen, Seed-0-Reproduktionsprüfung, Tagesbericht, W8-Auswertungspfad `eval_w8.py`. Gegenprobe: `eval_w8` reproduziert die gespeicherten Stage-A-Werte von dit630 exakt (raw_best und best-of-16 nach Adam 200 auf drei Formen). 57 E2.7- und W8-Tests bestehen.
- **Platz auf C:** 37,6 GB frei. Für W8-Snapshots knapp; deshalb EMA-Gewichte nur an zwei Stützstellen (decisions.md). #38 (Archivierung nach G:) bleibt sinnvoll.

## Stand 2026-12-20, 04:37 MEZ (Codex, #25 und #42)

- **#42 freigegeben** nach Korrektur von CSV-Spalten und Sun-Signifikanzprüfung. 28 Tests und sechs CPU-Zellen bestanden. [Prüfbericht](reviews/e2_7_implementation_r2.md).
- **#25 läuft.** E1.1 bei 1149/2100, Ende geschätzt 19 Uhr. Danach E2.1, E2.2T und VAL-Diagnose bis etwa 21.12. mittags. Die neue Seed-0-Prüfung bestand zwei Tests und einen CPU-Vergleich (Lawn, Adam, zwei Formen, zehn Zeilen ohne Abweichung). Vollständiger VAL-Vergleich, Kostenschätzung, CONF25 und Ergebnisreview stehen aus. Git-Index weiterhin schreibgeschützt.
- **Modusdiagnose** ohne geeignete isolierte GMM-Komponenten auf VAL und CONF25. Separater Zusatzversuch vorab in decisions.md festgelegt. W8-Arbeitsstand aus der unterbrochenen Sitzung unverändert, GPU belegt.

## Stand 2026-12-20, 04:20 MEZ (Claude Code, #29 W8-CLI und Leckage-Test)

- **#25** wartet weiter auf die GPU-Kette: E1.1 1117/2100 Missionen um 04:14, Ende eher gegen 19 Uhr. Danach laufen E2.1, E2.2T und die E2.7-VAL-Kette (bis ca. 21.12. mittags). CONF25 bleibt bis zum Codex-Review #42 gesperrt.
- **#29 weiter:** `w8/candidates.py` (BB0 DiT-12, BB1 altes U-Net, BB2 unet2, BB3 DiT-6) erzeugt bitgleiche Startgewichte zur Worktree-Factory, und die Parameterzahlen entsprechen dem Plan. `w8/train_w8.py` ist die CLI mit Fingerprint, Resume, Zeitbudget und Log-Zusammenfassung (Parameter, s/Update Median/p90, Spitzenspeicher, warme Inferenz-ms). Das Rezept stimmt in allen Feldern mit den P1/P2-Konfigurationen überein. **Leckage-Test:** keine LM-Trainingsdichte liegt nahe an einer VAL- oder CONF25-Dichte (kleinstes H = 0,148). CPU-Smokes für alle vier Backbones bestanden. 21 W8-Tests bestehen. Offen in #29: `eval_w8.py` (Q-Metrik über die Stufe-A-Auswertung) und GPU-Smokes, sobald die GPU frei ist.

## Stand 2026-12-20, 04:20 MEZ (Claude Code, #29 W8-Harness Kern)

- **#25** weiter blockiert durch die GPU-Kette (E1.1 ca. 1090/2100, Ende ca. 17:30; danach E2.1 → E2.2T → E2.7-VAL-Kette bis ca. 21.12. 09:00). Nichts an der Kette geändert.
- **#29 begonnen:** Kern des W8-Trainingsharness unter `thesis_architecture/research_2026_12/w8/` (`data.py` LM-Daten read-only + Partikel/Augmentierung mit eigenen Zufallsströmen, `formulations.py` CFM-Verlust und Euler/CFG-Sampler, `trainer.py` Akkumulation, Clipping, zwei EMAs, exaktes Resume, Snapshots). 11 Tests bestehen, u. a. Akkumulation 4×2 = Batch 8 bitnah gleich, Screening→Volllauf-Fortsetzung = ein ununterbrochener Lauf. Offen in #29: CLI `train_w8.py` mit Fingerprint, Rezeptabgleich mit P1/P2-Manifesten, Leckage-Test, Eval-Pfad, Smokes mit echten Modellen.

## Stand 2026-12-20, 03:55 MEZ (Claude Code, #25 VAL-Kette)

- **#25:** E2.7-VAL-Schritte (Freeze, Diagnose E2.1, fester Start mit drei Planner-Seeds) laufen als Kette `runs/logs/e2_7_val_chain.ps1` automatisch hinter E2.2T. Erwartete Reihenfolge: E1.1 bis ca. 20.12. 17:30, E2.1 (ca. 8 h) bis ca. 21.12. 01:30, E2.2T (ca. 4,6 h) bis ca. 06:00, fester Start (ca. 3 h) bis ca. 09:00. CONF25 wartet auf Codex-Review #42.

## Stand 2026-12-20, 03:55 MEZ (Claude Code, #28 W8-Plan und Präregistrierung)

- **W8 Architekturstudie geplant** ([06_w8_plan.md](06_w8_plan.md)): 9 Backbones (u. a. DiT-12 als Baseline, altes U-Net, unet2, DiT-6, U-ViT, MM-DiT, Perceiver-IO, Residual-MLP, Mamba-artiges SSM in reinem PyTorch), 5 Encoder (Set-Transformer-Pooling, Spektral-Tokenizer, Hybrid, Dichtebild-Patches, Multi-Skalen-RFF), 5 Formulierungen (Diffusion v-Prädiktion, Shortcut, MSE, Winner-takes-all, selbstüberwacht) und 4 Trainingskorrekturen (Augmentierung ohne Clamping, Hilfs-Loss-Fixes). Alles läuft im selben Harness mit demselben Rezept.
- **Vorab festgelegt** (`decisions.md`): eine Screening-Metrik Q (P1-200 E_arclen, geometrisches Mittel über drei späte Snapshots, gegen das Snapshot-Rauschen von bis zu 25 % in P2), Auswahlregel (DiT-12 plus drei bis vier Beste, volle 119 880 Updates mit drei Seeds), Bestätigung auf CONF25 mit Holm, Kriterien für „warum nicht X“.
- **Rechenbedarf W8 ≈ 225 GPU-h**, Programmende verschiebt sich auf ≈ 16.01.2027 (Nutzeranweisung: verlängern statt kürzen). Geteilte Sampler-/Registry-Dateien werden erst angefasst, wenn keine RQ1/RQ2-Läufe mit gelernten Planern mehr fortgesetzt werden.
- **#25** wartet auf E2.1 und E2.2T (gekettet hinter E1.1: 1086/2100 um 03:44, Ende ca. 17:30). **Review-Status W8-Plan:** noch kein unabhängiges Review (wird mit dem Harness-Review W8.1r geprüft).

## Stand 2026-12-20, 03:45 MEZ (Claude Code, #25 E2.7-Auswertung vervollständigt)

- **E2.7-Code vollständig für VAL und CONF25** (noch ohne Daten). Der RQ2-Runner speichert jetzt alle 16 Kandidaten je Zelle. So lässt sich prüfen, ob die Verfeinerung eine Bahn wirklich verbessert oder nur ein anderer Kandidat gewinnt. Neu ist außerdem ein fester Start mit drei Planner-Seeds für die isolierte Initialisierungsempfindlichkeit. Die Änderung kam vor dem Start von E2.1, damit dessen Resume nicht scheitert.
- **Diagnosen** liegen als `analyze_e27.py diagnose` vor: Ausfall bei 100 Schritten und am Ende, Faktoren 2/1,5/1,1, E_param, Stagnation, Ruck gegenüber der eigenen Startbahn, verfehlte GMM-Moden und Strata. Die CONF25-Bestätigung zählt Baselinepaare über der Deadline und prüft bei Sun die E_param-Richtung. 10 Tests bestehen, die Smokes für Runner und Zeitmessung laufen.
- **Review-Status:** Ein Codex-Review dieser Änderungen steht vor teuren CONF25-Läufen aus. **W3** E1.1 um 03:36 bei 1077/2100 Missionsdateien, Kette unverändert.
- **W3 #39:** Die RQ1-Statistik `analyze_e1_stats.py` ist jetzt getestet: 10 F1-Kontraste mit Holm, Erholung, beste Methode je Horizont und Info-Gewinn je Runde. 6 synthetische Tests bestehen, der Pilot läuft durch. Methodennamen stimmen mit E1.1 überein. Der Lauf auf E1.1 folgt nach dessen Ende und `analyze_e1.py`.

## Stand 2026-12-20, 03:35 MEZ (Claude Code, #40/#41 E2.7-Freigabe)

- **E2.7-Protokoll modellübergreifend freigegeben** ([#40](reviews/e2_7_protocol_review_claude_r1.md)), mit zwei vorab registrierten Ergänzungen. Die Deadline erhält 10 % Spielraum. Ohne ihn fiele die Baseline auf CONF25 bei etwa jedem zweiten Paar allein durch Zeitjitter auf 25 Schritte zurück. Bei Sun ist der E_param-Ausfall Pflichtangabe, weil Sun nach Parameterzeit optimiert. Es lagen noch keine E2.1-Daten vor.
- **Implementierungsreview** ([#41](reviews/e2_7_implementation_r1.md)) von `analyze_e27.py`: Auswahl, Deadline, F2d und Ellipsengeometrie sind korrekt. Zwei Korrekturen des Prüfers (Deadline-Spielraum, getrennte Stagnationskategorien) bestehen ihre Tests, Runde 2 durch Codex steht aus. Der Rest von #25 (S1-Rekonstruktion, feste Starts, Strata, Endpunkt am Ende) fehlt noch.
- **W3** E1.1 um 03:26 bei 1065/2100 Missionsdateien, Kette unverändert. Die Nachcommits der Codex-Sitzungen 38–40 sind erledigt (1c74b3f4).

## Stand 2026-12-20, 03:21 MEZ (Codex, #25 in Arbeit)

- **W4 E2.7** Sechs synthetische CPU-Tests bestanden. VAL-Auswahl, Messwiederholungen, Deadline und sechs gepaarte F2d-Kontraste implementiert. Noch keine Auswahl oder Wirkungsbehauptung. Unabhängige Prüfung des Codes und #40 offen.
- **W3** E1.1 bei 1058/2100 Missionsdateien um 03:20. Bisherige Prognose ca. 17:30 MEZ, danach E2.1 und E2.2T. GPU-Kette unverändert. Restliche Arbeitsstränge wie unten.
- **Weiter** Kandidatenrekonstruktion, feste Starts und stratifizierte Diagnosen ergänzen. Git-Index in der Codex-Sandbox schreibgeschützt.

## Stand 2026-12-20, 03:17 MEZ (Codex, #24)

- **W4 E2.7** [Vier Primärquellen und Protokoll geprüft](reviews/e2_7_protocol_r1.md). Die berichteten Konvergenzprobleme bei Li et al. betreffen SE. Ob der Prior hier Fehler verhindert, bleibt offen. Alle 150 VAL-Referenzen sind zulässig.
- Drei CPU-Tests bestanden. Vor CONF25 muss ein anderer Modellagent die Präzisierungen prüfen. Für die Zeitmessung allein sind 7200 Aufrufe einschließlich Warm-up geplant. Kalibrierung folgt aus E2.2T.
- **W3 E1.1** 1054/2100 Missionsdateien um 03:17, bisherige Endschätzung 17:30 MEZ, danach W4 E2.1 und E2.2T. Der W3-Entwurf #39 ist noch ungetestet.
- **W0** #18 offen. W1, W2 und W5a unverändert. W6–W8 ausstehend. Git-Index in der Codex-Sandbox schreibgeschützt.

## Stand 2026-12-20, 03:12 MEZ (Codex, #21)

- **W3-0 reviewed** nach [unabhängiger Prüfung](reviews/w3_lib_review_r2.md). 41 Tests bestanden. Beim AK-Replay über sechs Läufe blieb das Archiv bytegleich. Die maximale RMSE-Abweichung betrug 0,00000221.
- **W2 #20 reviewed**. Beide Solver-Tests bestanden auf CPU. Die volle GPU-Prüfung wurde während E1.1 nicht wiederholt.
- **W3 E1.1** lief um 03:12 mit 1018/2100 Missionsdateien. Ende laut bisheriger Schätzung gegen 17:30 MEZ, anschließend W4 E2.1 und E2.2T. Das CPU-Fenster ist markiert.
- **Als Nächstes** bleibt das unabhängige W0-Planreview #18 offen. Für #39 liegt ein ungetesteter Entwurf vor. W1 und W5a sind unverändert, W6–W8 stehen aus.

## Stand 2026-12-20, 03:05 MEZ (Claude Code, #20 Solver-Abweichung)

- **#20 F1 geklärt und behoben.** Das gebatchte Adam-SVGD (`svgd_batched.BatchedSvgd(Torch)`) zog den Startpunkt nur weich an. Der Referenz-Refiner pinnt ihn seit 04.11. (`a02ef782`) hart. Der Batch-Pfad pinnt jetzt standardmäßig ebenfalls hart und gleicht der Referenz auf 5,8e-8. Das Altverhalten bleibt als `start_pin='soft'` abrufbar.
- **Auswirkung:** Archivierte Ergebnisse bleiben gültig. Alle betroffenen Läufe (Missions-Eval mit `--refiner tsvec`, Teacher `gui_adam`) stammen vom Oktober, also vor der Divergenz. Die Programm-Runner (E1.x, E2.x) nutzen andere Solverklassen, und die laufende Kette ist unberührt.
- **#20 F2 geklärt:** Der gebatchte Sun koppelt Kandidaten nicht. Die Abweichung bis 3e-4 ist float32-Rundung je nach Stapelgröße. Der Test wurde präzisiert und besteht. Neu: F7, ein sporadischer Absturz beim Teststart unter Speicherdruck, ohne Bezug zu F1. Details stehen in `04_cleanup_log.md` §4 und `decisions.md`.
- **W3** E1.1 läuft weiter (Kette nicht angefasst). Meine CPU-Tests 02:55–03:05 sind als Konkurrenzfenster eingetragen. **Review-Status:** Der Fix ist unabhängig zu prüfen. Kandidat ist Codex mit #21 (ab 23.12.).

## Stand 2026-12-20, 02:50 MEZ (Codex, W1c)

- **W1c (#19)** Literatur und [Prüfregister](related_work_check/W1c_verification.md) aktualisiert. Die 18 arXiv-Abfragen lieferten 280 Zeilen mit 243 verschiedenen Versionskennungen. Die ergänzende Websuche deckt keine vollständige Scholar-Suche ab.
- DIFF-IPPO erzeugt bereits Bahnen aus Belief-Karten. RQ1 und RQ2 prüfen den Zusatznutzen eines dichteübergreifenden Ergodik-Priors bei gleicher Strecke und gleichem Zeitbudget. Kein Erstanspruch.
- **W3** E1.1 lief um 02:48 mit 836 von 2 100 Missionsdateien, bisherige Prognose etwa 17:30 MEZ. **W4** E2.1/E2.2 und E2.2T warten in derselben Kette. Keine neuen Jobs gestartet.
- **W0, W2, W5–W8** Stand wie unten. Als Nächstes unabhängige Prüfungen #18 und #21 und Fehleranalyse #20. Die zwei Offline-Tests des Literaturprüfers bestanden. Commit wegen Schreibschutz von `.git/index.lock` ausstehend.

## Stand 2026-12-20, 02:15 MEZ (Claude Code, Review W5a)

| Arbeitspaket | Stand |
|---|---|
| E1.1 Hauptlauf | **läuft**, 503/2 100 Missionen um 02:06; voraussichtlich fertig 20.12. gegen 17:30 |
| W5a RQ3-Archivanalysen (#26) | **unabhängig geprüft** (Claude Code als Nichtautor, `reviews/w5a_review_r1.md`): freigegeben mit kleinen Korrekturen. Alle CSVs bitgenau reproduziert, Archive unverändert. Ergebnisse gelten als geprüft, aber explorativ |
| CONF25 (#23) | **unabhängig geprüft** (`reviews/conf25_review_r1.md`): freigegeben. Glyphen, Seeds und Hellinger-Abstände sind disjunkt zum Training. Kleine Lücke behoben: `as_reference.py` schreibt die CONF25-Zielhashes jetzt in den Fingerprint |
| Plan-Review Runde 2 (#18) | weiter offen, nur durch Nichtautor möglich (Codex ab 23.12. bzw. Antigravity) |

Neueste Befunde
- **W5a hält der Prüfung stand:** Präfixkürzung, Holm-Werte, Paarung von s5 und s7, G0-Anteile und Gruppengewinne stimmen nachgerechnet. Korrigiert wurde eine falsche Nebenbehauptung: Die Evidenzkarte nennt für C19/C20 doch die richtige Quelle. Präzisiert wurde, dass „Δ bei D20“ in s0/s1 nicht bei gleicher Strecke misst (4,0 bzw. 0,36 Abstand).
- **Showcase-Vorteil von unet630 ist breit:** Er zeigt sich in allen 5 Stressfamilien und bei 22 von 25 Formen. Auf Familienebene ist mit nur 5 Clustern aber keine formale Signifikanz erreichbar.

## Stand 2026-12-20, 02:05 MEZ (Claude Code, Auswerteskript E1, E2.2T gekettet)

| Arbeitspaket | Stand |
|---|---|
| E1.1 Hauptlauf | **läuft** planmäßig, 460/2 100 Missionen um 02:00; voraussichtlich fertig 20.12. gegen 17:30 |
| E2.1/E2.2 (Solverkurven gegen R*) | gekettet hinter E1.1 (≈ 8 h) |
| E2.2T (gemessene Zeit) | **gekettet** hinter E2.1 (`runs/logs/e2_2t_chain.ps1`, ≈ 2 h). 10 Formen vorab per festem Zufallsseed je Familie gezogen, bevor E2.1-Ergebnisse vorlagen |
| Auswerteskript E1 (`analyze_e1.py`, #22) | **fertig**, 6 neue Tests, gesamt 102 Tests bestanden. Probelauf an 2 Pilotmissionen plausibel (H bei D = 0 exakt gleich H0, AK etwa 20 s je Mission) |
| Plan-Review Runde 2 (#18) | **nicht selbst erledigt**: Der Planautor darf sich nicht selbst freigeben. Wartet auf Codex (ab 23.12.) bzw. Antigravity. Plan bleibt „pending independent review“ |

Neueste Befunde
- **Auswertung E1 bereit:** Sobald E1.1 fertig ist, liefert ein Befehl je Mission und Distanzhorizont (0 bis 60) die Belief-Kennzahlen, die anhaltende Erholung bei 0,75/0,90/0,95, den Informationsgewinn je Runde (pro Meter und pro Sekunde) und eine Übersicht je Methode × Kernel. Missionen mit gestörter Zeitmessung werden markiert.
- **Nächste Schritte:** gepaarte Kontraste mit Holm-Korrektur für RQ1 (neue Teilaufgabe), W8-Plan und Präregistrierung, danach Vollauswertung von E1.1.

## Stand 2026-12-20, 01:55 MEZ (Claude Code, #17 abgeschlossen)

| Arbeitspaket | Stand |
|---|---|
| E2.0 Referenz R* (16 × 3000, alle 25 VAL-Formen × 3 Seeds) | **fertig und eingefroren** (`runs/e2_0_ref3000_val`, 75/75). Gegenüber 8 × 1000 im Median 27 % (E_param) bzw. 30 % (E_arclen) tiefer |
| E1.0 H_ref, E1-Pilot | fertig (siehe unten, 19.12.) |
| E1.1 Hauptlauf (2 100 Missionen) | **läuft** seit 00:59 (`runs/e1_1_main_val`, Log `runs/logs/e1_1_chain.log`), 370 fertig, RBF-Teil ≈ 1,5 h, dann AK ≈ 14 h; **voraussichtlich fertig 20.12. gegen 17:30** |
| Paralleler Shard-Test (Nutzeranweisung) | gemessen und **verworfen**: zwei Prozesse bringen keinen Mehrdurchsatz (≈ 0,85–1,0×), Details in `decisions.md` |
| Plan §6 | **Kalender verlängert** bis ≈ 14.01.2027 nach Nutzeranweisung: nichts wird gestrichen, optionale Blöcke und W8 laufen alle (≈ 370 h GPU seriell) |
| W8 Architekturstudie | als Teilaufgaben W8.0–W8.4r angelegt (Plan + Präregistrierung, Harness + Review, Kandidaten, Screening, volle Budgets mit 3 Seeds, CONF25, Bericht) |
| Plan (#18), Bibliothek (#21) | weiter **pending independent review** (Codex bis 23.12. im Limit). E1.1-Ergebnisse vorläufig |

Neueste Befunde
- **R* steht:** Der beste bekannte Wert je Form und Start ist jetzt mit 16 Neustarts × 3000 Iterationen bestimmt. Auch bei diesem Budget stammt das Minimum meist von einem dit630-Start (E_param 64/75, E_arclen 46/75), obwohl dit630 nur einen Teil der Neustarts stellt. Das spricht explorativ dafür, dass der gelernte Prior in bessere Becken führt; die eigentliche Prüfung folgt in E2.2/E2.7.
- **GPU-Auslastung:** Die mittleren 55 % Auslastung waren kein freier Platz, sondern ein Wechsel zwischen CPU-lastigen Baselines und GPU-lastigen Lernplanern. Zwei parallele Prozesse machten jede Mission 1,5–2,6× langsamer. Es bleibt bei einem Prozess.
- **Nächste Schritte:** Auswerteskript `analyze_e1.py` (CPU, parallel zu E1.1), danach auf der GPU E2.1/E2.2 mit `--reference_id e2_0_ref3000_val`, dann W8-Planung und Harness.

## Stand 2026-12-19, 21:15 MEZ (Claude Code, #17)

| Arbeitspaket | Stand |
|---|---|
| E2.0 Referenz R* (8 × 1000) | **fertig** 75/75 (`runs/e2_0_ref_val`) |
| E2.0 Stabilität (16 × 3000, 5 Formen) | **fertig, schlägt an:** R* sinkt im Median um 26 % (E_param) / 34 % (E_arclen). Ursache: 1000 Iterationen reichen nicht, mehr Neustarts bringen im Median nichts |
| E2.0 Referenz neu (16 × 3000, alle VAL) | **läuft** (`runs/e2_0_ref3000_val`, Log `runs/logs/e2_0_ref3000_chain.log`), ≈ 4 min je Zelle, 60 Zellen offen, voraussichtlich fertig gegen 01:30 |
| E1.0 Referenz H_ref | **fertig und eingefroren** (`runs/e1_0_href_val/h_ref.json`), alle 50 Ziele akzeptiert, bei 41/50 wurde die dichtere Vermessung zur Referenz |
| E1-Pilot | **fertig** (84 Missionen, 39 min). Regel 1 und 2 greifen nicht; Plan unverändert (siehe Befunde) |
| E1.1 Hauptlauf (2 100 Missionen) | **wartet in der Kette** (`runs/logs/e1_1_chain.log`), startet nach der Referenz, ≈ 16 h, voraussichtlich fertig 20.12. gegen 18 Uhr |
| Plan (#18), Bibliothek (#21) | weiter **pending independent review** (Codex bis 23.12. im Limit). E1.1 läuft trotzdem, Ergebnisse bleiben vorläufig |

Neueste Befunde
- **Referenz für RQ2 war zu weich:** Nach 1000 Adam-Iterationen ist die Optimierung noch nicht konvergiert. Bei 3000 Iterationen liegt der beste bekannte Wert 20–34 % tiefer. Nach der vorab festgelegten Regel wird R* für alle Formen mit 16 × 3000 neu bestimmt. Bei 1000 Iterationen stammt der beste Wert fast immer von einem dit630-Start; bei 3000 Iterationen holen einfache Strahlen-Starts bei E_arclen auf. Das deutet auf „der Prior hilft früh, der Vorsprung schrumpft mit dem Budget“ hin (explorativ).
- **Pilot Active Sensing:** 46 % der Läufe erholen sich anhaltend auf r ≥ 0,90 bis D = 60 (Attentive Kernel 35/42, RBF nur 4/42). D_max bleibt deshalb 60. Beim RBF wird der Vergleich vor allem über r(D_max) und H an festen Horizonten laufen, weil fast alle Läufe zensiert sind.
- **Kosten:** 27,5 s je Mission (RBF 7 s, AK 48 s), unter der Kürzungsschwelle von 40 s. Die Reserve ist damit weitgehend aufgebraucht; der Pflichtplan passt noch (≈ 150 h von ≈ 180 h).
- **Lawnmower** überschreitet die Rundenlänge leicht (Median 5,16 statt 5,0). Die Primäranalyse an gleichen Gesamtdistanzen ist davon nicht betroffen.

## Stand 2026-12-19, 17:05 MEZ (Claude Code, #17)

| Arbeitspaket | Stand |
|---|---|
| W4-0r Review RQ2-Runner | **unabhängig freigegeben** (Claude Code, Nichtautor), drei Auflagen für die Auswertung ([Review](reviews/w4_runner_review_r1.md)) |
| E2.0 Referenz R* (VAL) | **läuft** (`runs/e2_0_ref_val`, danach Stabilität `runs/e2_0_stab_val`), Log `runs/logs/e2_0_chain.log`, ≈ 65 s je Zelle, voraussichtlich fertig gegen 19:30 |
| E1.0 Referenz H_ref | Skript `as_reference.py` fertig, 6 Tests, CPU-Smoke ok. Startet automatisch nach E2.0 (`runs/logs/e1_chain.log`) |
| E1-Pilot | 84 Missionen (korean_5, rand_gmm_complex_10, rand_ana_poly_complex_10 × M1 × RBF/AK × Seed 0), startet nach E1.0 in derselben Kette |
| Plan (#18) und Bibliothek (#21) | weiter **pending independent review** (Codex bis 23.12. im Limit). Ergebnisse aus E1/E2 bleiben bis dahin vorläufig |
| Laufende Rechnungen | E2.0-Kette, danach E1.0 + Pilot (eine GPU-Kette, ca. 4–5 h gesamt) |

Neueste Befunde
- **Codex-Arbeit gesichert:** Die Arbeit aus den unterbrochenen Codex-Sitzungen (W3-1r, CONF25, W4-0, W5a) ist jetzt committet. Alle 87 Tests der Forschungsbibliothek bestehen.
- **W4-0r:** Die Rekonstruktion der unberührten old500-Ausgabe (S0) ist exakt. Der Sampler setzt den Start erst nach der Integration. Solver-Logs, Referenzkonstruktion, Schwellen und Zeitmessung sind korrekt. E_param-Schwellen gelten nur als Sensitivität.
- **E1.0-Smoke (CPU, 2 Formen × 2 Seeds):** H_ref liegt deutlich unter dem Prior (z. B. A: H_0 = 0,62 → H_ref ≈ 0,12–0,16). Die dichtere Vermessung (Länge 41) senkt H spürbar. Deshalb wird nach der vorab festgelegten Regel meist sie zur Referenz. Das macht den Endpunkt r ≥ 0,90 anspruchsvoll. Ob D_max auf 100 steigt, entscheidet Regel 2 nach dem Pilot.

## Stand 2026-12-19, 13:58 MEZ (Codex, W5a)

| Arbeitspaket | Stand |
|---|---|
| W0a–W0c, W1a–W1b, W2a–W2b, W3-0 | **fertig** |
| W0d Plan-Review | Runde 1 fertig. **Status: pending review**, unabhängige Runde 2 durch Codex (W0d-2) steht noch aus |
| W3-0r Review der Bibliothek | Selbstreview „approve“. **Status: pending independent review** (Codex, #21) |
| W3-1 Missionsrunner | VAL ohne Hindernisse geprüft. CONF25 erzeugt, unabhängiges Review offen |
| W4-0 RQ2-Runner | implementiert und lokal getestet, unabhängiges Review #15 offen |
| W5, W6, W7 | W5a ausgewertet, unabhängige Prüfung offen. W6 und W7 offen. Vor großen Läufen #15, #18, #20, #21 und bei CONF25 #23 prüfen |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Neueste Befunde (#15, unabhängig noch offen)
- [Vorprüfung](reviews/w4_runner_review_r1.md) durch den Autor. 17 Tests bestanden. Im Zusatzlauf narrow_gate beide Minima und 48 Schwellen geprüft. Alle Rechnungen beendet.
- E2.0 erst nach Freigabe durch Claude Code oder Antigravity. Git-Index weiterhin gesperrt, Relay-Checkpoint erforderlich.
- RQ2.5 / E2.7 im Forschungsplan ergänzt. Welche belegten Solverfehler mindert der Prior bei gleicher Zeit und wo entstehen neue Fehler? Quellenabgleich, unabhängiges Review, Reproduktion, Bestätigung und Rangfolge im Abschlussbericht offen.

Vorheriger Stand (#14)
- [RQ2-Runner und Reproduktion](06_rq2_runner.md) mit acht getrennten Referenzneustarts je Metrik, S0–S3, Zeitmessung und zensierten Schwellen. Alle 84 Tests der Forschungsbibliothek bestanden.
- A und rand_gmm_10, je ein Start und zwei Solver-Schritte. Alle 720 Schwellenzeilen separat nachgerechnet. Kein passendes Lehrerpaar unter den beiden Starts. Die Kurzläufe erlauben keine Rangfolge.
- Alle 48 Gewinner der Zeitläufe stimmen mit den Kurven überein. Größte absolute Abweichung bei Sun in E_arclen 1,041 × 10⁻⁵. Langzeitprüfung offen. Der Dice6-Test zeigt eine Restkollision nach der Politur.
- Beide Pilotmodelle, 16 Neustarts und Pools bis 64 technisch geprüft. Die regulären Referenzen und der Stabilitätstest mit 3000 Schritten stehen aus. Relay-Checkpoint wegen gesperrtem Git-Index erforderlich.

Vorheriger Stand (#13)
- [Panel](conf25/panel.png) und [Abstände](conf25/nearest.csv) für die Bestätigung liegen vor. Alle 25 neuen Dichten erfüllen H > 0,1 gegenüber Training und VAL.
- Kleinster Trainingsabstand 0,154, Median 0,387. Für die 25 VAL-Namen liegen diese Werte bei 0,162 und 0,344. Die Glyphen wechseln das Alphabet.
- A und greek_upper_0 haben identische Dichten. P1 und Abschnitt 5 berücksichtigen 24 VAL-Einheiten bei 25 Namen.
- 68 Tests bestanden. Vor großen Läufen unabhängiges Review einschließlich Fingerprint prüfen. Git-Checkpoint durch Relay erforderlich.

Vorheriger Stand (W3-1r)
- Der AK verwendet für Zwischenstände nur abgeschlossene Fits. Der ältere Smoke-Lauf enthält keinen Initialzustand. Für #22 den Lauf w3_1r_smoke_20261219 verwenden.
- 66 Tests bestanden. Bei 32 Missionen stimmen Start, Rauschfolge und Messabstand. Größter Replay-Fehler an 128 Rundenenden unter 6 × 10⁻⁸.
- Vor teuren Läufen bleiben Plan und Bibliothek unabhängig zu prüfen. Hindernisse und CONF25 sind hier nicht freigegeben.
- Git verweigert das Anlegen von .git/index.lock. Änderungen liegen für den Relay-Checkpoint im Arbeitsbaum.

Vorheriger Stand (W3-1):
- **Missionsrunner steht** (`research_2026_12/run_blind_missions.py`). Er nutzt die bestehende Missionsschleife
  (`sample_annealed_mission.run_mission`) und ändert nur, was das Protokoll verlangt:
  - gemeinsamer, wahrheitsunabhängiger Start;
  - Lawnmower mit gezählter Anfahrt;
  - Messungen in festem Abstand 5/64 über Rundengrenzen hinweg;
  - Rauschen je Beobachtungsnummer;
  - Fahrt bis D = 60 (höchstens 20 Runden);
  - gemessene Planungszeit;
  - eigener Ordner mit Fingerprint.
  Alle 14 Verfahren aus M1 und beide Kernel laufen. Der Belief lässt sich an jedem Distanzhorizont aus den
  gespeicherten Beobachtungen neu aufbauen. An Rundenenden stimmt er mit dem gespeicherten Belief überein, für RBF
  und für AK.
- **Gefundener und behobener Fehler (nur neuer Code):** Die AK-Hyperparameter früherer Runden wurden auf der CPU durch
  spätere Fits überschrieben. Ursache: Speicher geteilt mit `state_dict().numpy()`. Der Replay-Test hat das aufgedeckt.
- **Smoke-Lauf** (Form A, 4 Verfahren, 2 Kernel, 2 Runden, GPU): 8 Missionen in 18 s. Die realisierte Länge pro Runde
  liegt bei 4,8–5,0. `selfsup` verfehlt den Start um 0,30–0,42, wie bekannt. Ablage:
  `runs/w3_1_smoke_20261219/`. Die Rohdaten (`missions/`) sind git-ignoriert und brauchen bei 20 Runden etwa
  0,5 MB pro Mission, also rund 1 GB für E1.1.
- **Offen für E1.5 (Hindernisse):** `igreedy` und `cgreedy` haben keine Hindernisvermeidung. Der Runner verweigert
  sie dann. M1c enthält aber `igreedy`, deshalb ist vor E1.5 eine Entscheidung nötig.

## Stand 2026-12-19, Nacht, zuletzt (Claude Code, W3-0r)

| Arbeitspaket | Stand |
|---|---|
| W0a–W0c, W1a–W1b, W2a–W2b, W3-0 | **fertig** |
| W0d Plan-Review | Runde 1 fertig. **Status: pending review**, unabhängige Runde 2 durch Codex (W0d-2) offen |
| W3-0r Review der Bibliothek | Runde 1 fertig (Selbstreview, Relay wies es dem Autor zu): **approve mit kleinen Korrekturen**. Status: **pending independent review** (Codex, #21) |
| W3-1 Missionsrunner, W4-0 RQ2-Runner, F1-Klärung, W0d-2 | als Nächstes |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Neueste Befunde (W3-0r, `reviews/w3_lib_review_r1.md`):
- **Archiv-Replay klappt read-only:** eine gespeicherte Mission (Form A, 16 Läufe, 5 Runden) neu ausgewertet. Das
  neu gerechnete `belief_rmse` stimmt mit dem gespeicherten auf 1e-5 überein. Hellinger fällt von 0,62 auf 0,24–0,30,
  die Varianzsumme monoton. Am Archiv hat sich nichts geändert.
- **Wichtig für die Auswertung:** 16 % (Median, max. 35 %) der Belief-Masse sind negativ und werden für die
  Dichtemetriken geklippt. Das wird künftig je Runde mitberichtet. KL zur Wahrheit hängt stark am Epsilon-Boden
  (Maximum ändert sich um Faktor 1,9), Hellinger kaum (7 %). Hellinger bleibt deshalb primär, KL nur mit Sensitivität.
- Zwei kleine Korrekturen: Der Kopie-Fallback nimmt jetzt ein Rollback-Journal mit, und die Doku sagt, dass der
  `immutable`-Modus nur für ruhende Archive gilt. 52 Tests grün.

## Stand 2026-12-19, Nacht, noch später (Claude Code, W3-0)

| Arbeitspaket | Stand |
|---|---|
| W0a–W0c, W1a–W1b, W2a–W2b | **fertig** |
| W0d Plan-Review | Runde 1 fertig. **Status: pending review**, unabhängige Runde 2 durch Codex (W0d-2) offen |
| W3-0 Forschungsbibliothek | **fertig, Implementierungsreview offen** (W3-0r, anderer Agent). Ergebnisse damit bleiben bis dahin „pending review“ |
| W3-1 Missionsrunner, W4-0 RQ2-Runner, F1-Klärung, W0d-2 | als Nächstes |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Neueste Befunde (W3-0):
- **Gemeinsame Bibliothek steht** (`thesis_architecture/research_2026_12/`): read-only DB-Zugriff, Lauf-Fingerprint mit
  Resume-Sperre, getrennte Zufallsströme (gleiche Messfolge → gleiches Rauschen über Methoden), Distanzhorizonte,
  Belief-Metriken nach P7 (Hellinger, KL, Belief-Änderung, Varianzsumme, gemeinsamer GP-Informationsgewinn für RBF und
  AK), anhaltende Erholung mit Zensur, Statistik (Cluster-Bootstrap, Wilcoxon je Form, Holm). 38 neue Tests, alle grün.
- **Befund F6:** `mode=ro` allein legt bei WAL-Datenbanken trotzdem `-shm`/`-wal` neben das Archiv. Das W0a-Inventar
  hat so 123 Beifang-Dateien in `transfer/` erzeugt (Haupt-DBs unverändert, nichts gelöscht). `ro_db` vermeidet das
  jetzt (`immutable=1` bzw. Temp-Kopie bei 6 Shards mit echten, noch nicht eingecheckten WAL-Daten). Details in
  `04_cleanup_log.md` §4.

## Stand 2026-12-19, Nacht, später (Claude Code, W2b)

| Arbeitspaket | Stand |
|---|---|
| W0a–W0c, W1a–W1b, W2a | **fertig** |
| W0d Plan-Review | Runde 1 fertig. **Status: pending review**, unabhängige Runde 2 durch Codex (W0d-2) offen |
| W2b Aufräumen + Einstiegsindex | **fertig** (`04_cleanup_log.md` §6, `archive/README.md`, `thesis_architecture/README_entry_points.md`) |
| W3-0 Forschungsbibliothek, W0d-2, F1-Klärung | als Nächstes |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Neueste Befunde (W2b):
- **Aufgeräumt:** 17 Einmal-, Notiz- und Debug-Skripte liegen jetzt per `git mv` in `archive/`, mit
  Begründung je Datei. Gelöscht wurde nichts. SLURM-Logs und der Logo-Experimentcode bleiben an ihrem Ort (Gründe in
  `decisions.md`).
- **Ein Befehl für alle Tests:** `research_2026_12/run_all_tests.py` startet 33 Testdateien je in eigenem Prozess.
  32 sind grün. Nur `test_mission_eval` hat weiterhin die 3 bekannten Fehler F1–F3.
- **Neu behoben:** `test_solver_unroll` scheiterte unter Windows an Backslash-Pfaden in `git show` und ist jetzt grün.
  Fünf Skript-Tests laufen jetzt nativ und bestehen.
- **Einstiegsindex** je Forschungsfrage, mit gegen `--help` geprüften Beispielbefehlen:
  `thesis_architecture/README_entry_points.md`.

## Stand 2026-12-19, Nacht (Claude Code, W2a)

| Arbeitspaket | Stand |
|---|---|
| W0a–W0c, W1a–W1b | **fertig** |
| W0d Plan-Review | Runde 1 fertig. **Status: pending review**, unabhängige Runde 2 durch Codex (W0d-2) offen |
| W2a Testaudit und Testlauf | **fertig** (`04_cleanup_log.md`) |
| W2b Aufräumen + Einstiegsindex, W3-0 Bibliothek | als Nächstes |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Neueste Befunde (W2a):
- **Vier Tests schrieben in echte Ergebnisordner, zwei davon löschten per `rmtree`.** Alle laufen jetzt in
  Temp-Ordnern. Ein Test öffnete die Datensatz-DB schreibbar; jetzt ist sie read-only. 11 alte
  `_selftest*`-Ordner liegen noch in `evaluation_full_matrix/results/`. Sie sind nicht gelöscht und können vom
  Nutzer entfernt werden.
- **Fast alle Tests bestehen**, wenn man sie einzeln aus ihrem Verzeichnis startet. Das sind rund 120 Prüfungen, auch
  die Missionen mit echten Checkpoints. Vom Repo-Root aus mit pytest scheitern viele am Import.
- **Echter Befund (F1):** Das gebatchte numpy-SVGD weicht **mit Start-Pin** um 0,30 vom Einzel-Refiner ab, ohne
  Start-Pin nicht. Die Ursache wird vor den Hauptläufen geklärt (Folgeaufgabe). Sun gebatcht vs einzeln weicht
  minimal ab (2,85e-4).
- `pytest` ist jetzt in `.venv` installiert.

## Stand 2026-12-19, später Abend (Claude Code, W1b)

| Arbeitspaket | Stand |
|---|---|
| W0a–W0c | **fertig** |
| W0d Plan-Review | Runde 1 fertig. **Status: pending review**, unabhängige Runde 2 durch Codex (W0d-2) offen |
| W1a + W1b Related Work §1–6 | **fertig** (`03_related_work.md`). Link-Klick-Prüfung offen (W1c, braucht Webzugang) |
| W2 Testaudit, W3-0 Bibliothek | als Nächstes |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Neueste Befunde (W1b):
- **Die Lücke steht weiter.** Keine geprüfte Arbeit kombiniert ein ergodisches Ziel, einen über Zielinstanzen
  amortisierten generativen Prior und belief-getriebene Neuplanung. Das Ergodik-Review von 2026 nennt die Verbindung
  gelernter Policies mit ergodischer Steuerung selbst eine offene Herausforderung. Positionierungstabelle in §6.4.
- **Die Inferenz ist bei kurzer Verfeinerung der größte Zeitposten.** dit630 braucht für 16 Kandidaten 0,33 s, Adam
  mit 25 Iterationen nur 0,055 s. Vergleiche über Iterationszahlen überschätzen den Vorteil des Priors. Deshalb wird
  überall Wanduhrzeit inklusive Inferenz gemessen.
- **Ein besserer ODE-Integrator bringt nichts** (Stage A, vorab registriert: Heun/Midpoint bei gleichem Aufwand nicht
  besser, roh sogar schlechter). CFG = 1 halbiert dagegen die Sampling-Zeit ohne messbaren Qualitätsverlust.
- **W6 entschieden:** (1) beste von N Kandidaten nach E_arclen auswählen, (2) billigere Inferenz (CFG = 1 und Caching),
  (3) Belief-Guidance beim Sampling. Der Code dafür liegt schon im Repo, wurde aber nie ausgewertet. Verworfen:
  bessere Integratoren, Distillation, neue Lehrerdaten (Cluster).

Probleme:
- WebSearch war auch in W1b gesperrt. Neue Quellen sind gegen lokale PDFs, die Bibliographie und die eigene
  Recherchenotiz vom 16.12. geprüft, jeweils mit Prüfkürzel. 5 Einträge sind als unverifiziert markiert.

## Stand 2026-12-19, Abend (Claude Code, W1a)

| Arbeitspaket | Stand |
|---|---|
| W0a–W0c | **fertig** |
| W0d Plan-Review | Runde 1 fertig. **Status: pending review**, unabhängige Runde 2 durch Codex (W0d-2) offen |
| W1a Related Work §1–3 | **fertig** (`03_related_work.md`). Links aus geprüften Primärquellen, aber noch nicht angeklickt (siehe Probleme) |
| W1b Related Work §4–6, W2 Testaudit, W3-0 Bibliothek | als Nächstes |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Neueste Befunde aus der Literatur:
- **Die Lücke steht.** Kein gefundenes Paper lernt *ein* bedingtes generatives Modell glatter ergodischer Bahnen
  über viele Zieldichten hinweg und nutzt es als Warm-Start im Active Sensing.
  - Der nächste Konkurrent (Aghazadeh et al. 2026) trainiert eine Abbildung *je Zieldichte*.
  - Sun et al. 2025 lösen jede Instanz neu (LQR), dort wird kein Netz trainiert.
- **Dressel & Kochenderfer 2018:** Ergodik ist für Informationsgewinn nur unter bestimmten Messmodellen optimal.
  Mit unserem GP-Punktsensor ist gieriges MI nahezu optimal für die Platzierung. Ein starkes `igreedy` wäre also
  erwartbar und muss in der Thesis vorab so eingeordnet werden.
- **Baselines:** Der vorhandene ergodische Feedback-Regler `smc` und TSVEC/Sun von naivem Start fehlen im
  Methodensatz M1. Ein GP-konsistentes gieriges MI fehlt ganz; ein IPP-Gutachter würde es erwarten. Empfehlungen
  in §3.8, Entscheidung vor E1.1.
- **„Informationsgewinn“ heißt in der IPP-Literatur gemeinsame GP-Entropie.** Unsere Summe der Randvarianzen ist nur
  ein Proxy. Die gemeinsame Entropie sollte als sekundärer Endpunkt mitlaufen.

Probleme:
- **WebSearch und WebFetch waren in dieser Sitzung gesperrt.** Geprüft wurde gegen lokale PDFs (Titelseiten,
  Literaturverzeichnisse des Reviews 2609.13295 und des AK-Papers) und gegen die Bibliographie vom 2026-12-01.
  Link-Klick-Prüfung und Suche nach neuen arXiv-Einträgen stehen als Folgeaufgabe aus.

## Stand 2026-12-19, später Nachmittag (Claude Code, W0d)

| Arbeitspaket | Stand |
|---|---|
| W0a, W0b, W0c | **fertig** |
| W0d Plan-Review | Runde 1 **fertig**, Plan überarbeitet. **Status: pending review**, weil Relay die Prüfung dem Plan-Autor gegeben hat. Unabhängige Runde 2 durch Codex (W0d-2) offen; sie blockiert nur die teuren Läufe ab E1.1 |
| W1 Related Work, W2 Testaudit/Aufräumen, W3-0 Bibliothek | als Nächstes |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Wichtigste Korrekturen aus dem Review (`reviews/plan_review_r1.md`):
- **Missionen fahren jetzt bis 60 Strecke statt fest 12 Runden.** Sonst würden Verfahren mit kürzeren Runden vor dem
  Auswertehorizont enden. Ihre Erholung wäre dann gar nicht messbar, und das alte Budget-Artefakt käme durch die
  Hintertür zurück.
- **SVGD-Kandidaten beeinflussen sich gegenseitig** (im Code von Adam-SVGD und TSVEC nachgewiesen). Verschiedene Inits
  dürfen deshalb nie im selben Batch laufen. Der primäre Konvergenz-Endpunkt (RQ2) nutzt jetzt 16er-Ensembles je Init,
  denn mit nur einem Kandidaten wäre es gar kein SVGD.
- **Sensormodell festgelegt** (Punktsensor, Rauschen 0,05). Vorher galt „Code-Default“, und die Defaults
  widersprechen sich. Den **Lawnmower** definiert jetzt die vorhandene Funktion, mit Anfahrt in Runde 1. Die
  Referenzvermessung wird auf Sättigung geprüft.
- Kosten für RQ2 waren unterschätzt (8 h statt 2 h). Neue Pflichtsumme ≈ 144 GPU-Stunden.

## Stand 2026-12-19, Mittag (Claude Code, W0c)

| Arbeitspaket | Stand |
|---|---|
| W0a Evidenzkarte · W0b Benchmark | **fertig** (W0b-Dateien jetzt committet) |
| W0c Forschungs- und Rechenplan | **fertig, Review W0d offen** (`02_research_plan.md`) |
| W1 Related Work, W2 Testaudit/Aufräumen | als Nächstes |
| W3-0 Bibliothek, W3-1 Missionsrunner, W4-0 RQ2-Runner | danach (mit Implementierungs-Review vor teuren Läufen) |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Kern des Plans (vorab registriert, ändert sich nach Sicht auf Hauptdaten nicht mehr):
- **RQ1 primärer Endpunkt:** anhaltende Erholung, wenn der Belief 90 % der Hellinger-Verbesserung erreicht, die eine
  dichte Referenzvermessung schafft. Gemessen über kumulierte Strecke (bis 60), zensiert, als eingeschränkte mittlere
  Strecke bis zur Erholung. 14 Verfahren × 2 Kernel × 25 Formen × 3 Seeds = 2 100 Missionen. 10 primäre Vergleiche mit
  Holm-Korrektur.
- **RQ2 primär:** Abstand der Rohausgabe zum besten bekannten Wert und Iterationen bis 1,5× davon, je Solver
  (Adam, TSVEC, Sun), gegen `tsp_fill` bzw. den besten Strahl als faire naive Gegner.
- **Bestätigung** auf 25 neu erzeugten, disjunkten Formen (alle 775 Datensatzformen sind schon Training oder
  Validierung; `val_flat` ist dafür ungeeignet).
- **Neuer Befund aus dem Code:** Messungen werden pro Runde auf 64 ausgedünnt. Kürzere Runden messen also dichter. Neue
  Läufe messen deshalb in festem Abstand entlang der Strecke.
- Rechenbedarf ≈ 155 GPU-Stunden Pflicht, verfügbar ≈ 180 h (21.–29.12.). Feste Reihenfolge, Rest wird als
  „nicht gelaufen“ berichtet. 30.12.–02.01. nur Reviews und Synthese.

## Stand 2026-12-19, 11:12 MEZ (Codex, W0b)

- W0a und W0b fertig. Als Nächstes W0c mit Forschungsplan und unabhängiger Prüfung in W0d.
- W1–W2 und W3–W7 offen. Keine laufenden Rechnungen. 52,7 GiB frei auf C: bei Messbeginn.
- 42 Messzeilen in 166 s, vier lokale Tests bestanden. Einzelmessungen zur Planung, Review offen.
- 900 Vier-Runden-Missionen mit sechs Methoden und beiden Kerneln kosten geschätzt 73,5 Minuten.
  Längere Missionen separat kalibrieren. Details und TSVEC-Warnung in `bench/README.md`.

## Stand 2026-12-19, nachmittags (Claude Code, Session W0a)

| Arbeitspaket | Stand |
|---|---|
| W0a Evidenzkarte, RQ3-Liste, Daten- und Checkpoint-Inventar | **fertig** (`01_evidence_map.md`) |
| W0b Rechenzeit-Benchmark (Codex) | als Nächstes |
| W0c Forschungs- und Rechenplan | danach |
| W1 Related Work, W2 Aufräumen | offen |
| Laufende Rechnungen | keine |

### W5a · Archivprüfung vom 19.12., vorläufig

- [Bericht und CSV](05_rq3_reanalysis.md) für neun Prüfpunkte. 40 Tests bestanden. Keine Änderungen in den Archiven laut Git.
- Auf Showcase bleibt der Vorteil von unet630 nach Längenabgleich bestehen. Bei dit630 umfasst das Intervall null. Der Faktor 15 gilt nur gegen eine unoptimierte Linie.
- Bei L=5 unterscheiden sich die Ergebnisse trotz gleicher Iterationszahl. Die Planerlänge variiert. Der Pilotvergleich zeigt trotz ähnlicher Einzelmediane einen gepaarten Nachteil für unet2.
- Unabhängige Prüfung von W5a und #15 offen. Nächste Codex-Aufgaben #18, #20 und #21. Git-Index weiterhin schreibgeschützt, Relay-Checkpoint nötig.

Neueste Befunde aus der Evidenzkarte (Schreibtisch-Prüfung, noch ohne neue Läufe):
- **Fast alle Headline-Zahlen der Roadmap stammen aus dem Setting mit bekanntem Ziel.**
  - Das gilt für „25 It. schlagen lintsvec@500 auf 30 % kürzeren Bahnen“ und für „0 It. 15× besser“.
  - Die „15×“ vergleichen mit der *unoptimierten* Geraden. Gegen eine informierte Init (`tsp_fill`) sind es nur ~2×.
  - Für Active Sensing (blind) gibt es noch keinen sauber gepaarten Vergleich bei gleicher Strecke mit beiden Kerneln.
- **Das Ergebnis „lintsvec-Vorsprung = Budget-Artefakt“ ist nur teilweise haltbar.**
  - Bei Strecke 4,0 pro Runde: Gleichstand.
  - Bei 5,0 pro Runde: Die Netze sind auf dem Cluster 9 % schlechter (signifikant). Lokal war der Unterschied nicht
    signifikant.
  - `tsp_fill` schlägt die Netze bei 4,0.
- **unet2 erreicht dit630 nach 20 Epochen nur nach 200 Adam-Iterationen** (Median E_arclen 0,104 vs 0,105).
  - Roh ist unet2 1,8× schlechter, nach 20 Iterationen 1,6× schlechter.
  - Grundlage: 1 Seed, Dev-Formen.
- **Die Metrik bestimmt das Ranking.** gpgoal gewinnt E_truth und verliert die Belief-Rekonstruktion. Der primäre
  Endpunkt für RQ1 muss deshalb die Belief-Rekonstruktion sein.
- **Daten:** 80 Archiv-DBs speichern pro Runde Belief-Gitter (μ, σ als 64×64) und die gefahrene Bahn, zusammen
  ~120 000 Runden. Damit lassen sich die Belief-Änderung (KL) und der Fehler zur Wahrheit ohne GPU nachrechnen. Nicht
  gespeichert sind Messwerte und GP-Hyperparameter.

Probleme:
- **Im Repo-venv fehlt `pytest`.** Neue Tests sind deshalb mit `unittest` geschrieben. Ob `pytest` nachinstalliert
  wird, entscheidet W2a (siehe `decisions.md`).
- `selfsup_3d` und `selfsup_v2_fix` liegen nicht lokal.

## Stand 2026-12-19 (Claude Code, Start)

- Relay-Autonomie-Modus gebaut: Auto-Fortsetzen statt Blockieren, Warten auf lange Läufe ohne Tokens, automatischer
  Push dieses Branchs. Die Regeln für alle drei Agenten sind installiert.
- Auftrag geschrieben; Agenten starten mit W0 (Evidenzkarte, Forschungsplan), W1 (Related Work) und W2 (Aufräumen).
- Antigravity hat bis ca. 2026-12-22 kein Wochenkontingent. Bis dahin arbeiten Claude Code und Codex.
