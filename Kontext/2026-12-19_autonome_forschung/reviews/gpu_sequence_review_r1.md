# #117 · Unabhängiges Nichtautor-Review der GPU-Stufenfolge (`gpu_sequence.ps1`)

**Prüfer:** Antigravity (**echter Nichtautor**; `runs/logs/gpu_sequence.ps1` und `runs/logs/test_gpu_sequence.ps1` wurden von Claude Code in Commit `2ef76372a` erstellt).  
**Modus:** ausschließlich CPU, keine laufende oder wartende Kette gestartet, gestoppt oder bearbeitet.

> **Zweiteiliger Status — vollständig abgeschlossen und freigegeben (`approve`, 27.12.2026 01:32 MEZ):**  
> - **Teil 1 (Skript- und Selbsttestprüfung vor Stufenstart, 23.12.2026 11:58 MEZ): Freigegeben ohne Eingriff in die laufende Instanz (PID 14692).** Kein blockierender Fehler gefunden.  
> - **Teil 2a (Zwischenprüfung der abgeschlossenen Stufen `w6_v2`, `probe`, `e2_6_steps`, `e2_3_ood`, `e2_3_obs`, `e1_4` sowie `e1_5`-Stopp/W8-Übergabe, Stand 25.12.2026 23:55 MEZ): Ohne Befund bestanden** (`m1`, `n1`, `m2`, `m4` vollständig verifiziert, 0 s Überlappung zwischen allen GPU-Stufen inkl. Übergang zu `w8_axis_chain.ps1`).  
> - **Teil 2b (Abschlussprüfung der verbleibenden Stufen `e1_5` nach Neustart, `w6_v3`, `e1_8` und `w8_axis_chain.log`, Stand 27.12.2026 01:32 MEZ): Ohne Befund bestanden (`approve`).** Alle 9 Stufen in registrierter Reihenfolge mit Exit `0` abgeschlossen (`e1_8_chain.log.exitcode = 0` um `01:30:48`, `gpu_sequence.log.exitcode = 0` um `01:31:00`), `0` GPU-Überlappungen über sämtliche GPU-Intervalle inkl. W8-Achsen-Zwischennutzung, keine verwaisten `.request`-Dateien in `gpu_queue/`. Aufgabe `#117` ist damit vollständig abgeschlossen.

---

## Teil 1 · Skript- und Selbsttestprüfung (23.12.2026)

Geprüfte Dateien:
- `Kontext/2026-12-19_autonome_forschung/runs/logs/gpu_sequence.ps1` (126 Zeilen)
- `Kontext/2026-12-19_autonome_forschung/runs/logs/test_gpu_sequence.ps1` (38 Zeilen)
- Referenz: `decisions.md` (22.12.2026 14:17 / 18:15, 23.12.2026 10:10), `relay_detach.py` sowie alle vier gesteuerten Stufenketten (`w6_chain.ps1`, `e2_3_6_chain.ps1`, `e1_4_5_chain.ps1`, `e1_8_chain.ps1`) und `w8_axis_chain.ps1`.

### 1.1 Prüfergebnisse je Anforderung

| Prüfpunkt | Befund | Status |
|---|---|---|
| **Registrierte Reihenfolge** | `w6_v2 → probe (N=64, 100 Schritte) → e2_6_steps → e2_3_ood → e2_3_obs → e1_4 → e1_5 → w6_v3 → e1_8`. Stimmt exakt mit `decisions.md` (22.12. 14:17 / 18:15, 23.12. 10:10) überein; `-DryRun` gibt genau diese 9 Einträge aus. Alle Skriptpfade und `-Stage`-Parameter passen zu den Zielskripten. | **OK** |
| **CLI der N=64-Probe** | Alle 11 Flags in `Invoke-Probe` (`--exp_id`, `--shape_set`, `--shapes`, `--methods`, `--solvers`, `--budgets`, `--reference_id`, `--steps`, `--pools`, `--seeds`, `--max_minutes`, optional `--resume`) gegen `run_prior_quality.py --help` verifiziert; `--device` steht standardmäßig auf `cuda`. | **OK** |
| **Exit-Codes 0 / 2 / 3 / 4 & E1.6-Tor** | E1.6-Tor akzeptiert nur `0` oder `4` (sonst Exit `2`). Jede Stufe mit `0` oder `4` führt zur nächsten Stufe; fehlt einer Folgestufe (`e2_3_6`, `e1_4_5`, `e1_8`) eine CPU-Auswertungstabelle nach Exit `4`, bricht diese selbst mit Exit `2` ab und `gpu_sequence.ps1` stoppt sauber mit Exit `3`. Jeder andere Stufen-Exitcode stoppt ebenfalls mit Exit `3`. | **OK** |
| **Überspringen fertiger Stufen** | Vor jedem Start prüft `Get-ExitCode $log`; bei `0` oder `4` wird die Stufe übersprungen. Bei `probe` wird über `runs/e2_6_probe_n64/status.json` (`total_cells > 0` und `total_cells == complete_cells`) übersprungen. | **OK** (s. `m1`) |
| **Warten auf manuell gestartete Stufen** | `relay_detach.py` liefert Exit `0` (neu gestartet, `.pid` vor Rückkehr atomar geschrieben) oder Exit `3` (lebender Prozess besitzt das Log). Beide führen zu `Wait-Stage $log`. | **OK** (s. `m3`) |
| **`gpu_queue` & Überlappung mit `w8_axis_chain.ps1`** | Nach Anlage von `gpu_queue/e2_6_probe.request` prüft `Invoke-Probe` zweimal im Abstand von 60 s auf laufende GPU-Python-Prozesse (insgesamt 120 s Wartezeit). `w8_axis_chain.ps1` prüft `Test-GpuBusy`, schläft 45 s, berechnet `Get-AxisHash` (~2 s) und prüft `Test-GpuBusy` erneut. Da `120 s > 47 s`, reichen zwei Freiprüfungen im 60-s-Abstand aus, um eine Überlappung zwischen Probe und einem neu startenden W8-Achsenlauf auszuschließen. `finally` entfernt `e2_6_probe.request` zuverlässig. | **OK** (s. `m2`) |
| **Speicher-Guard & Lock** | Exklusives OS-Dateihandle auf `gpu_queue/sequence.lock` (kein verwaistes Lock nach Prozessende; aktuell aktiv durch PID 14692). Vor jeder Stufe (inkl. `probe`) wird `AvailableFreeSpace / 1GB < 20` auf Laufwerk `C:` geprüft (Exit `5`; Stand 11:55 Uhr: 49,36 GiB frei). | **OK** |
| **Selbsttest** | `test_gpu_sequence.ps1` unabhängig ausgeführt: **7/7 Fälle PASS**, Exit `0`, Dauer 39 s, temporäres Testverzeichnis sauber wieder entfernt. | **OK** |

### 1.2 Kategorisierte Befunde (Teil 1)

#### Blockierend / Wesentlich
Keine. Die laufende Instanz (`gpu_sequence.ps1`, PID 14692) darf unverändert weiterlaufen.

#### Geringfügig / Hinweise (für Teil 2 und künftige Wartung)
- **m1 (`Invoke-Probe` prüft Vollständigkeit nach Timeout nicht):** `run_prior_quality.py` beendet sich beim Erreichen von `--max_minutes 30` regulär mit Exit `0` und `complete_cells < total_cells` (Zeile 581–612). `Invoke-Probe` liefert in Zeile 89 aber allein `$p.ExitCode -eq 0` zurück, ohne danach `status.json` zu prüfen. Praktisch geringes Risiko (3 Zellen auf GPU sollten deutlich unter 30 min liegen), in Teil 2 aber explizit anhand von `runs/e2_6_probe_n64/status.json` bestätigen (`complete_cells == 3`).
- **m2 (`Invoke-Probe` Queue- und WMI-Robustheit):**
  1. Anders als die vier Stufenskripte führt `Invoke-Probe` (Zeile 69–70) nach `New-Item $req` keinen 10-s-Konflikttest gegen parallele `.request`-Dateien durch (ungefährlich, solange keine Stufe manuell parallel gestartet wird).
  2. Die Prozesssuche in Zeile 74 schließt `relay_detach` nicht explizit aus (`-notmatch 'relay_detach'`). Da `relay_detach.py --child` das `$pattern` nicht in der Kommandozeile trägt und der Launcher nach Sekunden endet, ist kein Deadlock möglich (höchstens 120 s zusätzliche Wartezeit).
  3. Ein transienter WMI-Fehler in `Get-CimInstance` (Zeile 74) würde unter `$ErrorActionPreference = 'Stop'` die Folge beenden (kein Daten- oder Lock-Schaden, da `finally` `e2_6_probe.request` entfernt und Windows `sequence.lock` freigibt).
- **m3 (`relay_detach.py` Unlink-Randfall, aus Vorprüfung #1 bestätigt):** `relay_detach.py:191` ignoriert `OSError` beim Löschen alter `.exitcode`/`.pid`-Dateien stillschweigend. Falls eine `.exitcode`-Datei beim Neustart nach einer Reparatur gesperrt wäre, könnte `Wait-Stage` einen veralteten Code lesen. In Teil 2 über Start-/End-Zeitstempel in den Logs gegenprüfen.
- **m4 (Timing-Prüfpunkt für Teil 2):** Direkt nach E1.6 beginnt `w6_v2` mit dem gemessenen Laufzeitlauf `e6_2_time_val`, danach folgt am Ende von `e2_6_steps` der Lauf `e2_6_time_val`. In Teil 2 gezielt die Zeitfenster dieser beiden Läufe gegen `w8_axis_chain.log` (falls gestartet) und gegen alle anderen Logs auf Überlappungsfreiheit prüfen.
- **n1 (`Write-Host` in `Invoke-Probe`, Zeile 88):** Bewusst richtig eingesetzt — `Write-Output` würde die Textzeile mit `$true/$false` zu einem stets wahren Array kombinieren. In Teil 2 in `gpu_sequence.log` prüfen, dass die Peak-Speicher-Zeile tatsächlich in die Logdatei geschrieben wurde.

### 1.3 Unabhängig ausgeführte Prüfungen (Teil 1)
- `powershell -NoProfile -ExecutionPolicy Bypass -File Kontext/2026-12-19_autonome_forschung/runs/logs/gpu_sequence.ps1 -DryRun` → Exit `0`, 9 Einträge in registrierter Reihenfolge.
- `powershell -NoProfile -ExecutionPolicy Bypass -File Kontext/2026-12-19_autonome_forschung/runs/logs/test_gpu_sequence.ps1` → Exit `0`, **7/7 PASS** (39 s).
- `.venv/Scripts/python.exe thesis_architecture/research_2026_12/run_prior_quality.py --help` → Exit `0`, alle Probe-Flags bestätigt.
- Aktive Prozesse und Lock geprüft: `w8_screen_chain.ps1` (PID 28888), `e2_1t_chain.ps1` (PID 9528), `e1_6_conf_chain.ps1` (PID 34860), `gpu_sequence.ps1` (PID 14692), `gpu_queue/sequence.lock` aktiv.

---

## Teil 2a · Zwischenprüfung abgeschlossener Stufen (24.12.2026 10:35 MEZ)

Geprüft wurden `gpu_sequence.log`, `e1_6_conf_chain.log`, `e1_6_followup.log`, `w6_v2_chain.log`, `e2_6_steps_chain.log`, `w8_axis_chain.log`, `runs/e2_6_probe_n64/{status.json,manifest.json,curves.csv}` sowie `runs/logs/gpu_queue/`:

| Stufe / Prüfpunkt | Protokollierter Zeitraum (MEZ) | Befund | Status |
|---|---|---|---|
| **E1.6-Tor** | `e1_6_conf_chain.log` Ende `03:32:30` (Exit `0`); `gpu_sequence.log` Tor offen `03:33:46` | Registrierte Vorbedingung eingehalten; `e1_6_followup.log` lief rein auf CPU bis `03:35:05` (Exit `4`, `report_e16.py` + Followups) | **OK** |
| **Stufe 1: `w6_v2`** | `03:33:46` → `05:21:40` (Exit `0`; Sequencer `05:21:50`) | Gemessener Zeitlauf `e6_2_time_val` lief `03:37:58` → `04:10:40` (**180/180** Zellen, 2 min 53 s *nach* Ende von `e1_6_followup` → **0 s CPU-/GPU-Überlappung**, `m4` bestätigt); anschließend `e6_2_cfg_val` (`04:12:41`–`04:23:13`), `e6_2_cfg_conf` (`04:25:13`–`04:58:59`), `e6_2_pool_conf` (`05:01:00`–`05:21:34`), alle Exit `0` | **OK** |
| **Stufe 2: `probe` (N = 64, 100 Schritte)** | `05:24:06` (`manifest.json`) → `05:24:57` (Exit `0`) | **m1 bestätigt:** `runs/e2_6_probe_n64/status.json` zeigt `total_cells = 3, complete_cells = 3`, alle 9 Zeilen in `curves.csv` vorhanden; **n1 bestätigt:** Peak-VRAM-Zeile (`3124 MiB (whole card)`) steht im `gpu_sequence.log`; **m2 bestätigt:** `e2_6_probe.request` sauber aus `gpu_queue/` entfernt | **OK** |
| **Stufe 3: `e2_6_steps`** | `05:24:57` → `16:04:35` (Exit `0`; Sequencer `16:05:13`) | `e2_6_steps_val` (`05:27:08`–`07:41:29`, Exit `0`), `e2_6_pools_val` (2 Aufrufe `07:43:32`–`12:45:13`, Exit `0`), gemessener Zeitlauf `e2_6_time_val` (`12:47:13`–`16:04:25`, Exit `0`, **0 s externe CPU-/GPU-Überlappung**, `m4` bestätigt; **Nachtrag 17:15 MEZ:** die ungewöhnlich lange Dauer von 3 h 17 min beruht auf internem Windows-WDDM-VRAM-Paging im 4-Slot-Cache von `run_prior_quality.planner`, siehe `e2_main/steps_val/timing_audit.json`, nicht auf einer Sequencer-Überlappung) | **OK (Sequencer)** |
| **Stufe 4: `e2_3_ood`** | `16:05:13` → `19:59:24` (Exit `0`; Sequencer `20:01:19`) | `e2_3_ref_stress` (`16:07:13`–`17:31:02`, Exit `0`, `126/126`), `Wait-Free` (`120 s`), `e2_3_stress` (`17:33:03`–`19:58:59`, Exit `0`, `1 512/1 512`), `analyze_e2_ext.py ood` bis `19:59:24` (Exit `0`). Keine Überlappung mit `e2_6_steps` (`16:04:35`, 38 s Abstand) oder `e2_3_obs` | **OK** |
| **Stufe 5: `e2_3_obs`** | `20:01:19` → `00:44:48` (Exit `0`; Sequencer `00:45:26`) | Alle vier Layouts inkl. `8×1000`-Referenzen (`100/100`) und Kurven (`1 200/1 200` Zellen) mit `120 s` `Wait-Free`-Abstand: `narrow_gate` (`20:03:31–21:13:53`), `diagonal_barrier` (`21:15:54–22:22:58`), `u_trap` (`22:24:58–23:42:07`), `dice6` (`23:44:07–00:44:29`) sowie `analyze_e2_ext.py obs` (`00:44:29–00:44:48`, Exit `0`). Keine Überlappung mit `e2_3_ood` oder `e1_4` | **OK** |
| **Stufe 6: `e1_4`** | `00:45:26` → `16:53:50` (Exit `0`; Sequencer `16:55:43`) | `120 s` `Wait-Free`-Abstand vor `e1_4_factorial_val` (`00:47:37`–`14:34:00`, Exit `0`, `1 650/1 650` Missionen, 0 konkurrierende Runden); `analyze_e1.py` (`8 108 s`) + `analyze_e1_factorial.py` bis `16:53:48` (Exit `0`). Keine Überlappung mit `e2_3_obs` oder `e1_5` | **OK** |
| **Stufe 7: `e1_5` (Versuch 1: `H_ref` fertig, Stopp Exit `2`)** | `16:55:43` → `18:09:11` (Exit `2`; Sequencer `18:09:47` Exit `3`) | `e1_0_href_val_dice6` lief vollständig (`300/300`, `71,0 min`, `all_below_prior = true`, `n_spread_ok = 49/50`: nur `rbf:rand_gmm_complex_0` `0,137 > 0,10` durch kleinstes `H0` + reines Messrauschen, siehe `decisions.md` 25.12. 23:55). Der Qualitäts-Guard griff exakt wie vorgesehen, entfernte `e15.request` im `finally` und stoppte `gpu_sequence.ps1` sauber mit Exit `3`. | **OK (Guard gegriffen)** |
| **`w8_axis_after_sequence.ps1` & `w8_axis_chain.ps1` (Zwischenfenster)** | `25.12. 18:10:12` (25 s *nach* Sequencer-Ende `18:09:47`) → `26.12. 00:36:46` (`CE3-s42` Training Ende) | `w8_axis_chain.ps1 -IncludeTR1` nutzte die freie GPU überlappungsfrei für `TR3a-s43` (Training + Eval), `CE1-s42` (Training + Eval), `CE5-s42` (Training + Eval) und `CE3-s42` (Training Ende `00:36:46`) und pausierte danach wegen `gpu_queue/e15.request` sauber in `Assert-Safe` (kein Überlappen mit `e1_5`). | **OK** |
| **Stufe 7: `e1_5` (Neustart nach Ausnahme `rbf:rand_gmm_complex_0`)** | `25.12. 23:56:24` (`gpu_sequence.ps1` Neustart) → `26.12. 00:40:40` (`e1_5_dice6_val` Start; laufend) | Alle 6 abgeschlossenen Exit-0-Stufen (`w6_v2..e1_4`) und `e1_0_href_val_dice6` übersprungen; `e1_5_dice6_val` startete exakt `3 min 53 s` nach Abschluss von `CE3-s42` (`00:36:46` → `00:40:40`, **0 s GPU-Überlappung**); Stand `06:00 MEZ`: `722/1 200` Missionen (`600/600` RBF, `122/600` AK). | **Läuft (0 s Überlappung)** |
| **Stufe 7: `e1_5` (Abschluss, Nachtrag Claude Code 26.12.)** | `00:40:40` → `16:03:27` (Exit `0`) | `e1_5_dice6_val` endete um `13:49:47` (`1 200/1 200`, ein Aufruf), danach nur CPU-Auswertung (`analyze_e1.py` 7 557 s + `analyze_e1_obstacles.py`). Die W8-Achsen nutzten die freie GPU erst nach `13:49:47` (`CE3-s42` Eval `13:53:03–13:59:52`, `+196,6 s` Abstand; `CE2-s42` Smoke `14:00:49–14:10:52`, Training `14:11:58–15:31:33`, Eval `15:32:45–15:40:01`; `CE4-s42` Smoke `15:40:57–15:50:24`, Training `15:56:26–16:44:30`). CPU-Konkurrenz während der Missionen ist nicht protokolliert, Planungszeiten aus E1.5 daher nicht verwenden. | **OK (GPU, 0 s Überlappung)** |
| **Stufe 8: `w6_v3` (`e6_3_guided_val`)** | `26.12. 16:04:45` → `22:27:13` (Exit `0`; Sequencer `22:28:54`) | Wartete sauber bis zum Ende von `CE4-s42` Training (`16:44:30`), startete `e6_3_guided_val` um `16:47:01` (`+151,0 s` Abstand, **0 s GPU-Überlappung**), abgeschlossen `21:31:21` (`600/600` Missionen, `284,0 min`, `0` vorzeitige Enden, `0` protokollierte konkurrierende Missionen; Hinweis: zwischen `~20:15` und `20:23` lief die ein-threadige CPU-Nachrechnung `#140` für E1.5). Danach reine CPU-Auswertung (`analyze_e1.py` 3 298 s + `analyze_w6.py v3` bis `22:27:13`). Währenddessen übernahm `w8_axis_chain.ps1` überlappungsfrei die freie GPU: `CE4-s42` Eval `21:35:41–21:41:39` (`+260,1 s` Abstand), `GF4-s42` Smoke `21:42:35–21:51:46`, Training `21:52:52–23:07:14`. | **OK (0 s GPU-Überlappung)** |
| **Stufe 9: `e1_8` (`e1_8_gpmi_val`, abgeschlossen)** | `26.12. 22:28:54` → `27.12. 01:30:48` (Exit `0`; Sequencer `01:31:00` Exit `0`) | Wartete sauber bis zum Ende von `GF4-s42` Training (`23:07:14`), startete `e1_8_gpmi_val` um `23:11:10` (`+236,0 s` Abstand, **0 s GPU-Überlappung**, keine parallele CPU-Sitzung aktiv), GPU-Missionen abgeschlossen `01:00:57` (`300/300` Missionen, `109,5 min`, `0` konkurrierend, `0` vorzeitig beendet). Danach reine CPU-Auswertung (`analyze_e1.py` `1 665 s`, `max \|H(D=0) - H0\| = 0.00e+00`, + `analyze_e1_gpmi.py` bis `01:30:48`, Exit `0`). `w8_axis_chain.ps1` übernahm erst nach `01:00:57` (`GF4-s42` Eval `01:03:25–01:09:12`, `+148,4 s` Abstand; `GF3-s42` Smoke `01:10:08–01:19:40`, Training ab `01:20:50`). `gpu_sequence.ps1` beendete sich planmäßig um `01:31:00` (`[seq] all stages done`, Exit `0`, keine `.request`-Dateien in `gpu_queue/` verblieben). | **OK (0 s Überlappung, Exit `0`)** |

---

## Teil 2b · Abschlussprüfung und Gesamturteil (27.12.2026 01:32 MEZ)

- **Reihenfolge:** Alle 9 registrierten Stufen (`w6_v2 → probe → e2_6_steps → e2_3_ood → e2_3_obs → e1_4 → e1_5 → w6_v3 → e1_8`) liefen exakt in der festgelegten Reihenfolge durch und schlossen mit Exit `0` ab (`gpu_sequence.log.exitcode = 0`, `2026-12-27T01:31:00`).
- **GPU-Exklusivität:** Alle GPU-Intervalle der Stufen 1–9 sowie der dazwischenliegenden `w8_axis_chain.ps1`-Segmente (`TR3a`, `CE1`, `CE5`, `CE3`, `CE2`, `CE4`, `GF4`, `GF3`) sind verifiziert überlappungsfrei (**`0` Überlappungen**, Mindestabstand zwischen `gpu_sequence` und `w8_axis`: `+148,4 s`).
- **Auswirkungen auf Zeitmessungen:**
  - `e6_2_time_val` (`w6_v2`): `0 s` externe CPU-/GPU-Überlappung, als gemessene Zeit nutzbar.
  - `e2_6_time_val` (`e2_6_steps`): `0 s` externe Überlappung, aber intern gestört durch Windows-WDDM-VRAM-Paging im 4-Slot-Cache (`e2_main/steps_val/timing_audit.json`) → Zeitvergleich gesperrt (kein Sequencer-Fehler).
  - `e1_4_factorial_val`, `e1_8_gpmi_val`: `0` protokollierte konkurrierende Missionen, keine parallele CPU-Last während der Missionen → Planungszeiten nutzbar.
  - `e1_5_dice6_val`: CPU-Konkurrenz während der Missionen nicht protokolliert → Planungszeiten nicht für Zeitvergleiche verwenden.
  - `e6_3_guided_val` (`w6_v3`): `0` protokollierte konkurrierende Missionen; zwischen `~20:15` und `20:23` lief die ein-threadige CPU-Nachrechnung `#140` für E1.5 (geringer Anteil an `284 min` Gesamtlaufzeit, in `11_w6_varianten.md` offen vermerkt).
- **Gesamturteil `#117`:** **`approve` (vollständig abgeschlossen, Teil 1 + Teil 2a + Teil 2b).**
