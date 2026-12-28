# Unabhängiges Nichtautor-Review: H_ref-Streuungsregel für S2 und E1.7 (`281e08639`)

- **Prüfer (Nichtautor):** Antigravity (Autor von `281e08639`: Claude Code)
- **Datum:** 28.12.2026 · 06:00 MEZ
- **Geprüfte Dateien:** `Kontext/2026-12-19_autonome_forschung/runs/logs/e1_sens_chain.ps1`, `decisions.md` (Eintrag 28.12.2026 05:55 MEZ), `99_abschlussbericht.md` (§11 Punkt 3) sowie Gegenprüfung der übrigen aktiven/wartenden Ketten (`e1_s2_gpmi_chain.ps1`, `e1_9_conf_chain.ps1`, `ext_sequence.ps1`, `w8_full_chain.ps1`).
- **Modus:** Rein statische Analyse + PowerShell-AST- und Logikprüfung ohne PyTorch/JAX (Respektierung des knappen Arbeitsspeichers neben dem laufenden GPU-Job `e1_9_smc_tsp_conf`; keine gesperrten oder fingerprinteten Python-Module verändert).

## Urteil

- **`e1_sens_chain.ps1` (`281e08639`, 5-%-Streuungsregel für `H_ref` in S2 und E1.7): `approve`** (freigegeben vor Start von E1.7 und für einen ggf. nötigen Neustart von S2), mit zwei kleinen Berichtsauflagen (`m1`, `m2`).
- **Nebenbefund (`M1`, direkt behoben):** In `runs/logs/e1_s2_gpmi_chain.ps1` Zeile 104 enthielt `Test-Prerequisites` noch den gleichen PowerShell-Pipeline-Fehler (`Write-Output` vor `return $false`), den Claude Code zuvor in `Test-DiskOk` behoben hatte. Auf `Write-Host` korrigiert und per AST + Funktionstest verifiziert.

## Prüfungen im Einzelnen

1. **Präregistrierung vor Datenerhebung verifiziert:** Alle sechs relevanten Ausgabeordner (`runs/e1_0_href_val_ls004`, `runs/e1_0_href_val_ls016`, `runs/e1_0_href_stress`, `runs/e1_s2_ls004_val`, `runs/e1_s2_ls016_val`, `runs/e1_7_stress`) existieren zum Prüfzeitpunkt nicht (`exists=False`). Die Regel in `decisions.md` (28.12.2026 05:55 MEZ) steht damit sauber vor jeder Referenz- oder Missionsrechnung.
2. **Code- und Grenzwertprüfung (`e1_sens_chain.ps1:189-200`):**
   - `as_reference.py` schreibt `complete_cells`, `all_below_prior`, `n_targets` (`25` für S2 `rbf`, `252` für E1.7 `rbf,ak`) und `n_spread_ok` in `status.json`; keine Änderung an fingerprinted Code (`as_reference.py`, `run_blind_sensitivities.py`, `analyze_e1_sensitivities.py` unverändert).
   - `Write-Host` in Zeile 195 schreibt ausschließlich in den Information-Stream und verschmutzt den booleschen Rückgabewert von `Invoke-Job` nicht.
   - Zehn synthetische Grenzwertfälle direkt gegen den geänderten Ausdruck geprüft (**10/10 PASS**, Rückgabetyp stets `[bool]`):
     - S2 (`expected=150, n_targets=25`): `0` und `1` Ausnahmen → `$true`; `2` Ausnahmen → `$false`; negativer Wert (`n_spread_ok=26`) → `$false`; `all_below_prior=$false` → `$false`; fehlende `h_ref.json` → `$false`; fehlendes `n_spread_ok` (`$null`) oder fehlendes `n_targets` (`$null`) → `$false`.
     - E1.7 (`expected=1512, n_targets=252`): `12` Ausnahmen (`Floor(0.05 * 252) = 12`) → `$true`; `13` Ausnahmen → `$false`.
   - `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .../e1_sens_chain.ps1 -Stage s2 -DryRun` und `-Stage e17 -DryRun` liefern beide Exit `0` mit den erwarteten Befehlen.
   - Bei einem Abbruch des bereits seit `03:58` wartenden S2-Prozesses (PID `44384`, alte strenge Fassung im Speicher) wegen einer einzelnen erlaubten Streuungsausnahme liefert `--resume` im Neustart alle vorhandenen Zell-JSONs wiederverwertbar zurück und passiert die neue Prüfung sauber.
3. **AST-Prüfung aller fünf aktiven/wartenden `.ps1`-Skripte:**
   - Alle fünf Dateien (`e1_sens_chain.ps1`, `e1_s2_gpmi_chain.ps1`, `e1_9_conf_chain.ps1`, `ext_sequence.ps1`, `w8_full_chain.ps1`) haben `0` Parserfehler.
   - `e1_sens_chain.ps1::Invoke-Job` hat nur ein `Write-Output` unmittelbar vor `exit 5` (kein Return-Pfad); `w8_full_chain.ps1::Invoke-Py` leitet `Write-Output` über `| Out-Host` ab.
   - **Befund `M1` (behoben):** `e1_s2_gpmi_chain.ps1::Test-Prerequisites` (Zeile 104) gab bei fehlender Voraussetzung via `Write-Output` eine Textzeile **und** `$false` zurück (`@("...", $false)` → PowerShell wertet das zweielementige Array in `if (-not (Test-Prerequisites))` als `$true`, sodass Exit `2` nicht gegriffen hätte). Auf `Write-Host` geändert; AST meldet danach `0` Warnungen in `e1_s2_gpmi_chain.ps1`, `-DryRun` (für `coupled`, `misspec`, `all`) Exit `0`, und der direkte Test bei fehlender Datei liefert skalar `[bool]$false`. Hinweis: Der seit `27.12. 05:40` wartende Prozess (PID `46644`) hält noch die alte Fassung im Speicher; die Korrektur greift bei jedem Neustart.
4. **Speicherhinweis in `99_abschlussbericht.md §11 Punkt 3`:** Sachlich zutreffend und konsistent mit dem Live-Systemzustand (`FreePhysicalMemory ≈ 1,7 GB`, `FreeVirtualMemory ≈ 1,2 GB`, `G:` fast voll, `C:` `~63,4 GiB` frei).

## Berichtsauflagen (Minor, für die Auswertung von S2 und E1.7)

- **`m1` (Kernel-Aufschlüsselung in E1.7):** `status.json` von `as_reference.py` speichert `n_spread_ok` nur gepoolt über beide Kernel (`252` Ziele). Bei E1.7 sind damit formal bis zu `12` Ausnahmen zulässig; lägen alle `12` in einem einzigen Kernel (z. B. AK: `12/126 = 9,5 %`), bliebe das im gepoolten Wert verdeckt. Der E1.7-Bericht muss daher die Ausnahmezahl direkt aus `h_ref.json` **getrennt für RBF und AK** nennen und die vorab registrierte Sensitivität ohne diese Formen durchführen.
- **`m2` (Duplikateinheit in S2):** Trifft die einzige zulässige Ausnahme in S2 auf `A` oder `greek_upper_0` (identische Dichte), muss die Sensitivitätsrechnung ohne Ausnahmeformen die zusammengelegte Dichteeinheit `A+greek_upper_0` als Ganzes ausschließen (nicht nur einen Alias), um keine halbe Einheit zu erzeugen.
