param([string]$Before = 'e1_s2_gpmi_chain.log', [string]$Stage = 's1', [switch]$DryRun)
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# Runs one stage of e1_sens_chain.ps1 after another chain has ended (any exit code, or its process is gone).
# Reason (decisions.md 28.12.2026, #143): S1 takes about 33 GPU hours and would otherwise race the 2 h gpmi1
# length-scale run for the gpu_queue. Start it through relay_detach with the log of the stage (e1_sens_s1.log);
# ext_sequence.ps1 then finds a live owner of that log and waits for it instead of starting a second run.
$logs = 'Kontext/2026-12-19_autonome_forschung/runs/logs'
$log = "$logs/$Before"
$id = [int]"$(Get-Content "$log.pid" -Raw)".Trim()
Write-Output "[after] $Stage waits for $log (pid $id) since $(Get-Date -Format o)"
if ($DryRun) {
  Write-Output "[after] alive: $([bool](Get-Process -Id $id -ErrorAction SilentlyContinue)), finished: $(Test-Path "$log.exitcode")"
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$logs/e1_sens_chain.ps1" -Stage $Stage -DryRun
  exit $LASTEXITCODE
}
while (-not (Test-Path "$log.exitcode") -and (Get-Process -Id $id -ErrorAction SilentlyContinue)) { Start-Sleep -Seconds 120 }
Write-Output "[after] $Before ended, start $Stage at $(Get-Date -Format o)"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$logs/e1_sens_chain.ps1" -Stage $Stage
exit $LASTEXITCODE
