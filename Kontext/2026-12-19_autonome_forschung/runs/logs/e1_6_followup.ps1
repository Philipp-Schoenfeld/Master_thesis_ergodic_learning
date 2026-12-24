Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# CPU follow-up of the E1.6 chain (#69, #100, #110): registered CONF25 confirmations, no GPU, no missions.
# Starts when analyze_e1.py has written its tables (the chain then runs analyze_e1_stats.py).
# Holds a gpu_queue request while it computes: W6 V2 starts with the timing run e6_2_time_val, which must
# not share the CPU with this analysis. The request is removed in `finally`.
# Rules: decisions.md 21.12. 08:57, 22.12. 18:18, 23.12. 00:27. Existing output directories are not overwritten.
# Exit codes: 0 all steps done, 2 E1.6 chain ended without tables, 4 at least one step failed (see log).
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$an = "$k/runs/e1_6_conf/analysis"
$gate = "$logs/e1_6_conf_chain.log.exitcode"
$req = "$logs/gpu_queue/e1_6_followup.request"
$code = 'thesis_architecture/research_2026_12'
$env:PYTHONIOENCODING = 'utf-8'

Write-Output "[e16f] waiting for the E1.6 tables since $(Get-Date -Format o)"
while (-not (Test-Path "$an/stats/f1_primary_contrasts.csv") -and -not (Test-Path $gate)) { Start-Sleep -Seconds 20 }
if (-not (Test-Path "$an/summary.csv")) { Write-Output '[e16f] no tables'; exit 2 }
Set-Content -Encoding utf8 $req "e1_6_followup.ps1 requested at $(Get-Date -Format o)"
$failed = 0
try {
  $steps = @(
    @("$code/analyze_directional.py", '--family', 'F1', '--out', "$an/stats_directional"),
    @("$code/analyze_e1_truth.py", '--run', 'e1_6_conf', '--out', "$an/stats_truth"),
    @("$code/analyze_e1_truth_conf.py", '--out', "$an/stats_truth_conf"),
    @("$code/analyze_e1_info.py", '--run', 'e1_6_conf', '--duplicates='),
    @("$code/analyze_e1_info_conf.py", '--out', "$an/stats_info_conf")
  )
  foreach ($s in $steps) {
    Write-Output "[e16f] $($s[0]) start $(Get-Date -Format o)"
    & $py @s
    if ($LASTEXITCODE -ne 0) { Write-Output "[e16f] $($s[0]) failed with $LASTEXITCODE"; $failed += 1 }
  }
  while (-not (Test-Path $gate)) { Start-Sleep -Seconds 20 }
  Write-Output "[e16f] report_e16.py start $(Get-Date -Format o)"
  & $py "$code/report_e16.py" | Out-File -Encoding utf8 "$an/report_e16.md"
  if ($LASTEXITCODE -ne 0) { Write-Output "[e16f] report_e16.py failed with $LASTEXITCODE"; $failed += 1 }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
Write-Output "[e16f] done with $failed failed steps at $(Get-Date -Format o)"
if ($failed) { exit 4 }
exit 0
