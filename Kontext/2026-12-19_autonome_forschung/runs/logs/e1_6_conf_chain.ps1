Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# E1.6: RQ1 confirmation on CONF25 (plan section 1; raw arms per decisions.md 21.12.2026 08:57).
# Gate: e2_1t_chain.log.exitcode (#60), or that chain's process no longer exists. Then GPU request via
# the W8 gpu_queue protocol and two free checks before every runner invocation (one GPU job at a time).
# Order: E1.0 H_ref for CONF25 (frozen before any mission) -> 1200 missions -> CPU analysis.
# The GPU request is released before the CPU analysis.
# Exit codes: 0 all done, 2 H_ref incomplete, 3 missions incomplete, 4 analysis failed.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/e1_6.request"
$gate = "$logs/e2_1t_chain.log.exitcode"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_missions|as_reference|w8_frozen_panel|eval_w8|w8[\\/.]train'
$code = 'thesis_architecture/research_2026_12'

function Test-GateAlive {
  @(Get-CimInstance Win32_Process -Filter "Name like 'powershell%'" |
    Where-Object { $_.CommandLine -match '-File .*e2_1t_chain\.ps1' }).Count -gt 0
}
function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
              Where-Object { $_.CommandLine -match $pattern })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 } else { $free += 1; Start-Sleep -Seconds 60 }
  }
}
function Invoke-Runner([string]$id, [string[]]$a) {
  foreach ($i in 1..5) {
    Wait-Free
    $args1 = @($a)
    if (Test-Path "$k/runs/$id/manifest.json") { $args1 += '--resume' }
    Write-Host "[e16] $id invocation $i start $(Get-Date -Format o)"
    & $py @args1 | Out-Host
    Write-Host "[e16] $id invocation $i exit $LASTEXITCODE at $(Get-Date -Format o)"
    $st = "$k/runs/$id/status.json"
    if ((Test-Path $st) -and (Get-Content $st -Raw | ConvertFrom-Json).complete) { return $true }
  }
  return $false
}

Write-Output "[e16] waiting for the E2.1-T chain since $(Get-Date -Format o)"
while (-not (Test-Path $gate) -and (Test-GateAlive)) { Start-Sleep -Seconds 120 }
Write-Output "[e16] gate open at $(Get-Date -Format o), exit code file present: $(Test-Path $gate)"
New-Item -ItemType Directory -Force $queue | Out-Null
Set-Content -Encoding utf8 $req "e1_6_conf_chain.ps1 requested at $(Get-Date -Format o)"
try {
  $ok = Invoke-Runner 'e1_0_href_conf' @("$code/as_reference.py", '--exp_id', 'e1_0_href_conf',
    '--shape_set', 'CONF25', '--max_minutes', '180')
  if (-not $ok) { exit 2 }
  $ok = Invoke-Runner 'e1_6_conf' @("$code/run_blind_missions.py", '--exp_id', 'e1_6_conf',
    '--shape_set', 'CONF25', '--seeds', '0,1,2', '--methods', 'M1c,dit630@0,old500@0',
    '--kernels', 'rbf,ak', '--max_minutes', '900')
  if (-not $ok) { exit 3 }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
$steps = @(
  @("$code/analyze_e1.py", '--run', 'e1_6_conf', '--href', 'e1_0_href_conf', '--threads', '4'),
  @("$code/analyze_e1_stats.py", '--run', 'e1_6_conf'),
  @("$code/analyze_e1_rounds.py", '--run', 'e1_6_conf', '--no_figures'),
  @("$code/analyze_e1_conf.py", '--run', 'e1_6_conf', '--val_run', 'e1_1_main_val')
)
foreach ($s in $steps) {
  & $py @s
  if ($LASTEXITCODE -ne 0) { Write-Output "[e16] $($s[0]) failed with $LASTEXITCODE"; exit 4 }
}
Write-Output "[e16] all done at $(Get-Date -Format o)"
exit 0
