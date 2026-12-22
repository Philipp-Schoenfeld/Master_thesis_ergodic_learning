Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# E1.8: GP-consistent greedy information baseline (gpmi1, gpmi4) on VAL, paired with E1.1.
# Pre-registration and command: decisions.md 22.12.2026 (#96). Queue protocol as in e1_4_5_chain.ps1.
# DO NOT START before a non-author implementation review approves, and not before V3 (registered order).
# Exit codes: 0 done, 2 unmet prerequisites, 3 missions incomplete, 4 analysis failed.
$Stage = 'e18'
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/$Stage.request"
$gate = "$logs/e1_6_conf_chain.log.exitcode"
$pattern = 'run_w6|run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|eval_w8|w8_rescue|w8[\\/.]train'
$code = 'thesis_architecture/research_2026_12'

function Test-Prerequisites {
  # A repaired CPU analysis can leave the original exit-4 marker in place.
  foreach ($pair in @(
      @($gate, "$k/runs/e1_6_conf/analysis/stats/f1_replication.csv"),
      @("$logs/w6_v3_chain.log.exitcode", "$k/w6/v3_val/v3_time.csv"))) {
    if (-not (Test-Path $pair[0] -PathType Leaf) -or
        "$(Get-Content $pair[0] -Raw -ErrorAction Stop)".Trim() -notin '0','4' -or
        -not (Test-Path $pair[1] -PathType Leaf)) { return $false }
  }
  return $true
}
function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
              Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 } else { $free += 1; Start-Sleep -Seconds 60 }
  }
}
function Invoke-Runner([string]$id, [string[]]$a) {
  foreach ($i in 1..5) {
    Wait-Free
    $args1 = @($a) + @('--device', 'cuda')
    if (Test-Path "$k/runs/$id/manifest.json") { $args1 += '--resume' }
    Write-Host "[$Stage] $id invocation $i start $(Get-Date -Format o)"
    & $py @args1 | Out-Host
    Write-Host "[$Stage] $id invocation $i exit $LASTEXITCODE at $(Get-Date -Format o)"
    $st = "$k/runs/$id/status.json"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $st -PathType Leaf)) { return $false }
    $status = Get-Content $st -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
    if ($status.total -ne 300) { return $false }
    if ($status.complete) { return (($status.new + $status.skipped_existing) -eq 300) }
    if (-not $status.budget_hit) { return $false }
  }
  return $false
}

Write-Output "[$Stage] waiting for the E1.6 chain since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds 120 }
if (-not (Test-Prerequisites)) {
  Write-Output "[$Stage] E1.6 or W6 V3 incomplete"
  exit 2
}
Write-Output "[$Stage] gate open at $(Get-Date -Format o), exit code file present: $(Test-Path $gate)"
New-Item -ItemType Directory -Force $queue | Out-Null
# One GPU request at a time. Two chains can pass the empty-queue check together: then this one yields and waits
# a random time, so that both cannot repeat it in lockstep.
while ($true) {
  while (@(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count -gt 0) { Start-Sleep -Seconds 120 }
  # Create exclusively so two invocations of the same stage cannot share a request.
  New-Item -ItemType File -Path $req -Value "e1_8_chain.ps1 requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
  Start-Sleep -Seconds 10
  # A failed listing counts as a conflict: aborting here would leave the request behind and block the queue.
  $n = try { @(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -Force $req -ErrorAction SilentlyContinue
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
try {
  $ok = Invoke-Runner 'e1_8_gpmi_val' @("$code/run_blind_gpmi.py", 'missions', '--exp_id', 'e1_8_gpmi_val',
    '--shape_set', 'VAL', '--seeds', '0,1,2', '--kernels', 'rbf,ak', '--methods', 'gpmi1,gpmi4',
    '--max_minutes', '400')
  if (-not $ok) { exit 3 }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
$steps = @(
  @("$code/analyze_e1.py", '--run', 'e1_8_gpmi_val', '--href', 'e1_0_href_val', '--threads', '4'),
  @("$code/analyze_e1_gpmi.py", '--base', 'e1_1_main_val', '--ext', 'e1_8_gpmi_val')
)
foreach ($s in $steps) {
  & $py @s
  if ($LASTEXITCODE -ne 0) { Write-Output "[$Stage] $($s[0]) failed with $LASTEXITCODE"; exit 4 }
}
Write-Output "[$Stage] all done at $(Get-Date -Format o)"
exit 0
