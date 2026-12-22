param([Parameter(Mandatory = $true)][ValidateSet('steps', 'ood', 'obs')][string]$Stage, [switch]$DryRun)
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# Mandatory RQ2 runs that were never executed: E2.6 (steps) and E2.3 (ood = stress set, obs = four obstacle
# layouts), one stage per call so that other chains can use the GPU in between. Pre-registration, cost and
# reading rules: decisions.md 22.12.2026 (#76).
# DO NOT START before the non-author implementation review of #76 approves. -DryRun only prints the commands.
# Gate: completed E1.6 and previous stage, then no other gpu_queue request.
# Exit codes: 0 done, 2 unmet prerequisite, 3 runs incomplete, 4 analysis failed.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/e2_$Stage.request"
$gate = "$logs/e1_6_conf_chain.log.exitcode"
$pattern = 'run_w6|run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|eval_w8|w8_rescue|w8[\\/.]train'
$code = 'thesis_architecture/research_2026_12'
$nets = 'dit630,unet630,old500'
$arms = 'old500,dit630,selfsup,unet630,ray,tsp_fill'
$solv = @('--solvers', 'adam,tsvec', '--tsvec_beta', '100')

# Each job: run id, script, arguments.
if ($Stage -eq 'steps') {
  $vals = @('--shape_set', 'VAL', '--methods', $nets, '--solvers', 'adam', '--budgets', '0,25', '--reference_id', 'e2_0_ref3000_val')
  $jobs = @(
    @('e2_6_steps_val', 'run_prior_quality.py', ($vals + @('--steps', '4,8,16,32,100', '--pools', '16', '--seeds', '0,1,2', '--max_minutes', '240'))),
    @('e2_6_pools_val', 'run_prior_quality.py', ($vals + @('--steps', '4,8,16,32,100', '--pools', '1,4,64', '--seeds', '0', '--max_minutes', '240'))),
    @('e2_6_time_val', 'time_end_to_end.py', ($vals + @('--steps', '4,8,16,32,100', '--pools', '1,16', '--seeds', '0', '--repeats', '3', '--max_minutes', '240')))
  )
  $analysis = @("$code/analyze_e2_ext.py", 'steps', '--runs', 'e2_6_steps_val', 'e2_6_pools_val', '--time_run', 'e2_6_time_val', '--out', "$k/e2_main/steps_val")
}
elseif ($Stage -eq 'ood') {
  $jobs = @(
    @('e2_3_ref_stress', 'build_reference.py', @('--shape_set', 'stress', '--seeds', '0', '--max_minutes', '300')),
    @('e2_3_stress', 'run_prior_quality.py', (@('--shape_set', 'stress', '--seeds', '0', '--methods', $arms, '--pools', '1,16',
      '--reference_id', 'e2_3_ref_stress', '--max_minutes', '480') + $solv))
  )
  $analysis = @("$code/analyze_e2_ext.py", 'ood', '--runs', 'e2_3_stress', '--out', "$k/e2_main/ood_stress")
}
else {
  $jobs = @(); $ids = @()
  foreach ($l in 'narrow_gate', 'diagonal_barrier', 'u_trap', 'dice6') {
    $jobs += , @("e2_3_ref_$l", 'build_reference.py', @('--shape_set', 'VAL', '--seeds', '0', '--obstacles', $l, '--max_minutes', '240'))
    $jobs += , @("e2_3_$l", 'run_prior_quality.py', (@('--shape_set', 'VAL', '--seeds', '0', '--obstacles', $l, '--methods', $arms,
      '--pools', '1,16', '--reference_id', "e2_3_ref_$l", '--max_minutes', '240') + $solv))
    $ids += "e2_3_$l"
  }
  $analysis = @("$code/analyze_e2_ext.py", 'obs', '--runs') + $ids + @('--out', "$k/e2_main/obstacles_val")
}
if ($DryRun) {
  foreach ($j in $jobs) { "$($j[1]) --exp_id $($j[0]) $($j[2] -join ' ')" }
  "analysis: $($analysis -join ' ')"
  exit 0
}

function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
              Where-Object { $_.CommandLine -match $pattern })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 } else { $free += 1; Start-Sleep -Seconds 60 }
  }
}
function Test-Complete([string]$id) {
  $st = "$k/runs/$id/status.json"
  if (-not (Test-Path $st)) { return $false }
  $s = Get-Content $st -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
  $file = if ($id -like 'e2_3_ref_*') { 'best_known.csv' } elseif ($id -eq 'e2_6_time_val') { 'timing.csv' } else { 'curves.csv' }
  return ($s.total_cells -gt 0 -and $s.total_cells -eq $s.complete_cells -and
          (Test-Path "$k/runs/$id/manifest.json") -and (Test-Path "$k/runs/$id/$file"))
}
function Invoke-Runner([string]$id, [string]$script, [string[]]$a) {
  if (Test-Complete $id) { return $true }
  foreach ($i in 1..5) {
    Wait-Free
    $args1 = @("$code/$script", '--exp_id', $id) + $a
    if (Test-Path "$k/runs/$id/manifest.json") { $args1 += '--resume' }
    Write-Host "[e2 $Stage] $id invocation $i start $(Get-Date -Format o)"
    & $py @args1 | Out-Host
    Write-Host "[e2 $Stage] $id invocation $i exit $LASTEXITCODE at $(Get-Date -Format o)"
    if ($LASTEXITCODE -eq 0 -and (Test-Complete $id)) { return $true }
  }
  return $false
}

Write-Output "[e2 $Stage] waiting for the E1.6 chain since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds 120 }
$previous = @{steps = 'w6/v1_conf_c1/v1_exploratory.csv'; ood = 'e2_main/steps_val/pool_rule.csv'; obs = 'e2_main/ood_stress/arms.csv'}
$exitMarker = (Get-Content $gate -Raw -ErrorAction Stop).Trim()
# Exit 4 only failed in CPU analysis. A successful CPU-only repair leaves the original marker intact.
$repaired = $exitMarker -eq '4' -and (Test-Path "$k/runs/e1_6_conf/analysis/stats/f1_replication.csv" -PathType Leaf)
if (($exitMarker -ne '0' -and -not $repaired) -or -not (Test-Path "$k/$($previous[$Stage])" -PathType Leaf)) {
  Write-Output "[e2 $Stage] E1.6 failed or previous stage missing: $($previous[$Stage])"
  exit 2
}
New-Item -ItemType Directory -Force $queue | Out-Null
# One GPU request at a time. Two chains can pass the empty-queue check together: then this one yields and waits
# a random time, so that both cannot repeat it in lockstep.
while ($true) {
  while (@(Get-ChildItem $queue -Filter *.request).Count -gt 0) { Start-Sleep -Seconds 120 }
  # Create exclusively so two invocations of the same stage cannot share a request.
  New-Item -ItemType File -Path $req -Value "e2_3_6_chain.ps1 $Stage requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
  Start-Sleep -Seconds 10
  # A failed listing counts as a conflict: aborting here would leave the request behind and block the queue.
  $n = try { @(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -Force $req
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
Write-Output "[e2 $Stage] gate open at $(Get-Date -Format o)"
try {
  foreach ($j in $jobs) { if (-not (Invoke-Runner $j[0] $j[1] $j[2])) { exit 3 } }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
& $py @analysis
if ($LASTEXITCODE -ne 0) { Write-Output "[e2 $Stage] analysis failed with $LASTEXITCODE"; exit 4 }
Write-Output "[e2 $Stage] all done at $(Get-Date -Format o)"
exit 0
