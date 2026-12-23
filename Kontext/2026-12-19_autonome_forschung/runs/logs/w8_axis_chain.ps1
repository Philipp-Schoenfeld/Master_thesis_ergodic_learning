param([switch]$DryRun, [switch]$IncludeTR1, [string]$ReferenceFile = '')
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning\thesis_architecture'
# W8.3a (#33) axis screening on the frozen reference backbone R (plan 06_w8_plan.md 1b-1d, 4.3).
# Start only after `w8_axis freeze` wrote Kontext/.../w8/axis_reference.json and the choice is logged in
# decisions.md. Gates: screening chain finished with 0 and E1.6 finished (registered order 22.12.2026).
# Lowest GPU priority: pauses while any gpu_queue request exists or another runner is active; training
# invocations last at most 120 min and resume from the last checkpoint. Finished jobs are skipped by the
# resume logic, so the chain can be started again, e.g. with -IncludeTR1 after TR1 is released.
# Per job: GPU smoke (50 updates) -> 13 320 updates -> VAL evaluation (late/full, all/reduced; GF2 also
# with 1/2/4 steps for itself and for R).
# Exit codes: 0 all done, 1 a job failed, 3 no frozen reference / gate / codehash, 4 W8 code changed,
# 5 less than 20 GiB free disk.
$py = '../.venv/Scripts/python.exe'
$k = '../Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind|run_w6|as_reference|w8_frozen_panel|w8_rescue|w8_confirm|eval_w8|w8[\\/.]train'
$status = "$k/w8/axis_status.jsonl"
$failed = $false

function Write-Status($obj) {
  $obj['time'] = (Get-Date -Format o)
  if (-not $DryRun) { ($obj | ConvertTo-Json -Compress) | Add-Content -Encoding utf8 $status }
}
function Test-GpuBusy {
  try {
    if (@(Get-ChildItem $queue -Filter '*.request' -ErrorAction Stop).Count -gt 0) { return $true }
    return @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
             Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' }).Count -gt 0
  } catch { return $true }   # a failed query counts as busy
}
function Get-AxisHash {
  $h = (& $py -m research_2026_12.w8_full_budget codehash | Select-Object -Last 1)
  if ($LASTEXITCODE -ne 0 -or $h -notmatch '^[0-9a-f]{64}$') { return '' }
  # The additional reference evaluations also fingerprint the adapter outside w8/.
  return "$h/$((Get-FileHash -LiteralPath 'research_2026_12/w8_axis.py').Hash)"
}
function Test-TrainingComplete([string]$dir, [int]$steps) {
  $summary = Join-Path $dir 'summaries.jsonl'
  if (-not (Test-Path $summary) -or -not (Test-Path (Join-Path $dir ('snapshots/u{0:D6}.pt' -f $steps)))) {
    return $false
  }
  $last = Get-Content -LiteralPath $summary -Tail 1 | ConvertFrom-Json
  return $last.step -eq $steps -and $last.stop_at -eq $steps -and $last.reason -eq 'done'
}
function Invoke-Py([string[]]$a) {
  Write-Host "[w8axis] python $($a -join ' ')"
  if ($DryRun) { return 0 }
  & $py @a | Out-Host   # keep python stdout out of the function's return value
  $c = $LASTEXITCODE
  if ($null -eq $c) { $c = -999 }
  return $c
}
function Assert-Safe([string]$where) {
  if ($DryRun) { return }
  do {
    while (Test-GpuBusy) { Start-Sleep -Seconds 300 }
    Start-Sleep -Seconds 45
    $h = Get-AxisHash
    # A priority request can arrive during the sleep or hash calculation.
  } while (Test-GpuBusy)
  if ($h -ne $codeHash0) {
    Write-Status @{stage = 'code_guard'; where = $where; result = 'stopped'; old = $codeHash0; new = "$h"}
    Write-Host "[w8axis] fingerprinted W8 code changed before ${where}: stop"
    exit 4
  }
  $freeGb = [System.IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
  if ($freeGb -lt 20) {
    Write-Status @{stage = 'disk_guard'; where = $where; result = 'stopped'; free_gb = $freeGb}
    Write-Host "[w8axis] only $freeGb GB free: stop before $where"
    exit 5
  }
}

if ($ReferenceFile -and -not $DryRun) { Write-Output '[w8axis] alternate references are dry-run only'; exit 3 }
$codeHash0 = Get-AxisHash
if (-not $codeHash0) { Write-Output '[w8axis] codehash failed'; exit 3 }
$planArgs = @('-m', 'research_2026_12.w8_axis', 'plan')
if ($IncludeTR1) { $planArgs += '--include_tr1' }
if ($ReferenceFile) { $planArgs += @('--reference_file', $ReferenceFile) }
$planText = & $py @planArgs
if ($LASTEXITCODE -ne 0) { Write-Output "[w8axis] no frozen reference: $planText"; exit 3 }
$jobs = $planText | ConvertFrom-Json
if ($jobs.Count -ne (13 + [int]$IncludeTR1.IsPresent)) { Write-Output '[w8axis] incomplete job list'; exit 3 }
if (-not $DryRun) {
  $screen = "$logs/w8_screen_chain.log.exitcode"
  if (-not (Test-Path $screen) -or "$(Get-Content $screen)".Trim() -ne '0') {
    Write-Output '[w8axis] backbone screening chain not finished with 0'; exit 3
  }
  Write-Output "[w8axis] waiting for E1.6 since $(Get-Date -Format o)"
  while (-not (Test-Path "$logs/e1_6_conf_chain.log.exitcode")) { Start-Sleep -Seconds 120 }
  New-Item -ItemType Directory -Force $queue | Out-Null
  # This exclusive handle lives for the entire PowerShell -File process, even between GPU calls.
  try { $chainLock = [IO.File]::Open("$PSScriptRoot/gpu_queue/w8.lock", 'OpenOrCreate', 'ReadWrite', 'None') }
  catch { Write-Output '[w8] cannot acquire the axis/full chain lock'; exit 3 }
}
Write-Output "[w8axis] $($jobs.Count) jobs on R = $($jobs[0].reference), code hash $codeHash0"

foreach ($j in $jobs) {
  # (1) GPU smoke with the real recipe (memory, s/update)
  $smokeName = "$($j.candidate)-$($j.reference)-gpusmoke50"
  $smokeDir = "$k/runs/w8_gpusmoke/$smokeName"
  if (-not (Test-TrainingComplete $smokeDir 50)) {
    $ok = $false
    foreach ($i in 1..2) {
      Assert-Safe "$($j.run_name) smoke"
      $a = @($j.train_args) + @('--max_updates', '50', '--out_root', "$k/runs/w8_gpusmoke", '--run_name', $smokeName, '--device', 'cuda')
      if (Test-Path "$smokeDir/checkpoint_last.pt") { $a += '--resume' }
      if ((Invoke-Py $a) -eq 0) { $ok = $DryRun -or (Test-TrainingComplete $smokeDir 50); break }
    }
    if (-not $ok) { $failed = $true; Write-Status @{run = $j.run_name; stage = 'gpu_smoke'; result = 'failed'}; continue }
  }
  # (2) training
  $done = Test-TrainingComplete $j.run_dir 13320
  foreach ($i in 1..12) {
    if ($done) { break }
    Assert-Safe "$($j.run_name) train"
    $a = @($j.train_args) + @('--max_updates', '13320', '--max_minutes', '120', '--device', 'cuda')
    if (Test-Path (Join-Path $j.run_dir 'checkpoint_last.pt')) { $a += '--resume' }
    Write-Output "[w8axis] $($j.run_name) train invocation $i start $(Get-Date -Format o)"
    $code = Invoke-Py $a
    Write-Output "[w8axis] $($j.run_name) train invocation $i exit $code at $(Get-Date -Format o)"
    if ($code -eq 0) { $done = $DryRun -or (Test-TrainingComplete $j.run_dir 13320); break }
    if ($code -eq 1) { break } # do not replay a Python error (including divergence) twelve times
    if ($code -ne 75 -and $code -ne 130) { Start-Sleep -Seconds 30 }   # crash: resume from checkpoint
  }
  Write-Status @{run = $j.run_name; stage = 'train'; result = $(if ($done) { 'ok' } else { 'failed' })}
  if (-not $done) { $failed = $true; continue }
  # (3) evaluation (resumable, finished rows are skipped)
  $n = 0
  foreach ($ea in $j.eval_args) {
    $n += 1
    $ok = $false
    foreach ($i in 1..3) {
      Assert-Safe "$($j.run_name) eval_$n"
      if ((Invoke-Py (@($ea) + @('--device', 'cuda'))) -eq 0) { $ok = $true; break }
    }
    if (-not $ok) { $failed = $true }
    Write-Status @{run = $j.run_name; stage = "eval_$n"; result = $(if ($ok) { 'ok' } else { 'failed' })}
  }
}
if ($failed) { exit 1 }
$planArgs[2] = 'check'
if ((Invoke-Py $planArgs) -ne 0) { Write-Output '[w8axis] incomplete screening outputs'; exit 1 }
Write-Output "[w8axis] axis chain finished at $(Get-Date -Format o)"
exit 0
