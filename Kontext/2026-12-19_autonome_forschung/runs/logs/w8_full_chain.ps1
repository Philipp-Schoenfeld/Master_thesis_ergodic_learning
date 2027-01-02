param([switch]$DryRun, [string]$Selection = '')
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning\thesis_architecture'
# W8.3b (#34) full-budget runs (plan 06_w8_plan.md section 4.5), one GPU job at a time.
# Start only after the full-budget set is frozen in decisions.md AND written to
# Kontext/.../w8/full_budget_selection.json ("frozen": true); the chain refuses otherwise.
# Job order and run directories come from research_2026_12/w8_full_budget.py (seed-major, seed 42
# continues the screening run when its fingerprint still matches, else '<name>-s42-full').
# Per job: training to 119 880 updates in invocations of <= 120 min (GPU yield protocol as in
# w8_screen_chain.ps1: pauses while runs/logs/gpu_queue/*.request exists or another runner runs);
# native crashes are resumed from the last checkpoint (<= 666 updates lost). Then VAL evaluation:
# final snapshot with the full protocol for ema0.9999 (primary), raw, ema0.999, plus the reduced
# learning curve over all raw snapshots.
# Optional argument: -DryRun prints the job list and the commands without running anything.
# Exit codes: 0 all done, 1 a job failed, 3 no frozen selection / codehash failed,
# 4 fingerprinted W8 code or selection changed, 5 less than 20 GiB free disk,
# 6 two failed trainings in a row or two native crashes in the same training job.
# 28.12.2026: waits while an analysis script runs or less than $minCommitGb of commit memory is free, because
# 11 training attempts failed during parallel CPU analyses (decisions.md 28.12.2026).
$py = '../.venv/Scripts/python.exe'
$k = '../Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$pattern = 'run_prior_quality|time_end_to_end|time_e26_steps_clean|run_particle_sensitivity|build_reference|reference_drift|run_blind|run_w6|as_reference|w8_frozen_panel|w8_rescue|w8_confirm|eval_w8|w8[\\/.]train|research_2026_12[\\/.]analy[sz]e_'
# Training needs 2.6 GiB on the GPU (peak_mem_mb), which counts as commit memory, plus about 3.5 GiB for the process.
$minCommitGb = 7.0
$status = "$k/w8/full_status.jsonl"
$maxInvocations = 40   # BB1 (43 h/seed) needs ~22 invocations of 120 min
$failed = $false
$failedInARow = 0

function Write-Status($obj) {
  $obj['time'] = (Get-Date -Format o)
  if (-not $DryRun) { ($obj | ConvertTo-Json -Compress) | Add-Content -Encoding utf8 $status }
}
function Test-GpuBusy {
  try {
    if (@(Get-ChildItem $queue -Filter '*.request' -ErrorAction Stop).Count -gt 0) { return $true }
    $commit = (Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreeVirtualMemory / 1MB   # KB -> GiB
    if ($commit -lt $minCommitGb) {
      Write-Host ("[w8full] only {0:N1} GiB commit memory free, waiting {1}" -f $commit, (Get-Date -Format o))
      return $true
    }
    return @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
             Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' }).Count -gt 0
  } catch { return $true }   # a failed query counts as busy
}
function Get-FullHash {
  $h = (& $py -m research_2026_12.w8_full_budget codehash | Select-Object -Last 1)
  if ($LASTEXITCODE -ne 0 -or $h -notmatch '^[0-9a-f]{64}$') { return '' }
  $files = @('research_2026_12/w8_full_budget.py', 'research_2026_12/w8_rescue.py')
  if (-not $DryRun) { $files += "$k/w8/full_budget_selection.json" }
  return "$h/" + ((Get-FileHash -LiteralPath $files).Hash -join '/')
}
function Test-TrainingComplete($job) {
  $file = Join-Path $job.run_dir 'summaries.jsonl'
  if (-not (Test-Path -LiteralPath $file -PathType Leaf) -or
      -not (Test-Path -LiteralPath (Join-Path $job.run_dir 'snapshots/u119880.pt') -PathType Leaf)) {
    return $false
  }
  $last = Get-Content -LiteralPath $file -Tail 1 | ConvertFrom-Json
  return $last.step -eq 119880 -and $last.stop_at -eq 119880 -and $last.reason -eq 'done' -and
         $last.candidate -ceq $job.candidate -and $last.seed -eq $job.seed
}
function Invoke-Py([string[]]$a) {
  Write-Output "[w8full] python $($a -join ' ')" | Out-Host
  if ($DryRun) { return 0 }
  & $py @a | Out-Host   # keep python stdout out of the function's return value
  $c = $LASTEXITCODE
  if ($null -eq $c) { $c = -999 }
  return $c
}

function Get-FreeGiB {
  return [System.IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
}
function Assert-Safe([string]$where) {
  if ($DryRun) { return }
  $hashFails = 0
  while ($true) {
    while (Test-GpuBusy) { Start-Sleep -Seconds 300 }
    Start-Sleep -Seconds 45
    if (Test-GpuBusy) { continue }
    $h = Get-FullHash
    if (-not $h -and (++$hashFails) -lt 3) {   # no hash at all (e.g. out of memory) is not a code change
      Write-Host "[w8full] code hash failed before ${where}, retry $(Get-Date -Format o)"
      Start-Sleep -Seconds 300; continue
    }
    # A priority request can arrive during the sleep or hash calculation.
    $freeGb = Get-FreeGiB
    if (-not (Test-GpuBusy)) { break }
  }
  if ($h -ne $codeHash0) {
    Write-Status @{stage = 'code_guard'; where = $where; result = 'stopped'; old = $codeHash0; new = "$h"}
    Write-Host "[w8full] fingerprinted W8 code changed before ${where}: stop"
    exit 4
  }
  if ($freeGb -lt 20) {
    Write-Status @{stage = 'disk_guard'; where = $where; result = 'stopped'; free_gb = $freeGb}
    Write-Host "[w8full] only $freeGb GiB free: stop before $where"
    exit 5
  }
}

if ($Selection -and -not $DryRun) { Write-Output '[w8full] alternate selections are dry-run only'; exit 3 }
if (-not $DryRun) {
  $axis = "$logs/w8_axis_chain.log.exitcode"
  if (-not (Test-Path $axis) -or "$(Get-Content $axis)".Trim() -ne '0' -or
      -not (Test-Path "$k/w8/full_budget_selection.json")) {
    Write-Output '[w8full] need a successful axis chain and a frozen selection'; exit 3
  }
  New-Item -ItemType Directory -Force $queue | Out-Null
  # This exclusive handle lives for the entire PowerShell -File process, even between GPU calls.
  try { $chainLock = [IO.File]::Open("$PSScriptRoot/gpu_queue/w8.lock", 'OpenOrCreate', 'ReadWrite', 'None') }
  catch { Write-Output '[w8] cannot acquire the axis/full chain lock'; exit 3 }
  # Planning imports train_w8 and its ML dependencies, so guard setup as well as training.
  while (Test-GpuBusy) { Start-Sleep -Seconds 300 }
}
$codeHash0 = Get-FullHash
if (-not $codeHash0) { Write-Output '[w8full] codehash failed'; exit 3 }
$planArgs = @('-m', 'research_2026_12.w8_full_budget', 'plan', '--resolve')
if (-not $DryRun) { $planArgs += '--verify_screen' }
if ($Selection) { $planArgs += @('--selection', $Selection) }
Assert-Safe 'plan'
$planText = & $py @planArgs
if ($LASTEXITCODE -ne 0) { Write-Output "[w8full] no frozen selection: $planText"; exit 3 }
$jobs = $planText | ConvertFrom-Json
if ($jobs.Count -notin 6,9,12,15) { Write-Output '[w8full] incomplete job list'; exit 3 }
Write-Output "[w8full] code hash $codeHash0"
Write-Output "[w8full] $($jobs.Count) jobs at $(Get-Date -Format o)"
foreach ($j in $jobs) { Write-Output "  $($j.run_name) mode=$($j.mode) $($j.note)" }

foreach ($j in $jobs) {
  $runDir = $j.run_dir
  $done = Test-TrainingComplete $j
  $nativeCrashes = 0
  foreach ($i in 1..$maxInvocations) {
    if ($done) { break }
    Assert-Safe "$($j.run_name) train invocation $i"
    $a = @($j.train_args) + @('--max_minutes', '120', '--device', 'cuda')
    if (Test-Path (Join-Path $runDir 'checkpoint_last.pt')) { $a += '--resume' }
    Write-Output "[w8full] $($j.run_name) train invocation $i start $(Get-Date -Format o)"
    $code = Invoke-Py $a
    Write-Output "[w8full] $($j.run_name) train invocation $i exit $code at $(Get-Date -Format o)"
    if ($code -eq 0) {
      $done = $DryRun -or (Test-TrainingComplete $j)
      if (-not $done) { Write-Output "[w8full] $($j.run_name) exit 0 without a completed 119880-step run" }
      break
    }
    if ($code -gt 0 -and $code -notin 75,130) { break } # Python errors need diagnosis
    if ($code -lt 0 -and (++$nativeCrashes) -ge 2) {
      Write-Status @{run = $j.run_name; stage = 'train'; result = 'failed'; native_exit = $code}
      Write-Output "[w8full] two native crashes in $($j.run_name): stop"
      exit 6
    }
    if (-not (Test-Path (Join-Path $runDir 'checkpoint_last.pt'))) { break }
    if ($code -ne 75 -and $code -ne 130) { Start-Sleep -Seconds 30 }   # crash: resume from checkpoint
  }
  if (-not $done) {
    $failed = $true; Write-Status @{run = $j.run_name; stage = 'train'; result = 'failed'}
    if (++$failedInARow -ge 2) { Write-Output '[w8full] two trainings in a row failed: stop'; exit 6 }
    continue
  }
  $failedInARow = 0
  Write-Status @{run = $j.run_name; stage = 'train'; result = 'ok'; mode = $j.mode}

  $n = 0
  foreach ($ea in $j.eval_args) {
    $n += 1
    $ok = $false
    foreach ($i in 1..3) {
      Assert-Safe "$($j.run_name) eval_$n"
      $code = Invoke-Py (@($ea) + @('--device', 'cuda'))
      if ($code -eq 0) { $ok = $true; break }
      if ($code -gt 0 -and $code -notin 75,130) { break }
    }
    if (-not $ok) { $failed = $true }
    Write-Status @{run = $j.run_name; stage = "eval_$n"; args = ($ea -join ' '); result = $(if ($ok) { 'ok' } else { 'failed' })}
  }
}
if ($failed) { exit 1 }
$planArgs[2] = 'check'
Assert-Safe 'check'
if ((Invoke-Py $planArgs) -ne 0) { Write-Output '[w8full] incomplete evaluation panels'; exit 1 }
Write-Output "[w8full] full-budget chain finished at $(Get-Date -Format o)"
exit 0
