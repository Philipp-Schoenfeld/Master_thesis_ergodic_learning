param([switch]$DryRun, [string]$Selection = '')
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
# 4 fingerprinted W8 code changed during the chain, 5 less than 20 GB free disk.
$py = '../.venv/Scripts/python.exe'
$k = '../Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind|run_w6|as_reference|w8_frozen_panel|w8_rescue|w8_confirm|eval_w8|w8[\\/.]train'
$status = "$k/w8/full_status.jsonl"
$maxInvocations = 40   # BB1 (43 h/seed) needs ~22 invocations of 120 min
$failed = $false
if (-not $DryRun) { New-Item -ItemType Directory -Force $queue | Out-Null }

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
function Wait-Gpu {
  if ($DryRun) { return }
  do {
    while (Test-GpuBusy) {
      Write-Output "[w8full] yield to a request or another runner at $(Get-Date -Format o)"
      Start-Sleep -Seconds 300
    }
    Start-Sleep -Seconds 45
    # A priority request or another chain can start during the sleep.
  } while (Test-GpuBusy)
}
function Invoke-Py([string[]]$a) {
  Write-Output "[w8full] python $($a -join ' ')" | Out-Host
  if ($DryRun) { return 0 }
  & $py @a | Out-Host   # keep python stdout out of the function's return value
  $c = $LASTEXITCODE
  if ($null -eq $c) { $c = -999 }
  return $c
}

$planArgs = @('-m', 'research_2026_12.w8_full_budget', 'plan', '--resolve')
if ($Selection) { $planArgs += @('--selection', $Selection) }
$planText = & $py @planArgs
if ($LASTEXITCODE -ne 0) { Write-Output "[w8full] no frozen selection: $planText"; exit 3 }
$jobs = $planText | ConvertFrom-Json
# Code freeze guard (review #49 F1): every edit to a fingerprinted W8 source makes unfinished runs
# unresumable and would mix code versions across the seeds of one candidate. The hash is taken
# once here; before every training/evaluation call the chain stops with exit 4 if it changed.
$codeHash0 = (& $py -m research_2026_12.w8_full_budget codehash | Select-Object -Last 1)
if ($LASTEXITCODE -ne 0 -or -not $codeHash0) { Write-Output "[w8full] codehash failed"; exit 3 }
Write-Output "[w8full] code hash $codeHash0"
function Assert-CodeUnchanged([string]$where) {
  if ($DryRun) { return }
  $h = (& $py -m research_2026_12.w8_full_budget codehash | Select-Object -Last 1)
  if ($h -ne $codeHash0) {
    Write-Status @{stage = 'code_guard'; where = $where; result = 'stopped'; old = $codeHash0; new = "$h"}
    Write-Output "[w8full] fingerprinted W8 code changed before $where ($codeHash0 -> $h): stop (exit 4)"
    exit 4
  }
}
Write-Output "[w8full] $($jobs.Count) jobs at $(Get-Date -Format o)"
foreach ($j in $jobs) { Write-Output "  $($j.run_name) mode=$($j.mode) $($j.note)" }

foreach ($j in $jobs) {
  $runDir = $j.run_dir
  $final = Join-Path $runDir 'snapshots/u119880.pt'
  $done = Test-Path $final
  foreach ($i in 1..$maxInvocations) {
    if ($done) { break }
    Wait-Gpu
    Assert-CodeUnchanged "$($j.run_name) train invocation $i"
    # Disk guard (review #49 F3): 14 snapshots + checkpoint per run, up to ~7 GB for BB1.
    if (-not $DryRun) {
      # DriveInfo instead of Get-PSDrive, whose Free can be empty (review #113)
      $freeGb = [System.IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
      if ($freeGb -lt 20) {
        Write-Status @{stage = 'disk_guard'; run = $j.run_name; result = 'stopped'; free_gb = $freeGb}
        Write-Output "[w8full] only $freeGb GB free (< 20 GB): stop before $($j.run_name) (exit 5)"
        exit 5
      }
    }
    $a = @($j.train_args) + @('--max_minutes', '120', '--device', 'cuda')
    if (Test-Path (Join-Path $runDir 'checkpoint_last.pt')) { $a += '--resume' }
    Write-Output "[w8full] $($j.run_name) train invocation $i start $(Get-Date -Format o)"
    $code = Invoke-Py $a
    Write-Output "[w8full] $($j.run_name) train invocation $i exit $code at $(Get-Date -Format o)"
    if ($code -eq 0) {
      # exit 0 means step >= stop_at; stop_at < 119 880 (other horizon) must not pass as finished
      if ($DryRun -or (Test-Path $final)) { $done = $true }
      else { Write-Output "[w8full] $($j.run_name) exit 0 but $final missing (horizon != 119880?)" }
      break
    }
    if ($DryRun) { break }
    if ($code -ne 75 -and $code -ne 130) { Start-Sleep -Seconds 30 }   # crash: resume from checkpoint
  }
  if (-not $done) { $failed = $true; Write-Status @{run = $j.run_name; stage = 'train'; result = 'failed'}; continue }
  Write-Status @{run = $j.run_name; stage = 'train'; result = 'ok'; mode = $j.mode}

  $n = 0
  foreach ($ea in $j.eval_args) {
    $n += 1
    $ok = $false
    foreach ($i in 1..3) {
      Wait-Gpu
      Assert-CodeUnchanged "$($j.run_name) eval_$n"
      $code = Invoke-Py (@($ea) + @('--device', 'cuda'))
      if ($code -eq 0) { $ok = $true; break }
    }
    if (-not $ok) { $failed = $true }
    Write-Status @{run = $j.run_name; stage = "eval_$n"; args = ($ea -join ' '); result = $(if ($ok) { 'ok' } else { 'failed' })}
  }
}
Write-Output "[w8full] full-budget chain finished at $(Get-Date -Format o)"
if ($failed) { exit 1 }
exit 0

