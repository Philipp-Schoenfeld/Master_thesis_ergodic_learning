param(
  [ValidateSet('all', 'clock', 't3', 't1', 't2', 'analyze')][string]$Stage = 'all',
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# Part B confirmation chain (#175): clock -> T3 (batch throughput) -> T1 (HOLD60 Adam + mix1) -> T2 (HOLD60 Sun) -> analyze.
# DO NOT START before the non-author pre-registration and implementation review of #175 approves!
# Uses the shared gpu_queue request protocol so w8_full_chain.ps1 yields cleanly at its 2-h checkpoint boundary
# and resumes automatically once Part B finishes.
# Exit codes: 0 done, 3 a GPU stage failed/incomplete, 4 analysis failed, 5 low disk (< 20 GiB).
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/part_b_$Stage.request"
$code = 'thesis_architecture/research_2026_12'
$runner = "$code/run_part_b.py"
$analyzer = "$code/analyze_part_b.py"
$pattern = 'run_part_b|run_w6|run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|eval_w8|w8[\\/.]train'
$minDiskGb = 20.0
$minCommitGb = 5.0

function Get-FreeDiskGb {
  return [System.IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
}
function Get-FreeCommitGb {
  return (Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreeVirtualMemory / 1MB
}
function Wait-Free {
  if ($DryRun) { return }
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
              Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' })
    $commit = Get-FreeCommitGb
    if ($busy.Count -gt 0 -or $commit -lt $minCommitGb) {
      $free = 0
      Start-Sleep -Seconds 120
    } else {
      $free += 1
      Start-Sleep -Seconds 60
    }
  }
}
function Test-Complete([string]$id) {
  $st = "$k/runs/$id/status.json"
  if (-not (Test-Path -LiteralPath $st)) { return $false }
  $s = Get-Content -LiteralPath $st -Raw | ConvertFrom-Json
  if ($null -ne $s.total_cells) { return ($s.total_cells -eq $s.complete_cells) -and ([bool]$s.complete) }
  return [bool]$s.complete
}
function Invoke-PartB([string]$sub, [string]$id, [string[]]$extraArgs) {
  if ($DryRun) {
    Write-Host "[part_b dry-run] $py $runner $sub --exp_id $id $($extraArgs -join ' ')"
    return $true
  }
  if (Test-Complete $id) {
    Write-Host "[part_b] $id already complete; skipping"
    return $true
  }
  if ((Get-FreeDiskGb) -lt $minDiskGb) {
    Write-Host "[part_b] less than $minDiskGb GiB free on C:; stopping before $id"
    exit 5
  }
  foreach ($i in 1..5) {
    Wait-Free
    $args1 = @($runner, $sub, '--exp_id', $id) + $extraArgs
    if (Test-Path -LiteralPath "$k/runs/$id/manifest.json") { $args1 += '--resume' }
    Write-Host "[part_b] $id invocation $i start $(Get-Date -Format o)"
    & $py @args1 | Out-Host
    $c = $LASTEXITCODE
    Write-Host "[part_b] $id invocation $i exit $c at $(Get-Date -Format o)"
    if ($c -eq 0 -and (Test-Complete $id)) { return $true }
    if ($c -ne 75) { return $false }
  }
  return $false
}

$wantClock = $Stage -in 'all', 'clock'
$wantT3 = $Stage -in 'all', 't3'
$wantT1 = $Stage -in 'all', 't1'
$wantT2 = $Stage -in 'all', 't2'
$wantAnalyze = $Stage -in 'all', 'analyze'
$needGpu = $wantClock -or $wantT3 -or $wantT1 -or $wantT2

$clockSummary = "$k/runs/partb_clock/clock_summary.json"
$outAnalysis = "$k/prior_advantages/part_b_conf"

if ($needGpu -and -not $DryRun) {
  New-Item -ItemType Directory -Force $queue | Out-Null
  while ($true) {
    while (@(Get-ChildItem $queue -Filter '*.request').Count -gt 0) { Start-Sleep -Seconds 120 }
    New-Item -ItemType File -Path $req -Value "part_b_chain.ps1 $Stage requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
    Start-Sleep -Seconds 10
    $n = try { @(Get-ChildItem $queue -Filter '*.request' -ErrorAction Stop).Count } catch { 99 }
    if ((Test-Path -LiteralPath $req) -and $n -eq 1) { break }
    Remove-Item -Force $req -ErrorAction SilentlyContinue
    Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 180)
  }
  Write-Output "[part_b] GPU queue lock acquired at $(Get-Date -Format o)"
}

try {
  if ($wantClock) {
    if (-not (Invoke-PartB 'clock' 'partb_clock' @('--device', 'cuda', '--repeats', '3', '--max_minutes', '45'))) { exit 3 }
  }
  if ($wantT3) {
    if (-not (Invoke-PartB 't3' 'partb_t3_batch' @('--device', 'cuda', '--batch_sizes', '1,4,16,64', '--repeats', '3', '--max_minutes', '45'))) { exit 3 }
  }
  if ($wantT1) {
    if (-not (Invoke-PartB 't1' 'partb_t1_adam' @('--device', 'cuda', '--seeds', '0,1', '--max_minutes', '120'))) { exit 3 }
  }
  if ($wantT2) {
    if (-not $DryRun -and -not (Test-Path -LiteralPath $clockSummary)) {
      Write-Output "[part_b] missing $clockSummary before t2"
      exit 3
    }
    if (-not (Invoke-PartB 't2' 'partb_t2_sun' @('--device', 'cuda', '--seeds', '0', '--clock_summary', $clockSummary, '--max_minutes', '120'))) { exit 3 }
  }
}
finally {
  if ($needGpu -and -not $DryRun) {
    Remove-Item -Force $req -ErrorAction SilentlyContinue
    Write-Output "[part_b] GPU queue lock released at $(Get-Date -Format o)"
  }
}

if ($wantAnalyze) {
  $aArgs = @(
    $analyzer,
    '--clock_summary', $clockSummary,
    '--t1_run', "$k/runs/partb_t1_adam",
    '--t2_run', "$k/runs/partb_t2_sun",
    '--t3_run', "$k/runs/partb_t3_batch",
    '--out', $outAnalysis,
    '--expect_shapes', '60'
  )
  if ($DryRun) {
    Write-Output "[part_b dry-run] $py $($aArgs -join ' ')"
  } else {
    & $py @aArgs
    if ($LASTEXITCODE -ne 0) {
      Write-Output "[part_b] analyze_part_b.py failed with $LASTEXITCODE"
      exit 4
    }
  }
}
Write-Output "[part_b] stage $Stage finished cleanly at $(Get-Date -Format o)"
exit 0
