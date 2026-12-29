param([switch]$DryRun, [string]$TestSpec = '')
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# Starts the approved extension stages one after the other once the W8 axis chain has ended (any exit code).
# Order and reasons: decisions.md 27.12.2026 (#142/#143). Same pattern as gpu_sequence.ps1: every stage runs through
# relay_detach with its own log, keeps its own gate, gpu_queue request and resume logic, and a stage that is already
# running is waited for. Between two stages the W8 full-budget chain can take the GPU.
# Difference to gpu_sequence.ps1: the stages do not depend on each other, so a failed stage is reported and the
# next one starts. A stage with exit code 0 or 4 (GPU part complete) is skipped after a restart.
# Exit codes: 0 all stages ended with 0 or 4, 3 at least one stage failed, 5 less than 20 GiB free, 6 already running.
# -TestSpec <json>: self-test with fake stages {logs, gate, stages:[{log, file, args}]}.
$logs = 'Kontext/2026-12-19_autonome_forschung/runs/logs'
$gate = "$logs/w8_axis_chain.log.exitcode"
$pyw = 'C:/Users/Philipp/AppData/Local/Python/pythoncore-3.14-64/pythonw.exe'
$detach = 'C:/Users/Philipp/Documents/Uni/Master_Thesis/AI_coding_setup/bin/relay_detach.py'
$poll = 120
$stages = @(
  @{log = 'ext_e26t.log'; file = "$logs/ext_small_chain.ps1"; args = '-Stage e26t'},
  @{log = 'ext_e28.log'; file = "$logs/ext_small_chain.ps1"; args = '-Stage e28'},
  @{log = 'ext_e19.log'; file = "$logs/ext_small_chain.ps1"; args = '-Stage e19'},
  @{log = 'e1_6_sun_chain.log'; file = "$logs/e1_6_sun_chain.ps1"; args = ''}
)
# 29.12.2026 (#144): s3 moved to the end, its N = 64 block needs more commit memory than is free at present.
foreach ($s in 's2', 's1', 'e17', 's4', 's6', 's8', 's7', 's3') {
  $stages += @{log = "e1_sens_$s.log"; file = "$logs/e1_sens_chain.ps1"; args = "-Stage $s"}
}
if ($TestSpec) {
  $t = Get-Content $TestSpec -Raw | ConvertFrom-Json
  $logs = $t.logs; $gate = $t.gate; $stages = @($t.stages); $poll = 1
}
if ($DryRun) {
  foreach ($s in $stages) { "$($s.log): $($s.file) $($s.args)" }
  exit 0
}

function Get-ExitCode([string]$log) {
  if (Test-Path "$log.exitcode" -PathType Leaf) { return "$(Get-Content "$log.exitcode" -Raw)".Trim() }
  return ''
}
function Wait-Stage([string]$log) {
  while ($true) {
    $code = Get-ExitCode $log
    if ($code) { return $code }
    $id = [int]"$(Get-Content "$log.pid" -Raw)".Trim()
    if (-not (Get-Process -Id $id -ErrorAction SilentlyContinue)) {
      Start-Sleep -Seconds 5   # the exit code is written just before the process ends
      $code = Get-ExitCode $log
      if ($code) { return $code }
      return 'process vanished'
    }
    Start-Sleep -Seconds $poll
  }
}

New-Item -ItemType Directory -Force "$logs/gpu_queue" | Out-Null
try { $lock = [IO.File]::Open("$((Resolve-Path "$logs/gpu_queue").ProviderPath)\ext_sequence.lock", 'OpenOrCreate', 'ReadWrite', 'None') }
catch { Write-Output "[ext] lock not available, another sequence is running? $($_.Exception.Message)"; exit 6 }

Write-Output "[ext] waiting for $gate since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds $poll }
Write-Output "[ext] axis chain ended with '$("$(Get-Content $gate -Raw)".Trim())', start at $(Get-Date -Format o)"
$failed = @()
foreach ($s in $stages) {
  $log = "$logs/$($s.log)"
  $code = Get-ExitCode $log
  if ($code -in '0', '4') { Write-Output "[ext] $($s.log) already finished with $code"; continue }
  $freeGb = [IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
  if ($freeGb -lt 20) { Write-Output "[ext] only $freeGb GiB free before $($s.log)"; exit 5 }
  Write-Output "[ext] $($s.log) start $(Get-Date -Format o)"
  $p = Start-Process $pyw -Wait -PassThru -ArgumentList ("$detach --log $log -- powershell.exe -NoProfile " +
    "-ExecutionPolicy Bypass -File $($s.file) $($s.args)").Trim()
  # relay_detach: 0 started, 3 a live run already owns this log (started by hand), else the start failed.
  if ($p.ExitCode -notin 0, 3) { Write-Output "[ext] $($s.log) did not start: $($p.ExitCode)"; $failed += $s.log; continue }
  $code = Wait-Stage $log
  Write-Output "[ext] $($s.log) ended with $code at $(Get-Date -Format o)"
  if ($code -notin '0', '4') { $failed += $s.log }
}
Write-Output "[ext] sequence ended at $(Get-Date -Format o), failed: '$($failed -join ', ')'"
if ($failed.Count -gt 0) { exit 3 }
exit 0
