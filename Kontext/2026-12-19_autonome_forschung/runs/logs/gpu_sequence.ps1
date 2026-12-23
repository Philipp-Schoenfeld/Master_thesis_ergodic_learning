param([switch]$DryRun, [string]$TestSpec = '')
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# Starts the approved, unchanged stage chains one after the other in the registered order (decisions.md
# 22.12.2026 14:17 and 18:15): V2, E2.6, E2.3 (ood, obs), E1.4, E1.5, V3, E1.8. No session is needed between
# stages. Every stage keeps its own gate, gpu_queue request, resume logic and prerequisite check.
# Each stage runs through relay_detach with its documented log, so <log>.exitcode exists as before and a
# stage started by hand is waited for instead of being started twice.
# Stage exit 0: next stage. Exit 4 (GPU part complete, CPU analysis failed): next stage, which refuses with 2
# if it needs the missing table. Anything else: stop, a session has to look at the cause.
# Start again after a repair: stages with exit code 0 or 4 are skipped.
# Exit codes: 0 all stages done, 2 E1.6 gate not usable, 3 a stage failed, 5 less than 20 GiB free disk,
# 6 another sequence is running, 7 N=64 memory probe failed.
# -TestSpec <json>: self-test with fake stages {logs, gate, stages:[{log, file, args}]}, no probe.
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$gate = "$logs/e1_6_conf_chain.log.exitcode"
$pyw = 'C:/Users/Philipp/AppData/Local/Python/pythoncore-3.14-64/pythonw.exe'
$detach = 'C:/Users/Philipp/Documents/Uni/Master_Thesis/AI_coding_setup/bin/relay_detach.py'
$pattern = 'run_w6|run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|w8_confirm|eval_w8|w8_rescue|w8[\\/.]train'
$poll = 120
$stages = @(
  @{log = 'w6_v2_chain.log'; file = "$logs/w6_chain.ps1"; args = '-Stage v2'},
  @{log = 'probe'},
  @{log = 'e2_6_steps_chain.log'; file = "$logs/e2_3_6_chain.ps1"; args = '-Stage steps'},
  @{log = 'e2_3_ood_chain.log'; file = "$logs/e2_3_6_chain.ps1"; args = '-Stage ood'},
  @{log = 'e2_3_obs_chain.log'; file = "$logs/e2_3_6_chain.ps1"; args = '-Stage obs'},
  @{log = 'e1_4_chain.log'; file = "$logs/e1_4_5_chain.ps1"; args = '-Stage e14'},
  @{log = 'e1_5_chain.log'; file = "$logs/e1_4_5_chain.ps1"; args = '-Stage e15'},
  @{log = 'w6_v3_chain.log'; file = "$logs/w6_chain.ps1"; args = '-Stage v3'},
  @{log = 'e1_8_chain.log'; file = "$logs/e1_8_chain.ps1"; args = ''}
)
if ($TestSpec) {
  $t = Get-Content $TestSpec -Raw | ConvertFrom-Json
  $logs = $t.logs; $gate = $t.gate; $stages = @($t.stages); $poll = 1
}
if ($DryRun) {
  foreach ($s in $stages) { "$($s.log): $($s.file) $($s.args)" }
  exit 0
}

function Get-ExitCode([string]$log) {
  $f = "$log.exitcode"
  if (Test-Path $f -PathType Leaf) { return "$(Get-Content $f -Raw)".Trim() }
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
function Invoke-Probe {
  # E2.6 pre-start check from decisions.md 22.12.2026 14:17: 64 candidates with 100 ODE steps on the 8 GB GPU.
  $id = 'e2_6_probe_n64'
  if (Test-Path "$k/runs/$id/status.json") {
    $s = Get-Content "$k/runs/$id/status.json" -Raw | ConvertFrom-Json
    if ($s.total_cells -gt 0 -and $s.total_cells -eq $s.complete_cells) { return $true }
  }
  $req = "$logs/gpu_queue/e2_6_probe.request"
  while (@(Get-ChildItem "$logs/gpu_queue" -Filter *.request).Count -gt 0) { Start-Sleep -Seconds $poll }
  New-Item -ItemType File -Path $req -Value "gpu_sequence.ps1 probe $(Get-Date -Format o)" | Out-Null
  try {
    $free = 0
    while ($free -lt 2) {
      $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -match $pattern })
      if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 } else { $free += 1; Start-Sleep -Seconds 60 }
    }
    $a = "thesis_architecture/research_2026_12/run_prior_quality.py --exp_id $id --shape_set VAL --shapes A " +
      '--methods dit630,unet630,old500 --solvers adam --budgets 0,25 --reference_id e2_0_ref3000_val ' +
      '--steps 100 --pools 64 --seeds 0 --max_minutes 30'
    if (Test-Path "$k/runs/$id/manifest.json") { $a += ' --resume' }
    $p = Start-Process '.venv/Scripts/python.exe' -ArgumentList $a -NoNewWindow -PassThru
    $null = $p.Handle   # keeps ExitCode readable after the process has ended
    $peak = 0
    while (-not $p.HasExited) {
      $m = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
      if ("$m" -match '^\s*(\d+)') { $peak = [Math]::Max($peak, [int]$Matches[1]) }
      Start-Sleep -Seconds 1
    }
    $p.WaitForExit()
    Write-Host "[seq] probe N=64, 100 steps: exit $($p.ExitCode), peak GPU memory $peak MiB (whole card)"
    return $p.ExitCode -eq 0
  }
  finally { Remove-Item -Force $req -ErrorAction SilentlyContinue }
}

New-Item -ItemType Directory -Force "$logs/gpu_queue" | Out-Null
try { $lock = [IO.File]::Open("$((Resolve-Path "$logs/gpu_queue").ProviderPath)\sequence.lock", 'OpenOrCreate', 'ReadWrite', 'None') }
catch { Write-Output "[seq] lock not available, another sequence is running? $($_.Exception.Message)"; exit 6 }

Write-Output "[seq] waiting for the E1.6 chain since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds $poll }
$g = "$(Get-Content $gate -Raw)".Trim()
if ($g -notin '0', '4') { Write-Output "[seq] E1.6 ended with $g"; exit 2 }
Write-Output "[seq] gate open with $g at $(Get-Date -Format o)"

foreach ($s in $stages) {
  $freeGb = [IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
  if ($freeGb -lt 20) { Write-Output "[seq] only $freeGb GiB free before $($s.log)"; exit 5 }
  if ($s.log -eq 'probe') {
    if (-not (Invoke-Probe)) { Write-Output '[seq] N=64 probe failed'; exit 7 }
    continue
  }
  $log = "$logs/$($s.log)"
  $code = Get-ExitCode $log
  if ($code -in '0', '4') { Write-Output "[seq] $($s.log) already finished with $code"; continue }
  Write-Output "[seq] $($s.log) start $(Get-Date -Format o)"
  $p = Start-Process $pyw -Wait -PassThru -ArgumentList ("$detach --log $log -- powershell.exe -NoProfile " +
    "-ExecutionPolicy Bypass -File $($s.file) $($s.args)").Trim()
  # relay_detach: 0 started, 3 a live run already owns this log (started by hand), else the start failed.
  if ($p.ExitCode -notin 0, 3) { Write-Output "[seq] $($s.log) did not start: $($p.ExitCode)"; exit 3 }
  $code = Wait-Stage $log
  Write-Output "[seq] $($s.log) ended with $code at $(Get-Date -Format o)"
  if ($code -notin '0', '4') { exit 3 }
}
Write-Output "[seq] all stages done at $(Get-Date -Format o)"
exit 0
