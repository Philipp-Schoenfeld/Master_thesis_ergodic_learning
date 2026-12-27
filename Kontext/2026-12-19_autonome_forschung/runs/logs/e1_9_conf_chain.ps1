param(
  [switch]$DryRun
)
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# E1.9-CONF: CONF25 confirmation of tsp_ucb and smc (300 missions, about 1.8 h GPU plus about 35 min CPU),
# paired 1-to-1 with runs/e1_6_conf, runs/e1_8_gpmi_conf and runs/e1_0_href_conf/h_ref.json.
# Rule: decisions.md 27.12.2026 (#155). Modelled on e1_8_conf_chain.ps1.
# Refuses to start before the non-author review reviews/e1_9_conf_implementation_r1.md exists. Requests the GPU only
# after e1_6_sun_chain.ps1 has ended, so that its CPU analysis does not disturb the planning times measured here.
# Exit codes: 0 done, 2 unmet prerequisites, 3 missions incomplete, 4 analysis failed, 5 low disk (<20 GiB).
$Stage = 'e19conf'
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/$Stage.request"
$gate = "$logs/e1_6_sun_chain.log.exitcode"
$pattern = 'run_w6|run_prior_quality|time_end_to_end|time_e26_steps_clean|run_particle_sensitivity|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|w8_confirm|eval_w8|w8_rescue|w8[\\/.]train'
$code = 'thesis_architecture/research_2026_12'

$missionCmd = @(
  "$code/run_blind_smc_tsp.py",
  '--exp_id', 'e1_9_smc_tsp_conf',
  '--shape_set', 'CONF25',
  '--seeds', '0,1,2',
  '--kernels', 'rbf,ak',
  '--methods', 'smc,tsp_ucb',
  '--max_minutes', '240'
)
$analysisSteps = @(
  @("$code/analyze_e1.py", '--run', 'e1_9_smc_tsp_conf', '--href', 'e1_0_href_conf', '--device', 'cpu', '--threads', '2'),
  @("$code/analyze_e1_smc_tsp_conf.py", 'analyse')
)

if ($DryRun) {
  Write-Output "[$Stage] DRY RUN"
  Write-Output "  gate: $gate"
  Write-Output "  missions: $py $($missionCmd -join ' ') --device cuda"
  foreach ($s in $analysisSteps) { Write-Output "  analysis: $py $($s -join ' ')" }
  exit 0
}

function Test-DiskOk {
  $freeGiB = ([System.IO.DriveInfo]::new('C')).AvailableFreeSpace / 1GB
  if ($freeGiB -lt 20.0) {
    Write-Host ("[$Stage] low disk on C: {0:N2} GiB < 20 GiB" -f $freeGiB)
    return $false
  }
  return $true
}

function Test-Prerequisites {
  foreach ($f in "$k/reviews/e1_9_conf_implementation_r1.md", "$k/e1_9_conf/val_directions.csv",
      "$k/runs/e1_0_href_conf/h_ref.json", "$k/runs/e1_6_conf/analysis/missions.csv",
      "$k/runs/e1_8_gpmi_conf/analysis/missions.csv") {
    if (-not (Test-Path $f -PathType Leaf)) { Write-Host "[$Stage] missing: $f"; return $false }
  }
  return $true
}

function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
              Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 }
    elseif (++$free -lt 2) { Start-Sleep -Seconds 60 }
  }
}

function Invoke-Runner([string]$id, [string[]]$a) {
  foreach ($i in 1..4) {
    if (-not (Test-DiskOk)) { exit 5 }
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

if (-not (Test-Prerequisites)) { exit 2 }
Write-Output "[$Stage] waiting for the end of e1_6_sun_chain since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds 5 }   # ext_sequence.ps1 polls only every 120 s
if (-not (Test-DiskOk)) { exit 5 }

New-Item -ItemType Directory -Force $queue | Out-Null
while ($true) {
  while (@(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count -gt 0) { Start-Sleep -Seconds 120 }
  New-Item -ItemType File -Path $req -Value "e1_9_conf_chain.ps1 requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
  Start-Sleep -Seconds 10
  $n = try { @(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -Force $req -ErrorAction SilentlyContinue
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
try {
  $ok = Invoke-Runner 'e1_9_smc_tsp_conf' $missionCmd
  if (-not $ok) { exit 3 }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
foreach ($s in $analysisSteps) {
  & $py @s | Out-Host
  if ($LASTEXITCODE -ne 0) { Write-Output "[$Stage] $($s[0]) failed with $LASTEXITCODE"; exit 4 }
}
Write-Output "[$Stage] all done at $(Get-Date -Format o)"
exit 0
