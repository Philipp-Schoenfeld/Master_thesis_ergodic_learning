param(
  [ValidateSet('coupled', 'misspec', 'all')]
  [string]$Stage = 'coupled',
  [switch]$DryRun
)
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# #151: S2 RBF length-scale sensitivity for gpmi1 (coupled S2: 150 missions ~55 min GPU;
# optional misspec control: 150 missions ~55 min GPU).
# Pre-registration: decisions.md 27.12.2026 (#151).
# DO NOT START before a non-author implementation review approves run_blind_gpmi_s2.py,
# analyze_e1_gpmi_s2.py and this chain script, AND for `coupled` after stage `s2` of
# ext_sequence.ps1 has finished (needs e1_0_href_val_ls004/ls016 and e1_s2_ls004/ls016_val).
# Exit codes: 0 done, 2 unmet prerequisites, 3 missions incomplete, 4 analysis failed, 5 low disk (<20 GiB).
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/e1_s2_gpmi_$Stage.request"
$pattern = 'run_w6|run_prior_quality|time_end_to_end|time_e26_steps_clean|run_particle_sensitivity|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|w8_confirm|eval_w8|w8_rescue|w8[\\/.]train'
$code = 'thesis_architecture/research_2026_12'
$wrap = "$code/run_blind_gpmi_s2.py"
$an = "$code/analyze_e1_gpmi_s2.py"

$coupledJobs = @(
  @{ id = 'e1_s2_gpmi_ls004_val'; href = 'e1_0_href_val_ls004'; expected = 75
     args = @($wrap, 'missions', '--exp_id', 'e1_s2_gpmi_ls004_val', '--shape_set', 'VAL',
              '--kernels', 'rbf', '--seeds', '0,1,2', '--methods', 'gpmi1',
              '--lengthscale', '0.04', '--max_minutes', '120') },
  @{ id = 'e1_s2_gpmi_ls016_val'; href = 'e1_0_href_val_ls016'; expected = 75
     args = @($wrap, 'missions', '--exp_id', 'e1_s2_gpmi_ls016_val', '--shape_set', 'VAL',
              '--kernels', 'rbf', '--seeds', '0,1,2', '--methods', 'gpmi1',
              '--lengthscale', '0.16', '--max_minutes', '120') }
)
$misspecJobs = @(
  @{ id = 'e1_s2_gpmi_mis004_val'; href = 'e1_0_href_val'; expected = 75
     args = @($wrap, 'missions', '--exp_id', 'e1_s2_gpmi_mis004_val', '--shape_set', 'VAL',
              '--kernels', 'rbf', '--seeds', '0,1,2', '--methods', 'gpmi1',
              '--lengthscale', '0.08', '--plan_lengthscale', '0.04', '--max_minutes', '120') },
  @{ id = 'e1_s2_gpmi_mis016_val'; href = 'e1_0_href_val'; expected = 75
     args = @($wrap, 'missions', '--exp_id', 'e1_s2_gpmi_mis016_val', '--shape_set', 'VAL',
              '--kernels', 'rbf', '--seeds', '0,1,2', '--methods', 'gpmi1',
              '--lengthscale', '0.08', '--plan_lengthscale', '0.16', '--max_minutes', '120') }
)

$jobs = @()
$post = @()
if ($Stage -in 'coupled', 'all') {
  $jobs += $coupledJobs
  $post += , @($an, 'coupled',
               '--pair', '0.04:e1_s2_ls004_val:e1_s2_gpmi_ls004_val',
               '--pair', '0.16:e1_s2_ls016_val:e1_s2_gpmi_ls016_val',
               '--out', "$k/e1_sens/s2_gpmi_coupled")
}
if ($Stage -in 'misspec', 'all') {
  $jobs += $misspecJobs
  $post += , @($an, 'misspec',
               '--pair', '0.04:e1_1_main_val:e1_s2_gpmi_mis004_val',
               '--pair', '0.16:e1_1_main_val:e1_s2_gpmi_mis016_val',
               '--matched_gpmi', 'e1_8_gpmi_val',
               '--out', "$k/e1_sens/s2_gpmi_misspec")
}

if ($DryRun) {
  Write-Output "[e1_s2_gpmi $Stage] DRY RUN"
  foreach ($j in $jobs) {
    Write-Output ("  GPU [missions] {0}: {1} {2} --device cuda" -f $j.id, $py, ($j.args -join ' '))
    Write-Output ("  CPU [analyze_e1] {0}: {1} {2}/analyze_e1.py --run {0} --href {3} --kernels rbf --device cpu --threads 2" -f $j.id, $py, $code, $j.href)
  }
  foreach ($p in $post) {
    Write-Output ("  CPU [summary] {0} {1}" -f $py, ($p -join ' '))
  }
  exit 0
}

function Test-DiskOk {
  $freeGiB = ([System.IO.DriveInfo]::new('C')).AvailableFreeSpace / 1GB
  if ($freeGiB -lt 20.0) {
    Write-Output ("[e1_s2_gpmi $Stage] low disk on C: {0:N2} GiB < 20 GiB" -f $freeGiB)
    return $false
  }
  return $true
}

function Test-Prerequisites {
  $needed = @()
  if ($Stage -in 'coupled', 'all') {
    $needed += @(
      "$k/runs/e1_0_href_val_ls004/h_ref.json",
      "$k/runs/e1_0_href_val_ls016/h_ref.json",
      "$k/runs/e1_s2_ls004_val/analysis/missions.csv",
      "$k/runs/e1_s2_ls004_val/analysis/horizons.csv",
      "$k/runs/e1_s2_ls016_val/analysis/missions.csv",
      "$k/runs/e1_s2_ls016_val/analysis/horizons.csv"
    )
  }
  if ($Stage -in 'misspec', 'all') {
    $needed += @(
      "$k/runs/e1_0_href_val/h_ref.json",
      "$k/runs/e1_1_main_val/analysis/missions.csv",
      "$k/runs/e1_1_main_val/analysis/horizons.csv",
      "$k/runs/e1_8_gpmi_val/analysis/missions.csv",
      "$k/runs/e1_8_gpmi_val/analysis/horizons.csv"
    )
  }
  foreach ($f in $needed) {
    if (-not (Test-Path $f -PathType Leaf)) {
      Write-Output "[e1_s2_gpmi $Stage] missing prerequisite: $f"
      return $false
    }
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

function Invoke-Job($j) {
  $id = $j.id; $expected = $j.expected
  foreach ($i in 1..4) {
    if (-not (Test-DiskOk)) { exit 5 }
    Wait-Free
    $args1 = @($j.args) + @('--device', 'cuda')
    if (Test-Path "$k/runs/$id/manifest.json") { $args1 += '--resume' }
    Write-Host "[e1_s2_gpmi $Stage] $id invocation $i start $(Get-Date -Format o)"
    & $py @args1 | Out-Host
    Write-Host "[e1_s2_gpmi $Stage] $id invocation $i exit $LASTEXITCODE at $(Get-Date -Format o)"
    $st = "$k/runs/$id/status.json"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $st -PathType Leaf)) { return $false }
    $status = Get-Content $st -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
    if ($status.total -ne $expected) { return $false }
    if ($status.complete) { return (($status.new + $status.skipped_existing) -eq $expected) }
    if (-not $status.budget_hit) { return $false }
  }
  return $false
}

if ($Stage -in 'coupled', 'all') {
  $s2Gate = "$logs/e1_sens_s2.log.exitcode"
  Write-Output "[e1_s2_gpmi $Stage] waiting for $s2Gate since $(Get-Date -Format o)"
  while (-not (Test-Path $s2Gate)) { Start-Sleep -Seconds 120 }
  $gv = (Get-Content $s2Gate -Raw -ErrorAction Stop).Trim()
  if ($gv -notin '0') { Write-Output "[e1_s2_gpmi $Stage] s2 gate ended with $gv"; exit 2 }
}
if (-not (Test-Prerequisites)) { exit 2 }
if (-not (Test-DiskOk)) { exit 5 }

New-Item -ItemType Directory -Force $queue | Out-Null
while ($true) {
  while (@(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count -gt 0) { Start-Sleep -Seconds 120 }
  New-Item -ItemType File -Path $req -Value "e1_s2_gpmi_chain.ps1 $Stage requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
  Start-Sleep -Seconds 10
  $n = try { @(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -Force $req -ErrorAction SilentlyContinue
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
try {
  foreach ($j in $jobs) {
    $ok = Invoke-Job $j
    if (-not $ok) { exit 3 }
  }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}

foreach ($j in $jobs) {
  & $py "$code/analyze_e1.py" --run $j.id --href $j.href --kernels rbf --device cpu --threads 2 | Out-Host
  if ($LASTEXITCODE -ne 0) { exit 4 }
}
foreach ($p in $post) {
  & $py @p | Out-Host
  if ($LASTEXITCODE -ne 0) { exit 4 }
}
Write-Output "[e1_s2_gpmi $Stage] all done at $(Get-Date -Format o)"
exit 0
