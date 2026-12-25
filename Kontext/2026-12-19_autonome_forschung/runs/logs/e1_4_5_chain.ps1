param([Parameter(Mandatory = $true)][ValidateSet('e14', 'e15')][string]$Stage)
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# E1.4 (prior x refinement factorial) or E1.5 (dice6 obstacles), one stage per call so that the W8 chains
# can use the GPU in between. Pre-registration and commands: decisions.md 22.12.2026 (#70).
# DO NOT START before the non-author implementation review of #70 approves.
# Require E1.6 and the preceding stage before requesting the GPU via the W8
# gpu_queue protocol, held during the GPU part only. Exit codes: 0 done, 2 prerequisite or H_ref failed,
# 3 missions incomplete, 4 analysis failed.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/$Stage.request"
$gate = "$logs/e1_6_conf_chain.log.exitcode"
$pattern = 'run_w6|run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|eval_w8|w8_rescue|w8[\\/.]train'
$code = 'thesis_architecture/research_2026_12'
$ext = "$code/run_blind_extensions.py"

function Test-Prerequisites {
  $marker = (Get-Content $gate -Raw -ErrorAction Stop).Trim()
  # A CPU-only repair after exit 4 leaves the original E1.6 marker in place.
  if ($marker -notin '0','4' -or
      -not (Test-Path "$k/runs/e1_6_conf/analysis/stats/f1_replication.csv" -PathType Leaf)) { return $false }
  $previous = if ($Stage -eq 'e14') { 'e2_main/obstacles_val/arms.csv' }
              else { 'runs/e1_4_factorial_val/analysis/factorial/e14_cells.csv' }
  return (Test-Path "$k/$previous" -PathType Leaf)
}
function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
              Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 } else { $free += 1; Start-Sleep -Seconds 60 }
  }
}
# Pre-missions diagnosed 1/50 spread exception (decisions.md 25.12.2026 23:55 MEZ):
# rbf:rand_gmm_complex_0 has normal absolute spread 0.0230 (15-seed median 0.0999 vs frozen 0.1049,
# pure sigma=0.05 sensor noise), but smallest H0 (0.273) + 15.8% obstacle-masked mass -> ratio 0.137.
$dice6SpreadExceptions = @('rbf:rand_gmm_complex_0')

function Test-Dice6HrefComplete([string]$id) {
  $st = "$k/runs/$id/status.json"
  $hf = "$k/runs/$id/h_ref.json"
  if (-not (Test-Path $st -PathType Leaf) -or -not (Test-Path $hf -PathType Leaf)) { return $false }
  $status = Get-Content $st -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
  if (-not ($status.complete -and $status.complete_cells -eq 300 -and $status.n_targets -eq 50 -and $status.all_below_prior)) {
    return $false
  }
  $href = Get-Content $hf -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
  foreach ($kProp in $href.PSObject.Properties) {
    foreach ($sProp in $kProp.Value.PSObject.Properties) {
      $v = $sProp.Value
      if (-not $v.accept_below_prior) { return $false }
      $key = "$($kProp.Name):$($sProp.Name)"
      if (-not $v.accept_spread -and ($dice6SpreadExceptions -notcontains $key)) { return $false }
    }
  }
  return $true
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
    if ($LASTEXITCODE -ne 0) { return $false }
    $status = Get-Content $st -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
    if ($status.complete) {
      if ($id -eq 'e1_0_href_val_dice6') {
        return (Test-Dice6HrefComplete $id)
      }
      $expected = if ($Stage -eq 'e14') { 1650 } else { 1200 }
      return ($status.total -eq $expected -and ($status.new + $status.skipped_existing) -eq $expected)
    }
    # as_reference reports complete_cells < total on timeout, without budget_hit.
    if ($id -eq 'e1_0_href_val_dice6') {
      if ($status.total -ne 300 -or $status.complete_cells -ge 300) { return $false }
    } elseif (-not $status.budget_hit) { return $false }
  }
  return $false
}

Write-Output "[$Stage] waiting for the E1.6 chain since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds 120 }
if (-not (Test-Prerequisites)) {
  Write-Output "[$Stage] E1.6 failed or preceding analysis missing"
  exit 2
}
Write-Output "[$Stage] gate open at $(Get-Date -Format o), exit code file present: $(Test-Path $gate)"
New-Item -ItemType Directory -Force $queue | Out-Null
# One GPU request at a time. Two chains can pass the empty-queue check together: then this one yields and waits
# a random time, so that both cannot repeat it in lockstep.
while ($true) {
  while (@(Get-ChildItem $queue -Filter *.request).Count -gt 0) { Start-Sleep -Seconds 120 }
  # Create exclusively so two invocations of the same stage cannot share a request.
  New-Item -ItemType File -Path $req -Value "e1_4_5_chain.ps1 $Stage requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
  Start-Sleep -Seconds 10
  # A failed listing counts as a conflict: aborting here would leave the request behind and block the queue.
  $n = try { @(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -Force $req
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
try {
  if ($Stage -eq 'e14') {
    $ok = Invoke-Runner 'e1_4_factorial_val' @($ext, 'missions', '--exp_id', 'e1_4_factorial_val',
      '--shape_set', 'VAL', '--seeds', '0,1,2', '--kernels', 'rbf,ak', '--methods',
      'lin@0,lin+A25,dit630+A100,unet630+A100,old500+A100,lin+T40,dit630+T40,lin+U40,dit630+U40,lin+S60,dit630+S60',
      '--max_minutes', '900')
    if (-not $ok) { exit 3 }
  }
  else {
    if (Test-Dice6HrefComplete 'e1_0_href_val_dice6') {
      Write-Host "[$Stage] e1_0_href_val_dice6 already complete and verified (exceptions: $($dice6SpreadExceptions -join ','))"
      $ok = $true
    }
    else {
      $ok = Invoke-Runner 'e1_0_href_val_dice6' @($ext, 'href', '--obstacles', 'dice6',
        '--exp_id', 'e1_0_href_val_dice6', '--shape_set', 'VAL', '--max_minutes', '180')
    }
    if (-not $ok) { exit 2 }
    $ok = Invoke-Runner 'e1_5_dice6_val' @($ext, 'missions', '--exp_id', 'e1_5_dice6_val',
      '--obstacles', 'dice6', '--shape_set', 'VAL', '--seeds', '0,1,2', '--kernels', 'rbf,ak',
      '--methods', 'M1c,dit630@0,old500@0', '--max_minutes', '900')
    if (-not $ok) { exit 3 }
  }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
if ($Stage -eq 'e14') {
  $steps = @(
    @("$code/analyze_e1.py", '--run', 'e1_4_factorial_val', '--href', 'e1_0_href_val', '--threads', '4'),
    @("$code/analyze_e1_factorial.py", '--base', 'e1_1_main_val', '--ext', 'e1_4_factorial_val')
  )
}
else {
  $steps = @(
    @("$code/analyze_e1.py", '--run', 'e1_5_dice6_val', '--href', 'e1_0_href_val_dice6', '--threads', '4'),
    @("$code/analyze_e1_obstacles.py", '--run', 'e1_5_dice6_val', '--href', 'e1_0_href_val_dice6',
      '--allow_spread_exceptions', ($dice6SpreadExceptions -join ',')),
    @("$code/analyze_e1_stats.py", '--run', 'e1_5_dice6_val'),
    @("$code/analyze_e1_rounds.py", '--run', 'e1_5_dice6_val', '--no_figures')
  )
}
foreach ($s in $steps) {
  & $py @s
  if ($LASTEXITCODE -ne 0) { Write-Output "[$Stage] $($s[0]) failed with $LASTEXITCODE"; exit 4 }
}
Write-Output "[$Stage] all done at $(Get-Date -Format o)"
exit 0
