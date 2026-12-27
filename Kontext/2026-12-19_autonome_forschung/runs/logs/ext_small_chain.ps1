param(
  [Parameter(Mandatory = $true)][ValidateSet('e26t', 'e28', 'e19')][string]$Stage,
  [switch]$DryRun
)
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# Approved extension runs that had no chain script of their own (reviews/extension_implementation_136_r1.md):
# e26t = E2.6 timing re-measurement, e28 = E2.8 particle count, e19 = E1.9 baselines smc and tsp_ucb.
# Commands as registered in decisions.md 24.12.2026 (17:30, 18:05 and the E2.6 timing audit). The E2.6 analysis
# uses the real CLI (--runs A B) instead of the --steps_run/--pools_run spelling in that entry.
# gpu_queue protocol as in e1_sens_chain.ps1: the .request makes both W8 chains pause.
# Exit codes: 0 done, 3 GPU part failed or incomplete (e26t/e28: also a rejected timing), 4 analysis failed, 5 disk.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$code = 'thesis_architecture/research_2026_12'
$queue = "$k/runs/logs/gpu_queue"
$req = "$queue/ext_$Stage.request"
$pattern = 'run_w6|run_prior_quality|time_end_to_end|time_e26_steps_clean|run_particle_sensitivity|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|w8_confirm|eval_w8|w8_rescue|w8[\\/.]train'
$jobs = @()
if ($Stage -eq 'e26t') {
  $jobs += @{id = 'e2_6_time_clean_val'; n = 300; args = @("$code/time_e26_steps_clean.py", '--max_minutes', '60')}
  $post = @(, @("$code/analyze_e2_ext.py", 'steps', '--runs', 'e2_6_steps_val', 'e2_6_pools_val',
                '--time_run', 'e2_6_time_clean_val', '--out', "$k/e2_main/steps_val_clean"))
}
elseif ($Stage -eq 'e28') {
  $jobs += @{id = 'e2_8_particles_val'; n = 600; args = @("$code/run_particle_sensitivity.py", 'sweep', '--max_minutes', '90')}
  $jobs += @{id = 'e2_8_variance_val'; n = 300; args = @("$code/run_particle_sensitivity.py", 'variance', '--max_minutes', '60')}
  $jobs += @{id = 'e2_8_timing_val'; n = 240; args = @("$code/run_particle_sensitivity.py", 'timing', '--max_minutes', '60')}
  $post = @(, @("$code/run_particle_sensitivity.py", 'analyze', '--sweep_run', "$k/runs/e2_8_particles_val",
                '--variance_run', "$k/runs/e2_8_variance_val", '--timing_run', "$k/runs/e2_8_timing_val",
                '--out', "$k/e2_8_particles"))
}
else {
  $jobs += @{id = 'e1_9_smc_tsp_val'; n = 300; args = @("$code/run_blind_smc_tsp.py", '--methods', 'smc,tsp_ucb',
    '--kernels', 'rbf,ak', '--shape_set', 'VAL', '--seeds', '0,1,2', '--max_minutes', '240')}
  $post = @(@("$code/analyze_e1.py", '--run', 'e1_9_smc_tsp_val', '--href', 'e1_0_href_val', '--device', 'cpu', '--threads', '2'),
            @("$code/analyze_e1_smc_tsp.py", '--base', 'e1_1_main_val', '--ext', 'e1_9_smc_tsp_val'))
}
if ($DryRun) {
  foreach ($j in $jobs) { "GPU $($j.id) ($($j.n)): $py $($j.args -join ' ') --exp_id $($j.id) --device cuda" }
  foreach ($p in $post) { "CPU $py $($p -join ' ')" }
  exit 0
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
  foreach ($i in 1..4) {
    if (([IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB) -lt 20) { Write-Host "[ext $Stage] less than 20 GiB free"; exit 5 }
    Wait-Free
    $a = @($j.args) + @('--exp_id', $j.id, '--device', 'cuda')
    if (Test-Path "$k/runs/$($j.id)/manifest.json") { $a += '--resume' }
    Write-Host "[ext $Stage] $($j.id) invocation $i start $(Get-Date -Format o)"
    & $py @a | Out-Host
    $c = $LASTEXITCODE
    Write-Host "[ext $Stage] $($j.id) invocation $i exit $c at $(Get-Date -Format o)"
    $st = "$k/runs/$($j.id)/status.json"
    if ($c -notin 0, 2 -or -not (Test-Path $st)) { return $false }   # 2: time budget hit in the RQ2 runners
    $s = Get-Content $st -Raw | ConvertFrom-Json
    if ($null -ne $s.total_cells) {
      if ($s.total_cells -ne $j.n) { return $false }
      if ($c -eq 0 -and $s.complete_cells -eq $j.n) { return $true }
    } else {
      if ($c -ne 0 -or $s.total -ne $j.n) { return $false }
      if ($s.complete) { return $true }
      if (-not $s.budget_hit) { return $false }
    }
  }
  return $false
}

New-Item -ItemType Directory -Force $queue | Out-Null
while ($true) {
  while (@(Get-ChildItem $queue -Filter *.request).Count -gt 0) { Start-Sleep -Seconds 120 }
  New-Item -ItemType File -Path $req -Value "ext_small_chain.ps1 $Stage requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
  Start-Sleep -Seconds 10
  $n = try { @(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -Force $req
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
try {
  foreach ($j in $jobs) { if (-not (Invoke-Job $j)) { exit 3 } }
}
finally { Remove-Item -Force $req -ErrorAction SilentlyContinue }
foreach ($p in $post) {
  & $py @p | Out-Host
  if ($LASTEXITCODE -ne 0) { exit 4 }
}
exit 0
