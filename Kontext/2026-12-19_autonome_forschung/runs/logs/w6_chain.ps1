param([Parameter(Mandatory = $true)][ValidateSet('v2', 'v3')][string]$Stage)
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# W6: V2 (CFG 1 + cached conditioning) or V3 (belief guidance), one stage per call so that the W8 chains can use
# the GPU in between. Pre-registration and commands: decisions.md 22.12.2026 (#71).
# DO NOT START before the non-author implementation review of #71 approves.
# Require the E1.6 exit marker before requesting the GPU.
# Exit codes: 0 done, 3 runs incomplete, 4 analysis failed.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/w6_$Stage.request"
$gate = "$logs/e1_6_conf_chain.log.exitcode"
$pattern = 'run_w6|run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|eval_w8|w8[\\/.]train'
$code = 'thesis_architecture/research_2026_12'
$run = "$code/run_w6.py"

function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
              Where-Object { $_.CommandLine -match $pattern })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 } else { $free += 1; Start-Sleep -Seconds 60 }
  }
}
function Test-Complete([string]$id) {
  $st = "$k/runs/$id/status.json"
  if (-not (Test-Path $st)) { return $false }
  $s = Get-Content $st -Raw | ConvertFrom-Json
  if ($null -ne $s.total_cells) { return $s.total_cells -eq $s.complete_cells }
  return [bool]$s.complete
}
function Invoke-Runner([string]$id, [string[]]$a) {
  foreach ($i in 1..5) {
    Wait-Free
    $args1 = @($run, $a[0], '--exp_id', $id) + $a[1..($a.Count - 1)]
    if (Test-Path "$k/runs/$id/manifest.json") { $args1 += '--resume' }
    Write-Host "[w6 $Stage] $id invocation $i start $(Get-Date -Format o)"
    & $py @args1 | Out-Host
    Write-Host "[w6 $Stage] $id invocation $i exit $LASTEXITCODE at $(Get-Date -Format o)"
    if ($LASTEXITCODE -eq 0 -and (Test-Complete $id)) { return $true }
  }
  return $false
}

Write-Output "[w6 $Stage] waiting for the E1.6 chain since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds 120 }
New-Item -ItemType Directory -Force $queue | Out-Null
# One GPU request at a time. Two chains can pass the empty-queue check together: then this one yields and waits
# a random time, so that both cannot repeat it in lockstep.
while ($true) {
  while (@(Get-ChildItem $queue -Filter *.request).Count -gt 0) { Start-Sleep -Seconds 120 }
  # Create exclusively so two invocations of the same stage cannot share a request.
  New-Item -ItemType File -Path $req -Value "w6_chain.ps1 $Stage requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
  Start-Sleep -Seconds 10
  # A failed listing counts as a conflict: aborting here would leave the request behind and block the queue.
  $n = try { @(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -Force $req
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
Write-Output "[w6 $Stage] gate open at $(Get-Date -Format o)"
try {
  if ($Stage -eq 'v2') {
    $cfg = 'old500,old500_c1,dit630,dit630_c1,unet630,unet630_c1'
    $steps = '0,10,25,35,50,75,100,150,200,300'
    $jobs = @(
      @('e6_2_time_val', @('timing', '--shape_set', 'VAL', '--methods',
        'old500,old500_c2,old500_c1,dit630,dit630_c2,dit630_c1,unet630,unet630_c2,unet630_c1',
        '--pools', '1,16', '--solvers', 'adam', '--budgets', '0,25,100,500', '--repeats', '3', '--max_minutes', '180')),
      @('e6_2_cfg_val', @('curves', '--shape_set', 'VAL', '--methods', $cfg, '--pools', '16', '--solvers', 'adam',
        '--budgets', $steps, '--seeds', '0,1,2', '--max_minutes', '180')),
      @('e6_2_cfg_conf', @('curves', '--shape_set', 'CONF25', '--methods', $cfg, '--pools', '16', '--solvers', 'adam',
        '--budgets', $steps, '--seeds', '0,1,2,3,4,5,6,7,8,9', '--max_minutes', '300')),
      @('e6_2_pool_conf', @('curves', '--shape_set', 'CONF25', '--methods', 'old500_c1,dit630_c1,unet630_c1',
        '--pools', '1,16', '--solvers', 'adam', '--seeds', '0,1,2', '--max_minutes', '180'))
    )
  }
  else {
    $jobs = @(, @('e6_3_guided_val', @('missions', '--shape_set', 'VAL', '--seeds', '0,1,2', '--kernels', 'rbf,ak',
      '--methods', 'dit630g1@0,dit630g0@0,dit630g1+A25,dit630g0+A25', '--max_minutes', '900')))
  }
  foreach ($j in $jobs) { if (-not (Invoke-Runner $j[0] $j[1])) { exit 3 } }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
$out = "$k/w6"
if ($Stage -eq 'v2') {
  $steps = @(
    @("$code/analyze_w6.py", 'v2', '--run', 'e6_2_cfg_val', '--time_run', 'e6_2_time_val', '--out', "$out/v2_val"),
    @("$code/analyze_w6.py", 'v2', '--run', 'e6_2_cfg_conf', '--time_run', 'e6_2_time_val', '--out', "$out/v2_conf"),
    @("$code/analyze_w6.py", 'v1', '--run', 'e6_2_pool_conf', '--time_run', 'e6_2_time_val', '--suffix', '_c1',
      '--out', "$out/v1_conf_c1")
  )
}
else {
  $steps = @(
    @("$code/analyze_e1.py", '--run', 'e6_3_guided_val', '--href', 'e1_0_href_val', '--threads', '4'),
    @("$code/analyze_w6.py", 'v3', '--base_run', 'e1_1_main_val', '--run', 'e6_3_guided_val', '--out', "$out/v3_val")
  )
}
foreach ($s in $steps) {
  & $py @s
  if ($LASTEXITCODE -ne 0) { Write-Output "[w6 $Stage] $($s[0]) failed with $LASTEXITCODE"; exit 4 }
}
Write-Output "[w6 $Stage] all done at $(Get-Date -Format o)"
exit 0
