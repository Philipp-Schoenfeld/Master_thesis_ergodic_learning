Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# #46 E1.1-S5 escalation (AK, dit630+A25 and lawn, seeds 3-4, all 25 VAL shapes, identical E1.1
# settings) followed by the registered E2.7-P peak runs (#63, decisions.md 22.12.2026 01:10) and the
# PEAK36 TSVEC beta=100 control (decisions.md 22.12.2026 01:45). One GPU job at a time via the W8
# GPU yield protocol: this chain announces itself with runs/logs/gpu_queue/s5_peaks.request, so the
# W8 screen chain pauses before its next invocation; this chain waits until no research runner is
# active, then runs its jobs sequentially and deletes the request file at the end (also on failure).
# Exit codes: 0 all done, 2 S5 incomplete, 3 S5 analysis failed, 4 a peak run incomplete,
# 5 peak analysis failed.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/s5_peaks.request"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_missions|analyze_e1|eval_w8|w8[\\/.]train'
New-Item -ItemType Directory -Force $queue | Out-Null
Set-Content -Encoding utf8 $req "gpu_s5_peaks_chain.ps1 (#46, #63) requested at $(Get-Date -Format o)"

function Get-Busy {
  @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object { $_.CommandLine -match $pattern })
}
function Wait-Free {
  # Two consecutive free checks 60 s apart, so a runner that passed its own check just before the
  # request file appeared is still seen.
  $free = 0
  while ($free -lt 2) {
    if ((Get-Busy).Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 } else { $free += 1; Start-Sleep -Seconds 60 }
  }
}
function Invoke-Runner([string]$id, [string[]]$a, [string]$okKey) {
  foreach ($i in 1..4) {
    Wait-Free
    $args1 = @($a)
    if (Test-Path "$k/runs/$id/manifest.json") { $args1 += '--resume' }
    # Keep all output out of the function's return value (only $true/$false is returned).
    Write-Host "[chain] $id invocation $i start $(Get-Date -Format o)"
    & $py @args1 | Out-Host
    Write-Host "[chain] $id invocation $i exit $LASTEXITCODE at $(Get-Date -Format o)"
    $st = "$k/runs/$id/status.json"
    if (Test-Path $st) {
      $s = Get-Content $st -Raw | ConvertFrom-Json
      if ($okKey -eq 'complete' -and $s.complete) { return $true }
      if ($okKey -eq 'cells' -and $s.complete_cells -eq $s.total_cells) { return $true }
    }
  }
  return $false
}

try {
  Write-Output "[chain] request filed at $(Get-Date -Format o); waiting for a free GPU"
  # --- #46 S5 ---
  $ok = Invoke-Runner 'e1_1_s5_ak' @('thesis_architecture/research_2026_12/run_blind_missions.py',
    '--exp_id', 'e1_1_s5_ak', '--shape_set', 'VAL', '--seeds', '3,4', '--methods', 'dit630+A25,lawn',
    '--kernels', 'ak', '--max_minutes', '150') 'complete'
  if (-not $ok) { Write-Output '[chain] S5 incomplete'; exit 2 }
  & $py thesis_architecture/research_2026_12/analyze_e1.py --run e1_1_s5_ak --href e1_0_href_val --threads 4
  if ($LASTEXITCODE -ne 0) { Write-Output '[chain] analyze_e1 S5 failed'; exit 3 }
  Push-Location thesis_architecture/research_2026_12
  & "../../$py" analyze_e1_s5.py
  $c = $LASTEXITCODE
  Pop-Location
  Write-Output "[chain] analyze_e1_s5 exit $c at $(Get-Date -Format o)"
  if ($c -ne 0) { exit 3 }
  # --- #63 E2.7-P (registered commands) + PEAK36 TSVEC beta=100 control ---
  $rq = 'thesis_architecture/research_2026_12/run_prior_quality.py'
  $peak = @('--shape_set', 'PEAK36', '--seeds', '0,1,2', '--pools', '16', '--steps', '16', '--device', 'cuda', '--max_minutes', '90')
  $ok = Invoke-Runner 'e2_7p_peaks' (@($rq, '--exp_id', 'e2_7p_peaks', '--methods', 'tsp_fill,dit630,old500',
    '--solvers', 'adam,tsvec,sun', '--budgets', '0,25,100') + $peak) 'cells'
  if (-not $ok) { Write-Output '[chain] e2_7p_peaks incomplete'; exit 4 }
  $ok = Invoke-Runner 'e2_7p_envelope' (@($rq, '--exp_id', 'e2_7p_envelope', '--methods', 'tsp_fill,ray,rw,dit630,old500',
    '--solvers', 'adam', '--budgets', '0,100,1000') + $peak) 'cells'
  if (-not $ok) { Write-Output '[chain] e2_7p_envelope incomplete'; exit 4 }
  $ok = Invoke-Runner 'e2_7p_peaks_tsvec_b100' (@($rq, '--exp_id', 'e2_7p_peaks_tsvec_b100', '--methods', 'tsp_fill,dit630,old500',
    '--solvers', 'tsvec', '--tsvec_beta', '100', '--budgets', '0,25,100') + $peak) 'cells'
  if (-not $ok) { Write-Output '[chain] e2_7p_peaks_tsvec_b100 incomplete'; exit 4 }
  New-Item -ItemType Directory -Force "$k/e2_7/peaks" | Out-Null
  & $py thesis_architecture/research_2026_12/analyze_peaks.py "$k/runs/e2_7p_peaks" "$k/e2_7/val_freeze.json" "$k/e2_7/peaks/peaks" --envelope_runs "$k/runs/e2_7p_envelope"
  if ($LASTEXITCODE -ne 0) { Write-Output '[chain] analyze_peaks failed'; exit 5 }
  Write-Output "[chain] all done at $(Get-Date -Format o)"
  exit 0
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
