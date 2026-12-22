Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# #60 E2.1-T: TSVEC pool-16 re-measurement (commands registered in decisions.md 22.12.2026 01:45,
# reviewed in reviews/e2_1t_implementation_r1.md). Starts after the W8 backbone screening: gate =
# w8_screen_chain.log.exitcode, or the screening chain process no longer exists (e.g. it was killed).
# Then it files a W8 GPU request (gpu_queue protocol) and waits for two free checks 60 s apart before
# every runner invocation, so only one research runner uses the GPU.
# Order: beta=100 VAL + CONF25 (main setting), then uncoupled VAL + CONF25 (sensitivity), then CPU analysis.
# Exit codes: 0 all done, 2 beta=100 incomplete, 3 uncoupled incomplete, 4 analysis failed.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/e2_1t.request"
$gate = "$logs/w8_screen_chain.log.exitcode"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_missions|as_reference|analyze_e1|w8_frozen_panel|eval_w8|w8[\\/.]train'

function Test-ScreenAlive {
  @(Get-CimInstance Win32_Process -Filter "Name like 'powershell%'" |
    Where-Object { $_.CommandLine -match '-File .*w8_screen_chain\.ps1' }).Count -gt 0
}
function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
              Where-Object { $_.CommandLine -match $pattern })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 } else { $free += 1; Start-Sleep -Seconds 60 }
  }
}
function Invoke-Curves([string]$id, [string]$set, [string]$ref, [string]$methods, [string[]]$setting) {
  foreach ($i in 1..4) {
    Wait-Free
    $a = @('thesis_architecture/research_2026_12/run_prior_quality.py', '--exp_id', $id, '--shape_set', $set,
           '--methods', $methods, '--pools', '16', '--steps', '16', '--seeds', '0,1,2', '--solvers', 'tsvec') +
         $setting + @('--reference_id', $ref, '--device', 'cuda', '--max_minutes', '480')
    if (Test-Path "$k/runs/$id/manifest.json") { $a += '--resume' }
    # Host output only, so the function returns nothing but $true/$false.
    Write-Host "[e21t] $id invocation $i start $(Get-Date -Format o)"
    & $py @a | Out-Host
    Write-Host "[e21t] $id invocation $i exit $LASTEXITCODE at $(Get-Date -Format o)"
    $st = "$k/runs/$id/status.json"
    if (Test-Path $st) {
      $s = Get-Content $st -Raw | ConvertFrom-Json
      if ($s.total_cells -gt 0 -and $s.complete_cells -eq $s.total_cells) { return $true }
    }
  }
  return $false
}

$val = 'old500,dit630,unet630,selfsup,ray,rw,tsp_fill,lawn'
$conf = 'old500,dit630,unet630,selfsup,ray,tsp_fill'
Write-Output "[e21t] waiting for the W8 screening since $(Get-Date -Format o)"
while (-not (Test-Path $gate) -and (Test-ScreenAlive)) { Start-Sleep -Seconds 120 }
Write-Output "[e21t] gate open at $(Get-Date -Format o), exit code file present: $(Test-Path $gate)"
New-Item -ItemType Directory -Force $queue | Out-Null
Set-Content -Encoding utf8 $req "e2_1t_chain.ps1 (#60) requested at $(Get-Date -Format o)"
try {
  $b100 = @('--tsvec_beta', '100')
  $free = @('--tsvec_coupling', 'none')
  if (-not (Invoke-Curves 'e2_1t_tsvec_b100_val' 'VAL' 'e2_0_ref3000_val' $val $b100)) { exit 2 }
  if (-not (Invoke-Curves 'e2_5t_tsvec_b100_conf' 'CONF25' 'e2_0_ref3000_conf' $conf $b100)) { exit 2 }
  if (-not (Invoke-Curves 'e2_1t_tsvec_free_val' 'VAL' 'e2_0_ref3000_val' $val $free)) { exit 3 }
  if (-not (Invoke-Curves 'e2_5t_tsvec_free_conf' 'CONF25' 'e2_0_ref3000_conf' $conf $free)) { exit 3 }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
$root = (Get-Location).Path
$r = "$root/$k/runs"
Push-Location thesis_architecture
& "$root/$py" -m research_2026_12.analyze_e21t --val "$r/e2_1_curves_val" "$r/e2_1t_tsvec_b100_val" "$r/e2_1t_tsvec_free_val" --conf "$r/e2_5_curves_conf" "$r/e2_5t_tsvec_b100_conf" "$r/e2_5t_tsvec_free_conf" --val_refs "$r/e2_0_ref3000_val/best_known.csv" --freeze "$root/$k/e2_7/val_freeze.json" --out_dir "$root/$k/e2_7/e21t"
$c = $LASTEXITCODE
Pop-Location
if ($c -ne 0) { Write-Output "[e21t] analysis failed with $c"; exit 4 }
Write-Output "[e21t] all done at $(Get-Date -Format o)"
exit 0
