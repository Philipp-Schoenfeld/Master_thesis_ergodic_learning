Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# #35 part 1: Stage-A-compatible CONF25 comparison panels of the frozen checkpoints dit630, old500
# and selfsup (w8_frozen_panel.py, reviewed in #54; 75 rows, ~30-60 min GPU). Independent of the
# full-budget trainings. Runs after gpu_s5_peaks_chain.ps1 has finished (its exitcode file exists)
# and before the W8 screen continues, via the W8 GPU yield protocol (request file in gpu_queue).
# Completion is judged by rows.csv (75 rows with distinct (candidate, shape)), not by the exit code.
# Exit codes: 0 complete, 2 incomplete after 3 invocations.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/w8_frozen_conf25.request"
$out = "$k/w8/frozen_conf25"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_missions|analyze_e1|eval_w8|w8[\\/.]train|w8_frozen_panel'
New-Item -ItemType Directory -Force $queue | Out-Null

Write-Output "[chain] waiting for gpu_s5_peaks_chain to finish at $(Get-Date -Format o)"
while (-not (Test-Path "$logs/gpu_s5_peaks_chain.log.exitcode")) { Start-Sleep -Seconds 120 }
Set-Content -Encoding utf8 $req "w8_frozen_conf25_chain.ps1 (#35) requested at $(Get-Date -Format o)"

function Get-Busy {
  @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object { $_.CommandLine -match $pattern })
}
function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    if ((Get-Busy).Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 } else { $free += 1; Start-Sleep -Seconds 60 }
  }
}
function Test-Complete {
  if (-not (Test-Path "$out/rows.csv")) { return $false }
  $rows = @(Import-Csv "$out/rows.csv")
  $keys = @($rows | ForEach-Object { "$($_.candidate)|$($_.shape)" } | Sort-Object -Unique)
  return ($keys.Count -eq 75)
}

try {
  foreach ($i in 1..3) {
    Wait-Free
    Write-Output "[chain] w8_frozen_panel invocation $i start $(Get-Date -Format o)"
    Push-Location thesis_architecture
    & "../$py" -m research_2026_12.w8_frozen_panel --out "../$out" --shape_set CONF25 --device cuda | Out-Host
    $c = $LASTEXITCODE
    Pop-Location
    Write-Output "[chain] w8_frozen_panel invocation $i exit $c at $(Get-Date -Format o)"
    if (Test-Complete) { Write-Output "[chain] complete (75 rows) at $(Get-Date -Format o)"; exit 0 }
  }
  Write-Output '[chain] frozen panel incomplete'
  exit 2
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}
