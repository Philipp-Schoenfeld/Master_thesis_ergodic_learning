param([string]$Candidate = 'BB7', [string]$Reference = '')   # -Reference: frozen R, needed for axis variants
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning\thesis_architecture'
# Registered W8 rescue run (06_w8_plan.md section 8, decisions.md 20.12.2026 item 7 and 22.12.2026 #36):
# one screening run with lr 3e-5, then the same VAL evaluation as the screening.
# It files a gpu_queue request, so the screening chain pauses after its current 120 min invocation; the
# request is removed at the end in every case. Exit codes: 0 done, 2 training incomplete, 3 evaluation failed.
$py = '../.venv/Scripts/python.exe'
$k = '../Kontext/2026-12-19_autonome_forschung'
$queue = "$k/runs/logs/gpu_queue"
$req = "$queue/w8_rescue.request"
$runDir = "$k/runs/w8_rescue/$Candidate-s42-lr3e-5"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind|run_w6|as_reference|w8_frozen_panel|w8_rescue|eval_w8|w8[\\/.]train'
New-Item -ItemType Directory -Force $queue | Out-Null

function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
              Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 60 } else { $free += 1; Start-Sleep -Seconds 45 }
  }
}

$code = 2
try {
  Set-Content -Encoding ascii $req "w8 rescue $Candidate $(Get-Date -Format o)"
  $trained = $false
  foreach ($i in 1..4) {
    Wait-Free
    $a = @('-m', 'research_2026_12.w8_rescue', '--candidate', $Candidate, '--seed', '42', '--max_updates', '13320',
           '--max_minutes', '120', '--device', 'cuda')
    if ($Reference) { $a += @('--reference', $Reference) }
    if (Test-Path "$runDir/checkpoint_last.pt") { $a += '--resume' }
    Write-Output "[rescue] train invocation $i start $(Get-Date -Format o)"
    & $py @a | Out-Host
    Write-Output "[rescue] train invocation $i exit $LASTEXITCODE at $(Get-Date -Format o)"
    if ($LASTEXITCODE -eq 0) { $trained = $true; break }
    Start-Sleep -Seconds 30
  }
  if ($trained) {
    $code = 0
    foreach ($spec in @(@('late', 'full'), @('all', 'reduced'))) {
      $ok = $false
      foreach ($i in 1..3) {
        Wait-Free
        & $py -m research_2026_12.w8.eval_w8 --run_dir $runDir --snapshots $spec[0] --protocol $spec[1] --device cuda | Out-Host
        Write-Output "[rescue] eval $($spec[1]) try $i exit $LASTEXITCODE at $(Get-Date -Format o)"
        if ($LASTEXITCODE -eq 0) { $ok = $true; break }
      }
      if (-not $ok) { $code = 3 }
    }
  }
} finally {
  Remove-Item $req -ErrorAction SilentlyContinue
}
Write-Output "[rescue] finished with $code at $(Get-Date -Format o)"
exit $code
