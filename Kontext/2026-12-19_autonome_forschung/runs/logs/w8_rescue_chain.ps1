param([ValidatePattern('^(BB[0-8]|CE[1-5]|GF[1-5]|TR[12]|TR3b)$')][string]$Candidate = 'BB7',
      [string]$Reference = '', [switch]$DryRun)
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning\thesis_architecture'
# Registered W8 rescue run (06_w8_plan.md section 8, decisions.md 20.12.2026 item 7 and 22.12.2026 #36):
# one screening run with lr 3e-5, then the same VAL evaluation as the screening.
# After the original BB7 rescue, remaining rescues must respect the queued E2.1-T and E1.6 chains.
# Exit codes: 0 done, 2 training incomplete, 3 evaluation failed, 4 invalid reference, 5 disk guard.
$py = '../.venv/Scripts/python.exe'
$k = '../Kontext/2026-12-19_autonome_forschung'
$queue = "$k/runs/logs/gpu_queue"
$req = "$queue/w8_rescue.request"
$runDir = "$k/runs/w8_rescue/$Candidate-s42-lr3e-5"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind|run_w6|as_reference|w8_frozen_panel|w8_rescue|eval_w8|w8[\\/.]train'
if ($Candidate -like 'BB*') {
  if ($Reference) { Write-Output '[rescue] a backbone takes no reference'; exit 4 }
} else {
  if ($Reference -cnotmatch '^BB[0-8]$') { Write-Output '[rescue] missing reference'; exit 4 }
  if (-not $DryRun) {
    $frozen = Get-Content "$k/w8/axis_reference.json" -Raw | ConvertFrom-Json
    if ($frozen.frozen -ne $true -or $frozen.reference -cne $Reference) { exit 4 }
  }
}

function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
              Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 60 }
    elseif (++$free -lt 2) { Start-Sleep -Seconds 60 }
  }
  if ([System.IO.DriveInfo]::new('C').AvailableFreeSpace -lt 20GB) { exit 5 }
}

$a = @('-m', 'research_2026_12.w8_rescue', '--candidate', $Candidate, '--seed', '42', '--max_updates', '13320',
       '--max_minutes', '120', '--device', 'cuda')
if ($Reference) { $a += @('--reference', $Reference) }
$evals = @(@('late', 'full'), @('all', 'reduced'))
if ($DryRun) {
  Write-Output "[rescue] python $($a -join ' ')"
  foreach ($spec in $evals) {
    Write-Output "[rescue] python -m research_2026_12.w8.eval_w8 --run_dir $runDir --snapshots $($spec[0]) --protocol $($spec[1]) --device cuda"
  }
  exit 0
}
while (-not (Test-Path "$k/runs/logs/e1_6_conf_chain.log.exitcode")) { Start-Sleep -Seconds 120 }
New-Item -ItemType Directory -Force $queue | Out-Null
# Match the other queued chains. Never overwrite another invocation's request.
while ($true) {
  while (@(Get-ChildItem $queue -Filter '*.request').Count -gt 0) { Start-Sleep -Seconds 120 }
  New-Item -ItemType File -Path $req -Value "w8 rescue $Candidate $(Get-Date -Format o)" | Out-Null
  Start-Sleep -Seconds 10
  $n = try { @(Get-ChildItem $queue -Filter '*.request').Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -LiteralPath $req
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
$code = 2
try {
  $trained = $false
  foreach ($i in 1..12) {
    Wait-Free
    $trainArgs = $a
    if (Test-Path "$runDir/checkpoint_last.pt") { $trainArgs += '--resume' }
    Write-Output "[rescue] train invocation $i start $(Get-Date -Format o)"
    & $py @trainArgs | Out-Host
    Write-Output "[rescue] train invocation $i exit $LASTEXITCODE at $(Get-Date -Format o)"
    if ($LASTEXITCODE -eq 0) { $trained = Test-Path "$runDir/snapshots/u013320.pt"; break }
    if ($LASTEXITCODE -eq 1) { break }
    Start-Sleep -Seconds 30
  }
  if ($trained) {
    $code = 0
    foreach ($spec in $evals) {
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
  Remove-Item -LiteralPath $req -ErrorAction SilentlyContinue
}
Write-Output "[rescue] finished with $code at $(Get-Date -Format o)"
exit $code
