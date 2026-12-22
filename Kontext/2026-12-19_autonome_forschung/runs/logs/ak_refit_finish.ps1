# Finishes the AK refit control (#95): waits for the first run (time budget 570 min, too short for
# 45 missions at about 13.5 min each), resumes the missing missions and writes the summary.
# CPU only, same command as ak_refit_a.log; ak_refit_control.py must not be edited meanwhile (fingerprint).
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
$py = '.venv/Scripts/python.exe'
$script = 'thesis_architecture/research_2026_12/ak_refit_control.py'
$logs = 'Kontext/2026-12-19_autonome_forschung/runs/logs'
$gate = "$logs/ak_refit_a.log.exitcode"

Write-Output "[ak_finish] waiting for $gate since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) {
  # A failed query must not look like a finished process: keep waiting.
  try {
    $alive = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
               Where-Object { $_.CommandLine -match 'ak_refit_control\.py run' })
  } catch { Start-Sleep -Seconds 60; continue }
  if ($alive.Count -eq 0) {
    Start-Sleep -Seconds 60   # the exit code file is written shortly after the process ends
    if (-not (Test-Path $gate)) { Write-Output '[ak_finish] first run ended without exit code'; break }
  }
  Start-Sleep -Seconds 60
}
if (Test-Path $gate) { Write-Output "[ak_finish] first run exit code: $(Get-Content $gate)" }

$code = -999
foreach ($i in 1..3) {
  Write-Output "[ak_finish] resume try $i start $(Get-Date -Format o)"
  & $py $script run --out ak_refit_control --threads 2 --max_minutes 240 --resume | Out-Host
  $code = $LASTEXITCODE
  Write-Output "[ak_finish] resume try $i exit $code at $(Get-Date -Format o)"
  if ($code -eq 0) { break }
}
if ($code -ne 0) { exit 3 }
& $py $script summarize --out ak_refit_control | Out-Host
$code = $LASTEXITCODE
Write-Output "[ak_finish] summarize exit $code at $(Get-Date -Format o)"
if ($code -ne 0) { exit 4 }
exit 0
