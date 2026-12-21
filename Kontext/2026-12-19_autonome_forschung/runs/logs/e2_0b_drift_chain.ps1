Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# E2.0b (#27) R* drift check: 8 restarts x 6000 Adam iterations on the 5 VAL stability shapes x
# seeds 0-2, paired against the frozen 16 x 3000 reference e2_0_ref3000_val. One GPU job at a
# time: waits for the CONF25 chain (e2_7_conf_chain.log.exitcode) and for any other research
# runner process to end before it starts. Resumable (--resume when the manifest exists).
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$gate = "$k/runs/logs/e2_7_conf_chain.log.exitcode"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_missions|w8[\\/]train'
Write-Output "[drift] waiting for $gate since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds 120 }
Write-Output "[drift] gate exit code: $(Get-Content $gate) at $(Get-Date -Format o)"
do {
  $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
            Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'e2_0b_drift' })
  if ($busy.Count -gt 0) { Write-Output "[drift] GPU runner busy ($($busy.Count)), waiting"; Start-Sleep -Seconds 300 }
} while ($busy.Count -gt 0)
$id = 'e2_0b_drift6000_val'
foreach ($i in 1..3) {
  $a = @('thesis_architecture/research_2026_12/reference_drift.py', '--exp_id', $id,
         '--iterations', '6000', '--restarts', '8',
         '--shapes', 'A,digit_5,rand_ana_poly_10,rand_ana_poly_complex_30,rand_gmm_complex_30',
         '--seeds', '0,1,2', '--compare_to', 'e2_0_ref3000_val', '--device', 'cuda', '--max_minutes', '180')
  if (Test-Path "$k/runs/$id/manifest.json") { $a += '--resume' }
  Write-Output "[drift] invocation $i start $(Get-Date -Format o)"
  & $py @a
  $code = $LASTEXITCODE
  Write-Output "[drift] invocation $i exit $code at $(Get-Date -Format o)"
  if ($code -ne 0) { exit $code }
  if (Test-Path "$k/runs/$id/drift_summary.csv") { exit 0 }
}
Write-Output '[drift] incomplete after 3 invocations'; exit 4
