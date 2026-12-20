Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# CPU-only E1.1 analysis (analyze_e1 horizon replay + analyze_e1_stats), chained behind E1.1.
# Runs while E2.1 occupies the GPU (E2.1 timings are not a primary endpoint). It must NOT overlap
# the timing-critical E2.2T: work is cut into 10-minute slices, and no slice starts while E2.2T may
# run (e2_1 chain finished, e2_2t chain not yet finished). Every slice window is appended to
# e1_1_analysis_windows.jsonl so overlaps can be audited. Measured cost (2026-12-20 16:55,
# 1 thread): AK 21 s/mission, RBF 6 s/mission; AK and RBF run as two processes with 2 threads.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$win = "$logs/e1_1_analysis_windows.jsonl"
while (-not (Test-Path "$logs/e1_1_chain.log.exitcode")) { Start-Sleep -Seconds 60 }
$c = (Get-Content "$logs/e1_1_chain.log.exitcode" -Raw).Trim()
Write-Output "[analysis] E1.1 exit code $c at $(Get-Date)"
if ($c -ne '0') { Write-Output '[analysis] E1.1 failed; stopping'; exit 2 }

function Test-TimingBusy {
  (Test-Path "$logs/e2_1_chain.log.exitcode") -and -not (Test-Path "$logs/e2_2t_chain.log.exitcode")
}

$done = @{ ak = $false; rbf = $false }
while (-not ($done.ak -and $done.rbf)) {
  if (Test-TimingBusy) { Start-Sleep -Seconds 120; continue }
  $t0 = Get-Date
  $procs = @{}
  foreach ($kern in @('ak', 'rbf')) {
    if ($done[$kern]) { continue }
    # Stagger by 60 s: both processes rewrite <run>/analysis/*.csv when they stop, so their
    # end-of-slice writes must not collide (AK stops within ~25 s of its budget, RBF within ~6 s).
    if ($procs.Count -gt 0) { Start-Sleep -Seconds 60 }
    $out = "$logs/e1_1_analysis_$kern.out"
    $procs[$kern] = Start-Process -FilePath $py -NoNewWindow -PassThru -RedirectStandardOutput $out `
      -RedirectStandardError "$logs/e1_1_analysis_$kern.err" -ArgumentList @(
        'thesis_architecture/research_2026_12/analyze_e1.py', '--run', 'e1_1_main_val',
        '--href', 'e1_0_href_val', '--threads', '2', '--kernels', $kern, '--max_minutes', '10')
    # Cache the process handle; without it ExitCode stays $null after WaitForExit (PS 5.1),
    # which made the first run (2026-12-20 20:07) abort with exit 3 after a successful slice.
    $null = $procs[$kern].Handle
  }
  foreach ($kern in @($procs.Keys)) {
    $procs[$kern].WaitForExit()
    $txt = Get-Content "$logs/e1_1_analysis_$kern.out" -Raw
    Add-Content "$logs/e1_1_analysis.log" "[$kern] $(Get-Date -Format s) exit $($procs[$kern].ExitCode): $txt"
    if ($procs[$kern].ExitCode -ne 0) { Write-Output "[analysis] analyze_e1 $kern failed"; exit 3 }
    if ($txt -notmatch 'time budget reached') { $done[$kern] = $true }
  }
  $rec = @{ window_start = $t0.ToString('s'); window_end = (Get-Date).ToString('s');
            what = 'analyze_e1 E1.1 slice (2 processes x 2 threads)' } | ConvertTo-Json -Compress
  Add-Content $win $rec
}
# Final pass: all missions from cache, writes the combined CSVs (fast).
& $py thesis_architecture/research_2026_12/analyze_e1.py --run e1_1_main_val --href e1_0_href_val --threads 2
if ($LASTEXITCODE -ne 0) { exit 4 }
while (Test-TimingBusy) { Start-Sleep -Seconds 120 }
& $py thesis_architecture/research_2026_12/analyze_e1_stats.py --run e1_1_main_val
Write-Output "[analysis] stats exit $LASTEXITCODE at $(Get-Date)"
exit $LASTEXITCODE
