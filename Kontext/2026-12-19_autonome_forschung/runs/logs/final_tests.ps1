# Joint test run for the final report (criterion 4): one CPU process per test file to keep memory low.
# Files already listed with exit=0 in the summary are skipped, so the run can be resumed.
param([string]$Summary = 'Kontext/2026-12-19_autonome_forschung/runs/logs/final_tests_summary.txt')
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$tmp = Join-Path $env:TEMP "final_tests_$PID"
New-Item -ItemType Directory -Force $tmp | Out-Null
$failed = 0
foreach ($f in Get-ChildItem 'thesis_architecture/research_2026_12/tests' -Filter 'test_*.py') {
    if ((Test-Path $Summary) -and (Select-String -Path $Summary -SimpleMatch "$($f.Name) exit=0" -Quiet)) { continue }
    $out = & .venv/Scripts/python.exe -m pytest -q --no-header -p no:cacheprovider --basetemp "$tmp\bt" $f.FullName
    $code = $LASTEXITCODE
    "$($f.Name) exit=$code $($out | Select-Object -Last 1)" | Out-File $Summary -Append -Encoding utf8
    if ($code -ne 0) { $failed++; $out | Select-Object -Last 60 | Write-Output }
}
"run finished $(Get-Date -Format s), failed files in this run: $failed" | Out-File $Summary -Append -Encoding utf8
exit [int]($failed -gt 0)
