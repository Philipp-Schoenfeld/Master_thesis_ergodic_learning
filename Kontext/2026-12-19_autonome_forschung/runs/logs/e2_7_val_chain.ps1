Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# E2.7 VAL steps of #25 (handoff of session #42, steps 1-3), chained behind E2.2T so the GPU
# does not idle. One GPU job at a time. CONF25 (step 4) is NOT started here: it is gated on the
# Codex implementation review #42.
#  (1) freeze the VAL choices (baseline/network per solver, deadline) from E2.1 + E2.2T
#  (2) exploratory per-cell diagnostics of E2.1
#  (3) fixed-start init sensitivity on VAL: start + reference from seed 0, planner/solver seeds
#      0,1,2, pool 16, methods = union of the frozen baseline+network over all solvers
#      (seed 0 doubles as a reproducibility check against E2.1), then its diagnostics.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$wait = "$k/runs/logs/e2_2t_chain.log.exitcode"
while (-not (Test-Path $wait)) { Start-Sleep -Seconds 60 }
foreach ($f in @("$k/runs/logs/e2_1_chain.log.exitcode", $wait)) {
  $c = (Get-Content $f -Raw).Trim()
  Write-Output "[chain] $f -> $c"
  if ($c -ne '0') { Write-Output '[chain] upstream chain failed; stopping'; exit 2 }
}
New-Item -ItemType Directory -Force "$k/e2_7" | Out-Null
$ref = "$k/runs/e2_0_ref3000_val/best_known.csv"
$freeze = "$k/e2_7/val_freeze.json"
if (-not (Test-Path $freeze)) {
  & $py thesis_architecture/research_2026_12/analyze_e27.py $ref "$k/runs/e2_1_curves_val/curves.csv" "$k/runs/e2_2t_time_val/timing.csv" $freeze
  if ($LASTEXITCODE -ne 0) { Write-Output "[chain] freeze failed ($LASTEXITCODE)"; exit 3 }
}
Write-Output "[chain] freeze done at $(Get-Date)"
if (-not (Test-Path "$k/e2_7/val_diag_summary.json")) {
  & $py thesis_architecture/research_2026_12/analyze_e27.py diagnose $ref "$k/runs/e2_1_curves_val/cells" "$k/e2_7/val_diag" --shape_set VAL
  if ($LASTEXITCODE -ne 0) { Write-Output "[chain] diagnose E2.1 failed ($LASTEXITCODE)" }
}
$j = Get-Content $freeze -Raw | ConvertFrom-Json
$methods = @()
foreach ($s in @('adam', 'tsvec', 'sun')) { $methods += $j.choices.$s.baseline; $methods += $j.choices.$s.network }
$methods = ($methods | Sort-Object -Unique) -join ','
Write-Output "[chain] fixed-start methods: $methods at $(Get-Date)"
$run = "$k/runs/e2_7_fixed_val"
$base = @('thesis_architecture/research_2026_12/run_prior_quality.py', '--exp_id', 'e2_7_fixed_val',
          '--shape_set', 'VAL', '--seeds', '0,1,2', '--fixed_start_seed', '0', '--device', 'cuda',
          '--reference_id', 'e2_0_ref3000_val', '--methods', $methods, '--pools', '16')
foreach ($i in 1..2) {
  $a = $base + @('--max_minutes', '600')
  if (Test-Path "$run/manifest.json") { $a += '--resume' }
  & $py @a
  $code = $LASTEXITCODE
  Write-Output "[chain] E2.7 fixed-start invocation $i exit $code at $(Get-Date)"
  if ($code -ne 0) { exit $code }
  $st = Get-Content "$run/status.json" -Raw | ConvertFrom-Json
  if ($st.complete_cells -ge $st.total_cells) { break }
}
if (-not (Test-Path "$k/e2_7/val_fixed_diag_summary.json")) {
  & $py thesis_architecture/research_2026_12/analyze_e27.py diagnose $ref "$run/cells" "$k/e2_7/val_fixed_diag" --shape_set VAL
  Write-Output "[chain] diagnose fixed-start exit $LASTEXITCODE at $(Get-Date)"
}
exit 0
