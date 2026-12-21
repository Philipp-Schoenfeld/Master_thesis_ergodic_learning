Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# CONF25 confirmation for E2.7 (#25) and E2.5 (RQ2), one GPU job at a time, every step resumable.
# Gate: e2_7/reproduction.json (seed-0 replication, 0 differences on 75 pairs, 21.12. 08:40).
#  (1) best-known reference R* on CONF25: 16 restarts x 3000 Adam iterations, 25 shapes x 3 starts
#      (same protocol as e2_0_ref3000_val; VAL stability check already done, so no 8x1000 run)
#  (2) curves on CONF25 (E2.5 + E2.7 100-step endpoint): 4 networks + ray + tsp_fill, pools 1/16,
#      Adam/TSVEC/Sun, budgets 0..1000
#  (3) measured end-to-end time on all 75 pairs for the frozen E2.7 arms only (val_freeze.json),
#      split by solver group (adam+tsvec, sun) to avoid timing arms nobody analyses; same budgets
#      0/25/100/500 and 3 repeats as E2.2T; the two timing.csv files are concatenated (header check)
#  (4) frozen confirmation (analyze_e27 --frozen) and exploratory CONF25 diagnostics
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$r = 'thesis_architecture/research_2026_12'
$shapes = 'conf_U0411,conf_U0414,conf_U0416,conf_U0418,conf_U0424,conf_U0426,conf_U0428,conf_U042F,conf_ana_poly_900006,conf_ana_poly_900007,conf_ana_poly_900008,conf_ana_poly_complex_900009,conf_ana_poly_complex_900010,conf_ana_poly_complex_900011,conf_ana_poly_complex_900012,conf_gmm_900000,conf_gmm_900001,conf_gmm_complex_900002,conf_gmm_complex_900003,conf_gmm_complex_900004,conf_gmm_complex_900005,conf_organic_900013,conf_organic_900014,conf_organic_900015,conf_organic_900016'
$freeze = "$k/e2_7/val_freeze.json"
$j = Get-Content $freeze -Raw | ConvertFrom-Json

function Invoke-Resumable($script, $id, $extra) {
  foreach ($i in 1..3) {
    $a = @("$r/$script", '--exp_id', $id, '--shape_set', 'CONF25', '--device', 'cuda',
           '--max_minutes', '600') + $extra
    if (Test-Path "$k/runs/$id/manifest.json") { $a += '--resume' }
    Write-Output "[chain] $id invocation $i start $(Get-Date -Format o)"
    & $py @a
    $code = $LASTEXITCODE
    Write-Output "[chain] $id invocation $i exit $code at $(Get-Date -Format o)"
    if ($code -ne 0) { exit $code }
    $st = Get-Content "$k/runs/$id/status.json" -Raw | ConvertFrom-Json
    if ($st.complete_cells -ge $st.total_cells) { return }
  }
  Write-Output "[chain] $id incomplete after 3 invocations"; exit 4
}

Invoke-Resumable 'build_reference.py' 'e2_0_ref3000_conf' @('--shapes', $shapes, '--seeds', '0,1,2', '--stability')
Invoke-Resumable 'run_prior_quality.py' 'e2_5_curves_conf' @('--seeds', '0,1,2', '--reference_id', 'e2_0_ref3000_conf',
  '--methods', 'old500,dit630,unet630,selfsup,ray,tsp_fill', '--pools', '1,16')

$groups = @{ 'e2_7_time_conf_at' = @('adam', 'tsvec'); 'e2_7_time_conf_sun' = @('sun') }
foreach ($id in @('e2_7_time_conf_at', 'e2_7_time_conf_sun')) {
  $m = @()
  foreach ($s in $groups[$id]) { $m += $j.choices.$s.baseline; $m += $j.choices.$s.network }
  $m = ($m | Sort-Object -Unique) -join ','
  Invoke-Resumable 'time_end_to_end.py' $id @('--shapes', $shapes, '--seeds', '0,1,2',
    '--reference_id', 'e2_0_ref3000_conf', '--methods', $m, '--pools', '16',
    '--solvers', ($groups[$id] -join ','), '--budgets', '0,25,100,500', '--repeats', '3')
}

$merged = "$k/e2_7/conf_timing_merged.csv"
if (-not (Test-Path $merged)) {
  & $py -c @"
import sys
paths, out = sys.argv[1:3], sys.argv[3]
lines = [open(p, encoding='utf-8').read().splitlines() for p in paths]
if len({l[0] for l in lines}) != 1:
    sys.exit('timing headers differ')
with open(out, 'x', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join([lines[0][0]] + [row for l in lines for row in l[1:] if row]) + '\n')
"@ "$k/runs/e2_7_time_conf_at/timing.csv" "$k/runs/e2_7_time_conf_sun/timing.csv" $merged
  if ($LASTEXITCODE -ne 0) { Write-Output '[chain] timing merge failed'; exit 5 }
}
$ref = "$k/runs/e2_0_ref3000_conf/best_known.csv"
if (-not (Test-Path "$k/e2_7/conf_confirm.json")) {
  & $py "$r/analyze_e27.py" $ref "$k/runs/e2_5_curves_conf/curves.csv" $merged "$k/e2_7/conf_confirm.json" --frozen $freeze
  Write-Output "[chain] confirm exit $LASTEXITCODE at $(Get-Date -Format o)"
}
if (-not (Test-Path "$k/e2_7/conf_diag_summary.json")) {
  & $py "$r/analyze_e27.py" diagnose $ref "$k/runs/e2_5_curves_conf/cells" "$k/e2_7/conf_diag" --shape_set CONF25
  Write-Output "[chain] diagnose CONF25 exit $LASTEXITCODE at $(Get-Date -Format o)"
}
exit 0
