Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning\thesis_architecture'
# W8.3a (#33) backbone screening BB0-BB8 (plan 06_w8_plan.md sections 2-4), one GPU job at a time.
# Gate: the R* drift check (e2_0b_drift_chain.log.exitcode), which itself waits for the CONF25 chain,
# plus no other research runner process.
# GPU yield protocol: before every invocation the chain pauses while any file
#   runs/logs/gpu_queue/*.request exists (another chain announces it needs the GPU; it deletes its
#   request file when done). Training invocations are capped at 120 min so the chain yields within ~2 h.
# Steps per candidate (order: BB2 first for the plan 4.1 reproducibility check, BB1 = most expensive last):
#  (1) GPU smoke with the real recipe: 50 updates, own run dir under runs/w8_gpusmoke (peak memory, s/update)
#  (2) screening training: seed 42, 13 320 updates, resumable; native crashes (Windows access violation,
#      seen on CPU in tests) are retried by resuming from the last checkpoint (<= 666 updates lost)
#  (3) evaluation on VAL: late snapshots with the full protocol (Q), all snapshots with the reduced one
# After BB2: Q vs P1-200 = 0.104; a deviation > 20 % stops the chain (exit 6) for diagnosis (plan 4.1).
$py = '../.venv/Scripts/python.exe'
$k = '../Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$gate = "$logs/e2_0b_drift_chain.log.exitcode"
$queue = "$logs/gpu_queue"
$pattern = 'run_prior_quality|time_end_to_end|build_reference|reference_drift|run_blind_missions|analyze_e1|eval_w8|w8[\\/.]train'
$order = @('BB2', 'BB3', 'BB0', 'BB4', 'BB6', 'BB7', 'BB8', 'BB5', 'BB1')
$status = "$k/w8/screen_status.jsonl"
New-Item -ItemType Directory -Force $queue | Out-Null

function Write-Status($obj) {
  $obj['time'] = (Get-Date -Format o)
  ($obj | ConvertTo-Json -Compress) | Add-Content -Encoding utf8 $status
}
function Wait-Gpu {
  do {
    $req = @(Get-ChildItem $queue -Filter '*.request' -ErrorAction SilentlyContinue)
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
              Where-Object { $_.CommandLine -match $pattern })
    if ($req.Count -gt 0 -or $busy.Count -gt 0) {
      Write-Output "[w8] yield: $($req.Count) request(s), $($busy.Count) runner(s) at $(Get-Date -Format o)"
      Start-Sleep -Seconds 300
    }
  } while ($req.Count -gt 0 -or $busy.Count -gt 0)
}
function Invoke-Py([string[]]$a) {
  & $py @a | Out-Host   # keep python stdout out of the function's return value
  $c = $LASTEXITCODE
  if ($null -eq $c) { $c = -999 }
  return $c
}

Write-Output "[w8] waiting for $gate since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds 120 }
Write-Output "[w8] gate exit code: $(Get-Content $gate) at $(Get-Date -Format o)"

foreach ($c in $order) {
  # (1) GPU smoke with the real recipe
  $smokeDir = "$k/runs/w8_gpusmoke/$c-gpusmoke50"
  if (-not (Test-Path "$smokeDir/summaries.jsonl")) {
    $ok = $false
    foreach ($i in 1..2) {
      Wait-Gpu
      $a = @('-m', 'research_2026_12.w8.train_w8', '--candidate', $c, '--seed', '42', '--max_updates', '50',
             '--out_root', "$k/runs/w8_gpusmoke", '--run_name', "$c-gpusmoke50", '--device', 'cuda', '--log_every', '1')
      if (Test-Path "$smokeDir/checkpoint_last.pt") { $a += '--resume' }
      Write-Output "[w8] $c gpu smoke try $i start $(Get-Date -Format o)"
      $code = Invoke-Py $a
      Write-Output "[w8] $c gpu smoke try $i exit $code at $(Get-Date -Format o)"
      if ($code -eq 0) { $ok = $true; break }
    }
    if (-not $ok) { Write-Status @{candidate = $c; stage = 'gpu_smoke'; result = 'failed'}; continue }
  }
  Write-Status @{candidate = $c; stage = 'gpu_smoke'; result = 'ok'}

  # (2) screening training
  $runDir = "$k/runs/w8/$c-s42"
  $done = $false
  foreach ($i in 1..12) {
    Wait-Gpu
    $a = @('-m', 'research_2026_12.w8.train_w8', '--candidate', $c, '--seed', '42', '--max_updates', '13320',
           '--max_minutes', '120', '--device', 'cuda')
    if (Test-Path "$runDir/checkpoint_last.pt") { $a += '--resume' }
    Write-Output "[w8] $c train invocation $i start $(Get-Date -Format o)"
    $code = Invoke-Py $a
    Write-Output "[w8] $c train invocation $i exit $code at $(Get-Date -Format o)"
    if ($code -eq 0) { $done = $true; break }
    if ($code -ne 75 -and $code -ne 130) { Start-Sleep -Seconds 30 }   # crash: resume from checkpoint
  }
  if (-not $done) { Write-Status @{candidate = $c; stage = 'train'; result = 'failed'}; continue }
  Write-Status @{candidate = $c; stage = 'train'; result = 'ok'}

  # (3) evaluation on VAL (resumable: finished rows are skipped, snapshot hashes are checked)
  foreach ($spec in @(@('late', 'full'), @('all', 'reduced'))) {
    $ok = $false
    foreach ($i in 1..3) {
      Wait-Gpu
      Write-Output "[w8] $c eval $($spec[1]) try $i start $(Get-Date -Format o)"
      $code = Invoke-Py @('-m', 'research_2026_12.w8.eval_w8', '--run_dir', $runDir, '--snapshots', $spec[0],
                          '--protocol', $spec[1], '--device', 'cuda')
      Write-Output "[w8] $c eval $($spec[1]) try $i exit $code at $(Get-Date -Format o)"
      if ($code -eq 0) { $ok = $true; break }
    }
    Write-Status @{candidate = $c; stage = "eval_$($spec[1])"; result = $(if ($ok) { 'ok' } else { 'failed' })}
  }

  # plan 4.1 reproducibility check on BB2
  if ($c -eq 'BB2') {
    $rows = "$runDir/eval/VAL_full_raw/rows.csv"
    $qv = 0.0
    try { $q = & $py -m research_2026_12.w8.eval_w8 summarize $rows | ConvertFrom-Json; $qv = [double]$q.q_e_arc_it200.q } catch {}
    $dev = [math]::Abs($qv / 0.104 - 1)
    Write-Status @{candidate = 'BB2'; stage = 'repro_check'; q = $qv; deviation = $dev}
    Write-Output "[w8] BB2 Q = $qv, deviation from P1-200 0.104 = $dev"
    if ($dev -gt 0.20) { Write-Output '[w8] BB2 deviates > 20 % from P1-200: stop for diagnosis (plan 4.1)'; exit 6 }
  }
}
Write-Output "[w8] backbone screening chain finished at $(Get-Date -Format o)"
exit 0
