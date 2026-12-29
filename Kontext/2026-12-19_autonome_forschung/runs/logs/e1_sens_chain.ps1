param(
  [Parameter(Mandatory = $true)]
  [ValidateSet('e17', 's1', 's2', 's3', 's4', 's6', 's7', 's8')]
  [string]$Stage,
  [switch]$DryRun
)
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# Staged GPU chain for E1.7 (126-shape stress OOD) and RQ1 one-factor sensitivities S1-S4, S6-S8
# (plan 02 section 1 & [U-1], pre-registered in decisions.md 24.12.2026).
# DO NOT START before a non-author implementation review approves run_blind_sensitivities.py,
# analyze_e1_sensitivities.py and this chain script. -DryRun prints all commands without running.
# Follows the reviewed gpu_queue exclusive-request protocol of e1_4_5_chain.ps1.
# Exit codes: 0 done, 2 prerequisite or H_ref failed, 3 missions incomplete, 4 analysis failed, 5 disk < 20 GiB.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/e1_sens_$Stage.request"
$gate = "$logs/gpu_sequence.log.exitcode"
$pattern = 'run_w6|run_prior_quality|time_end_to_end|time_e26_steps_clean|run_particle_sensitivity|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|w8_confirm|eval_w8|w8_rescue|w8[\\/.]train'
$code = 'thesis_architecture/research_2026_12'
$wrap = "$code/run_blind_sensitivities.py"
$an = "$code/analyze_e1_sensitivities.py"
# 28.12.2026 (#163): the PyTorch cache filled the 8 GiB card and counted as commit memory (10.5 GiB per process).
# With a 3 GiB limit the process peaked at 6.45 GiB and 16 missions stayed bit-identical (reviews/s1_w8_memory_review_r1.md).
$cap = "$code/gpu_memory_cap.py"
# 29.12.2026 (#143): S1 needs at most 1.38 GiB of tensors; with 2 GiB the peak was 5.71 GiB and 6 missions stayed bit-identical.
# 29.12.2026 (#144): one OpenBLAS thread saves 0.7 GiB of thread buffers. With a 1.6 GiB limit, 16 missions with 16
# candidates and one dense reference stayed bit-identical (decisions.md 29.12.2026). N = 64 (stage s3) needs 2 GiB.
$gpuCapGib = if ($Stage -eq 's3') { 2 } else { 1.6 }
$minCommitGb = if ($Stage -eq 's3') { 6.5 } else { 5.0 }

$m8 = 'M1c,dit630@0,old500@0'
$m6_pool = 'dit630@0,old500@0,dit630+A25,old500+A25,unet630+A25,lin+A100'
$m5_net = 'dit630@0,old500@0,dit630+A25,old500+A25,unet630+A25'

# Build job list: each entry = @{id; kind; expected; args; href}
$jobs = @()
$post = @()

if ($Stage -eq 'e17') {
  $jobs += @{
    id = 'e1_0_href_stress'; kind = 'href'; expected = 1512; href = ''
    args = @($wrap, 'href', '--exp_id', 'e1_0_href_stress', '--shape_set', 'stress',
             '--kernels', 'rbf,ak', '--seeds', '0,1,2', '--max_minutes', '240')
  }
  $jobs += @{
    id = 'e1_7_stress'; kind = 'missions'; expected = 2016; href = 'e1_0_href_stress'
    args = @($wrap, 'missions', '--exp_id', 'e1_7_stress', '--shape_set', 'stress',
             '--kernels', 'rbf,ak', '--seeds', '0', '--methods', $m8, '--max_minutes', '960')
  }
  $post += , @($an, 'e17', '--run', 'e1_7_stress', '--out', "$k/e1_sens/e17_stress")
}
elseif ($Stage -eq 's1') {
  $specs = @()
  foreach ($cfg in @(
    @{tag = 'L30'; L = '3.0'; nom = '20'; maxr = '34'; mins = '960'},
    @{tag = 'L40'; L = '4.0'; nom = '15'; maxr = '25'; mins = '780'},
    @{tag = 'L61'; L = '6.1'; nom = '10'; maxr = '18'; mins = '600'}
  )) {
    $id = "e1_s1_$($cfg.tag)_val"
    $jobs += @{
      id = $id; kind = 'missions'; expected = 1200; href = 'e1_0_href_val'
      args = @($wrap, 'missions', '--exp_id', $id, '--shape_set', 'VAL', '--kernels', 'rbf,ak',
               '--seeds', '0,1,2', '--methods', $m8, '--seg_budget', $cfg.L,
               '--nominal_rounds', $cfg.nom, '--max_rounds', $cfg.maxr, '--max_minutes', $cfg.mins)
    }
    $specs += @('--spec', "S1:L=$($cfg.L):$id")
  }
  $post += , (@($an, 'sens', '--base', 'e1_1_main_val') + $specs + @('--out', "$k/e1_sens/s1_budget"))
}
elseif ($Stage -eq 's2') {
  $specs = @()
  foreach ($cfg in @(
    @{tag = 'ls004'; ls = '0.04'},
    @{tag = 'ls016'; ls = '0.16'}
  )) {
    $hid = "e1_0_href_val_$($cfg.tag)"
    $id = "e1_s2_$($cfg.tag)_val"
    $jobs += @{
      id = $hid; kind = 'href'; expected = 150; href = ''
      args = @($wrap, 'href', '--exp_id', $hid, '--shape_set', 'VAL', '--kernels', 'rbf',
               '--seeds', '0,1,2', '--lengthscale', $cfg.ls, '--max_minutes', '60')
    }
    $jobs += @{
      id = $id; kind = 'missions'; expected = 600; href = $hid
      args = @($wrap, 'missions', '--exp_id', $id, '--shape_set', 'VAL', '--kernels', 'rbf',
               '--seeds', '0,1,2', '--methods', $m8, '--lengthscale', $cfg.ls, '--max_minutes', '180')
    }
    $specs += @('--spec', "S2:ls=$($cfg.ls):$id")
  }
  $post += , (@($an, 'sens', '--base', 'e1_1_main_val') + $specs + @('--out', "$k/e1_sens/s2_lengthscale"))
}
elseif ($Stage -eq 's3') {
  $specs = @()
  foreach ($n in '4', '64') {
    $id = "e1_s3_n${n}_val"
    $jobs += @{
      id = $id; kind = 'missions'; expected = 900; href = 'e1_0_href_val'
      args = @($wrap, 'missions', '--exp_id', $id, '--shape_set', 'VAL', '--kernels', 'rbf,ak',
               '--seeds', '0,1,2', '--methods', $m6_pool, '--n_init', $n, '--max_minutes', '720')
    }
    $specs += @('--spec', "S3:N=${n}:$id")
  }
  $post += , (@($an, 'sens', '--base', 'e1_1_main_val') + $specs + @('--pair_invariant_from_base', '--out', "$k/e1_sens/s3_pool"))
}
elseif ($Stage -eq 's4') {
  $specs = @()
  foreach ($st in '4', '32') {
    $id = "e1_s4_st${st}_val"
    $jobs += @{
      id = $id; kind = 'missions'; expected = 750; href = 'e1_0_href_val'
      args = @($wrap, 'missions', '--exp_id', $id, '--shape_set', 'VAL', '--kernels', 'rbf,ak',
               '--seeds', '0,1,2', '--methods', $m5_net, '--cfm_steps', $st, '--max_minutes', '600')
    }
    $specs += @('--spec', "S4:steps=${st}:$id")
  }
  $post += , (@($an, 'sens', '--base', 'e1_1_main_val') + $specs + @('--pair_invariant_from_base', '--out', "$k/e1_sens/s4_steps"))
}
elseif ($Stage -eq 's6') {
  $id = 'e1_s6_truthstart_val'
  $jobs += @{
    id = $id; kind = 'missions'; expected = 1200; href = 'e1_0_href_val'
    args = @($wrap, 'missions', '--exp_id', $id, '--shape_set', 'VAL', '--kernels', 'rbf,ak',
             '--seeds', '0,1,2', '--methods', $m8, '--start_mode', 'truth', '--max_minutes', '720')
  }
  $post += , @($an, 'sens', '--base', 'e1_1_main_val', '--spec', "S6:start=truth:$id", '--out', "$k/e1_sens/s6_start")
}
elseif ($Stage -eq 's7') {
  $specs = @()
  foreach ($cfg in @(
    @{tag = 'sig0025'; sig = '0.025'},
    @{tag = 'sig010'; sig = '0.10'}
  )) {
    $id = "e1_s7_$($cfg.tag)_val"
    $jobs += @{
      id = $id; kind = 'missions'; expected = 1200; href = 'e1_0_href_val'
      args = @($wrap, 'missions', '--exp_id', $id, '--shape_set', 'VAL', '--kernels', 'rbf,ak',
               '--seeds', '0,1,2', '--methods', $m8, '--noise', $cfg.sig, '--gp_noise', '0.05',
               '--max_minutes', '720')
    }
    $specs += @('--spec', "S7:noise=$($cfg.sig):$id")
  }
  $post += , (@($an, 'sens', '--base', 'e1_1_main_val') + $specs + @('--out', "$k/e1_sens/s7_noise"))
}
elseif ($Stage -eq 's8') {
  $id = 'e1_s8_kappa1_val'
  $jobs += @{
    id = $id; kind = 'missions'; expected = 900; href = 'e1_0_href_val'
    args = @($wrap, 'missions', '--exp_id', $id, '--shape_set', 'VAL', '--kernels', 'rbf,ak',
             '--seeds', '0,1,2', '--methods', $m6_pool, '--kappa0', '1.0', '--kappa1', '1.0',
             '--max_minutes', '600')
  }
  $post += , @($an, 'sens', '--base', 'e1_1_main_val', '--spec', "S8:kappa=1.0:$id",
               '--pair_invariant_from_base', '--out', "$k/e1_sens/s8_kappa")
}

if ($DryRun) {
  Write-Output "=== Stage $Stage (DryRun) ==="
  foreach ($j in $jobs) {
    Write-Output ("GPU [{0}] {1}: {2} {3}" -f $j.kind, $j.id, $py, ($j.args -join ' '))
    if ($j.kind -eq 'missions') {
      $kflag = if ($Stage -eq 's2') { 'rbf' } else { 'rbf,ak' }
      Write-Output ("CPU [analyze] {0}: {1} {2} analyze --run {0} --href {3} --kernels {4} --threads 2" -f $j.id, $py, $wrap, $j.href, $kflag)
    }
  }
  foreach ($p in $post) {
    Write-Output ("CPU [summary] {0} {1}" -f $py, ($p -join ' '))
  }
  exit 0
}

function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    # 28.12.2026: S1 failed on exhausted commit memory (RAM + page file) next to a CPU analysis.
    $commit = (Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreeVirtualMemory / 1MB   # KB -> GiB
    if ($commit -lt $minCommitGb) {
      Write-Host ("[e1_sens $Stage] only {0:N1} GiB commit memory free, waiting {1}" -f $commit, (Get-Date -Format o))
      $free = 0; Start-Sleep -Seconds 120; continue
    }
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
              Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 }
    elseif (++$free -lt 2) { Start-Sleep -Seconds 60 }
  }
}

function Invoke-Job($j) {
  $id = $j.id; $kind = $j.kind; $expected = $j.expected
  foreach ($i in 1..6) {
    $freeGb = [IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
    if ($freeGb -lt 20) { Write-Output "[e1_sens $Stage] only $([math]::Round($freeGb, 2)) GiB free"; exit 5 }
    Wait-Free
    $args1 = @($j.args) + @('--device', 'cuda')
    if (Test-Path "$k/runs/$id/manifest.json") { $args1 += '--resume' }
    Write-Host "[e1_sens $Stage] $id invocation $i start $(Get-Date -Format o)"
    $gib = if ($i -ge 3) { 2 } else { $gpuCapGib }   # last attempt with the earlier limit, in case 1.6 GiB is too small
    $env:OPENBLAS_NUM_THREADS = '1'   # GPU jobs only, the CPU analysis below keeps its default
    & $py $cap --gib $gib @args1 | Out-Host
    $code = $LASTEXITCODE
    Remove-Item Env:OPENBLAS_NUM_THREADS
    Write-Host "[e1_sens $Stage] $id invocation $i exit $code at $(Get-Date -Format o)"
    if ($code -ne 0) {
      if ($i -ge 3) { return $false }
      Start-Sleep -Seconds 300; continue   # retry with --resume: finished missions are kept
    }
    $st = "$k/runs/$id/status.json"
    if (-not (Test-Path $st)) { return $false }
    $status = Get-Content $st -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
    if ($status.complete) {
      if ($kind -eq 'href') {
        # Spread exceptions (decisions.md 28.12.2026 05:55): up to 5 % of the targets may miss the seed-spread
        # criterion; h_ref.json stays unchanged and the report names them with a leave-out sensitivity.
        $bad = $status.n_targets - $status.n_spread_ok
        if ($bad -gt 0) { Write-Host "[e1_sens $Stage] $id spread exceptions: $bad of $($status.n_targets) targets" }
        return ($status.complete_cells -eq $expected -and $status.all_below_prior -and
                $status.n_targets -eq ($expected / 6) -and $bad -ge 0 -and
                $bad -le [math]::Floor(0.05 * $status.n_targets) -and
                (Test-Path "$k/runs/$id/h_ref.json" -PathType Leaf))
      }
      return ($status.total -eq $expected -and ($status.new + $status.skipped_existing) -eq $expected)
    }
    if ($kind -eq 'href') {
      if ($status.total -ne $expected -or $status.complete_cells -ge $expected) { return $false }
    } elseif (-not $status.budget_hit) { return $false }
  }
  return $false
}

Write-Output "[e1_sens $Stage] waiting for $gate since $(Get-Date -Format o)"
while (-not (Test-Path $gate)) { Start-Sleep -Seconds 120 }
$gval = (Get-Content $gate -Raw -ErrorAction Stop).Trim()
if ($gval -notin '0', '4') { Write-Output "[e1_sens $Stage] gate ended with $gval"; exit 2 }

New-Item -ItemType Directory -Force $queue | Out-Null
while ($true) {
  while (@(Get-ChildItem $queue -Filter *.request).Count -gt 0) { Start-Sleep -Seconds 120 }
  New-Item -ItemType File -Path $req -Value "e1_sens_chain.ps1 $Stage requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
  Start-Sleep -Seconds 10
  $n = try { @(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -Force $req
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
try {
  foreach ($j in $jobs) {
    $ok = Invoke-Job $j
    if (-not $ok) { exit ($(if ($j.kind -eq 'href') { 2 } else { 3 })) }
  }
}
finally {
  Remove-Item -Force $req -ErrorAction SilentlyContinue
}

# CPU post-processing (horizon replay + sensitivity summary) after releasing gpu_queue
foreach ($j in $jobs) {
  if ($j.kind -eq 'missions') {
    $kflag = if ($Stage -eq 's2') { 'rbf' } else { 'rbf,ak' }
    & $py $wrap analyze --run $j.id --href $j.href --kernels $kflag --threads 2 | Out-Host
    if ($LASTEXITCODE -ne 0) { exit 4 }
  }
}
foreach ($p in $post) {
  & $py @p | Out-Host
  if ($LASTEXITCODE -ne 0) { exit 4 }
}
exit 0
