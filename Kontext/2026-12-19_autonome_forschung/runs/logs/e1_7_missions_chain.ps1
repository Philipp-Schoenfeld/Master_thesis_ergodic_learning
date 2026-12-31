param(
  [switch]$DryRun,
  [string]$ReviewFile = 'Kontext/2026-12-19_autonome_forschung/reviews/e1_7_amendment_review_r1.md'
)
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
# E1.7 missions (126 stress shapes) under the amended evaluation rule of decisions.md 31.12.2026 06:30.
# The registered H_ref gate of e1_sens_chain.ps1 -Stage e17 failed (41 of 252 spread exceptions, 12 allowed) and stays
# reported as failed. Mission arguments, memory limits, queue protocol and replay are those of that stage.
# DO NOT START before a non-author review approves the amendment AND this script. The script itself requires the line
#     E1.7 start approved: yes
# in the review file. Start once through relay_detach with log e1_7_missions_chain.log (it refuses a second live run).
# Exit codes: 0 done, 2 prerequisite failed, 3 missions incomplete, 4 analysis failed, 5 disk < 20 GiB.
$py = '.venv/Scripts/python.exe'
$k = 'Kontext/2026-12-19_autonome_forschung'
$logs = "$k/runs/logs"
$queue = "$logs/gpu_queue"
$req = "$queue/e1_7_missions.request"
$gate = "$logs/ext_sequence.log.exitcode"
$pattern = 'run_w6|run_prior_quality|time_end_to_end|time_e26_steps_clean|run_particle_sensitivity|build_reference|reference_drift|run_blind_|as_reference|w8_frozen_panel|w8_confirm|eval_w8|w8_rescue|w8[\\/.]train'
$code = 'thesis_architecture/research_2026_12'
$wrap = "$code/run_blind_sensitivities.py"
$cap = "$code/gpu_memory_cap.py"
$id = 'e1_7_stress'
$href = 'e1_0_href_stress'
$hrefSha = '0C12C43D3374E27005BDB3075EF45AFDFB72DECF455F710A0383EF8C34A67FD1'   # reference the amendment was written for
$expected = 2016
$minCommitGb = 5.0
$minDiskGb = 20
$out = "$k/e1_sens/e17_stress"
$mission = @($wrap, 'missions', '--exp_id', $id, '--shape_set', 'stress', '--kernels', 'rbf,ak', '--seeds', '0',
             '--methods', 'M1c,dit630@0,old500@0', '--max_minutes', '960')
$post = @(
  @($wrap, 'analyze', '--run', $id, '--href', $href, '--kernels', 'rbf,ak', '--threads', '2'),
  @("$code/analyze_e1_sensitivities.py", 'e17', '--run', $id, '--out', $out),
  @("$code/analyze_e17_amended.py", '--run', $id, '--e17', $out, '--out', "$out/amended")
)

function Get-Problem {
  # Returns the first unmet prerequisite, or an empty string.
  if (-not (Test-Path $ReviewFile -PathType Leaf)) { return "no review file $ReviewFile" }
  if (@(Get-Content $ReviewFile -Encoding utf8 | Where-Object { $_ -cmatch '^E1\.7 start approved: yes\s*$' }).Count -ne 1) {
    return "$ReviewFile does not contain the approval line exactly once"
  }
  $h = "$k/runs/$href"
  if (-not (Test-Path "$h/h_ref.json") -or -not (Test-Path "$h/status.json")) { return "reference $href is missing" }
  if ((Get-FileHash "$h/h_ref.json" -Algorithm SHA256).Hash -ne $hrefSha) { return "h_ref.json of $href has changed" }
  $s = Get-Content "$h/status.json" -Raw | ConvertFrom-Json
  if (-not ($s.complete -and $s.complete_cells -eq 1512 -and $s.n_targets -eq 252 -and $s.all_below_prior)) {
    return "reference $href is incomplete or not below the prior"
  }
  return ''
}

if ($DryRun) {
  $problem = Get-Problem
  Write-Output "=== E1.7 missions (DryRun) ==="
  Write-Output ("prerequisites: {0}" -f $(if ($problem) { "NOT MET, $problem" } else { 'met' }))
  Write-Output "wait for: $gate and no live ext_sequence.ps1"
  Write-Output ("GPU [missions] {0} ({1}): {2} {3} --gib 1.6 {4} --device cuda" -f $id, $expected, $py, $cap, ($mission -join ' '))
  foreach ($p in $post) { Write-Output ("CPU {0} {1}" -f $py, ($p -join ' ')) }
  exit $(if ($problem) { 2 } else { 0 })
}

function Wait-Free {
  $free = 0
  while ($free -lt 2) {
    $commit = (Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreeVirtualMemory / 1MB   # KB -> GiB
    if ($commit -lt $minCommitGb) {
      Write-Host ("[e1_7] only {0:N1} GiB commit memory free, waiting {1}" -f $commit, (Get-Date -Format o))
      $free = 0; Start-Sleep -Seconds 120; continue
    }
    $busy = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
              Where-Object { $_.CommandLine -match $pattern -and $_.CommandLine -notmatch 'relay_detach' })
    if ($busy.Count -gt 0) { $free = 0; Start-Sleep -Seconds 120 }
    elseif (++$free -lt 2) { Start-Sleep -Seconds 60 }
  }
}

function Invoke-Missions {
  # Returns 0 when all missions are complete, otherwise the exit code of this chain.
  foreach ($i in 1..6) {
    $freeGb = [IO.DriveInfo]::new('C').AvailableFreeSpace / 1GB
    if ($freeGb -lt $minDiskGb) { Write-Host "[e1_7] only $([math]::Round($freeGb, 2)) GiB free on C:"; return 5 }
    Wait-Free
    $a = $mission + @('--device', 'cuda')
    if (Test-Path "$k/runs/$id/manifest.json") { $a += '--resume' }
    $gib = if ($i -ge 3) { 2 } else { 1.6 }   # same fallback as e1_sens_chain.ps1
    Write-Host "[e1_7] invocation $i start $(Get-Date -Format o)"
    $env:OPENBLAS_NUM_THREADS = '1'   # GPU job only, the CPU analysis keeps its default
    & $py $cap --gib $gib @a | Out-Host
    $rc = $LASTEXITCODE
    Remove-Item Env:OPENBLAS_NUM_THREADS
    Write-Host "[e1_7] invocation $i exit $rc at $(Get-Date -Format o)"
    if ($rc -ne 0) {
      if ($i -ge 3) { return 3 }
      Start-Sleep -Seconds 300; continue   # finished missions are kept by --resume
    }
    $st = "$k/runs/$id/status.json"
    if (-not (Test-Path $st)) { return 3 }
    $s = Get-Content $st -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
    if ($s.complete) {
      if ($s.total -eq $expected -and ($s.new + $s.skipped_existing) -eq $expected) { return 0 }
      return 3
    }
    if (-not $s.budget_hit) { return 3 }
  }
  return 3
}

$problem = Get-Problem
if ($problem) { Write-Output "[e1_7] not started: $problem"; exit 2 }
Write-Output "[e1_7] waiting for the end of ext_sequence.ps1 since $(Get-Date -Format o)"
while (-not (Test-Path $gate) -or
       @(Get-CimInstance Win32_Process -Filter "Name like 'powershell%'" -ErrorAction Stop |
         Where-Object { $_.CommandLine -match '-File \S*ext_sequence\.ps1' }).Count -gt 0) { Start-Sleep -Seconds 120 }
# 3 is expected here: the e17 stage of that sequence ended with 2.
Write-Output "[e1_7] ext_sequence ended with '$("$(Get-Content $gate -Raw)".Trim())'"

New-Item -ItemType Directory -Force $queue | Out-Null
while ($true) {
  while (@(Get-ChildItem $queue -Filter *.request).Count -gt 0) { Start-Sleep -Seconds 120 }
  New-Item -ItemType File -Path $req -Value "e1_7_missions_chain.ps1 requested at $(Get-Date -Format o)" -ErrorAction Stop | Out-Null
  Start-Sleep -Seconds 10
  $n = try { @(Get-ChildItem $queue -Filter *.request -ErrorAction Stop).Count } catch { 99 }
  if ((Test-Path $req) -and $n -eq 1) { break }
  Remove-Item -Force $req
  Start-Sleep -Seconds (Get-Random -Minimum 20 -Maximum 200)
}
try {
  $problem = Get-Problem   # the wait can take days
  if ($problem) { Write-Output "[e1_7] not started: $problem"; exit 2 }
  $rc = Invoke-Missions
  if ($rc -ne 0) { exit $rc }
}
finally { Remove-Item -Force $req -ErrorAction SilentlyContinue }

foreach ($p in $post) {
  & $py @p | Out-Host
  if ($LASTEXITCODE -ne 0) { exit 4 }
}
exit 0
