# Self-test of e1_7_missions_chain.ps1 without any mission: syntax, approval line, command equality with the
# registered stage, and the mission status logic with a stubbed runner. Exit 0 if all checks pass.
Set-Location 'C:\Users\Philipp\Documents\Uni\Master_Thesis\Master_thesis_ergodic_learning'
$logs = 'Kontext/2026-12-19_autonome_forschung/runs/logs'
$chain = "$logs/e1_7_missions_chain.ps1"
$fail = 0
function Check([string]$name, [bool]$ok) { Write-Output ("{0} {1}" -f $(if ($ok) { 'ok  ' } else { 'FAIL' }), $name); if (-not $ok) { $script:fail++ } }

$tokens = $null; $errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile((Resolve-Path $chain).ProviderPath, [ref]$tokens, [ref]$errors)
Check 'syntax' ($errors.Count -eq 0)

$tmp = Join-Path ([IO.Path]::GetTempPath()) "e1_7_chain_test_$PID"
New-Item -ItemType Directory $tmp | Out-Null
try {
  function Invoke-Dry([string]$text) {
    $f = "$tmp/review.md"
    if ($text) { [IO.File]::WriteAllText($f, $text) } else { Remove-Item $f -ErrorAction SilentlyContinue }
    $script:dry = @(powershell.exe -NoProfile -ExecutionPolicy Bypass -File $chain -DryRun -ReviewFile $f)
    return $LASTEXITCODE
  }
  Check 'missing review is refused' ((Invoke-Dry '') -eq 2)
  Check 'blocking review is refused' ((Invoke-Dry "Verdict`nE1.7 start approved: no`n") -eq 2)
  Check 'quoted instruction is refused' ((Invoke-Dry "add the line 'E1.7 start approved: yes' to approve`n") -eq 2)
  Check 'approval is accepted' ((Invoke-Dry "Verdict`r`nE1.7 start approved: yes`r`n") -eq 0)

  # Same mission, replay and summary commands as the registered stage.
  $old = @(powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$logs/e1_sens_chain.ps1" -Stage e17 -DryRun)
  $cut = { param($lines, $needle) $l = @($lines | Where-Object { $_ -match $needle }); if ($l.Count -ne 1) { return "count $($l.Count)" }
           $l[0].Substring($l[0].IndexOf('run_blind_sensitivities.py')) -replace ' --device cuda$', '' }
  Check 'mission arguments equal the registered stage' ((& $cut $old ' missions --exp_id') -ceq (& $cut $dry ' missions --exp_id'))
  Check 'replay arguments equal the registered stage' ((& $cut $old ' analyze --run') -ceq (& $cut $dry ' analyze --run'))
  Check 'summary command equals the registered stage' (
    (@($old -match 'sensitivities\.py e17')[0] -replace '^CPU \[summary\] ') -ceq (@($dry -match 'sensitivities\.py e17')[0] -replace '^CPU '))

  # Status logic: load only Invoke-Missions, replace python and the waiting functions.
  $fn = $ast.FindAll({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Invoke-Missions' }, $true)
  . ([scriptblock]::Create($fn[0].Extent.Text))
  function Wait-Free { }
  function Start-Sleep { }
  $k = $tmp; $id = 'run'; $expected = 2016; $minDiskGb = 0; $mission = @('missions'); $cap = 'cap'; $py = 'Invoke-Fake'
  New-Item -ItemType Directory "$tmp/runs/run" -Force | Out-Null
  function Invoke-Fake {
    $script:calls += , ($args -join ' ')
    $step = $script:plan[[math]::Min($script:calls.Count, $script:plan.Count) - 1]
    if ($step.status) { $step.status | ConvertTo-Json | Out-File "$tmp/runs/run/status.json"; 'x' | Out-File "$tmp/runs/run/manifest.json" }
    $global:LASTEXITCODE = $step.rc
  }
  function Invoke-Case($plan) {
    Remove-Item "$tmp/runs/run/*" -ErrorAction SilentlyContinue
    $script:plan = $plan; $script:calls = @()
    return Invoke-Missions 6>$null
  }
  $done = @{complete = $true; total = 2016; new = 1000; skipped_existing = 1016; budget_hit = $false}
  $part = @{complete = $false; total = 2016; new = 1016; skipped_existing = 0; budget_hit = $true}
  Check 'complete run returns 0' ((Invoke-Case @(@{rc = 0; status = $done})) -eq 0)
  $r = Invoke-Case @(@{rc = 0; status = $part}, @{rc = 0; status = $done})
  Check 'time budget is resumed' ($r -eq 0 -and $calls.Count -eq 2 -and $calls[0] -notmatch '--resume' -and $calls[1] -match '--resume')
  $r = Invoke-Case @(@{rc = 1; status = $null})
  Check 'three crashes return 3, last attempt with 2 GiB' ($r -eq 3 -and $calls.Count -eq 3 -and $calls[0] -match '--gib 1[.,]6' -and $calls[2] -match '--gib 2')
  Check 'incomplete without budget stop returns 3' ((Invoke-Case @(@{rc = 0; status = @{complete = $false; total = 2016; new = 5; skipped_existing = 0; budget_hit = $false}})) -eq 3)
  Check 'wrong mission count returns 3' ((Invoke-Case @(@{rc = 0; status = @{complete = $true; total = 2000; new = 2000; skipped_existing = 0; budget_hit = $false}})) -eq 3)
  $minDiskGb = 1e9
  Check 'full disk returns 5 without a run' ((Invoke-Case @(@{rc = 0; status = $done})) -eq 5 -and $calls.Count -eq 0)
}
finally { Remove-Item -Recurse -Force $tmp }
Write-Output "$fail failed"
exit $fail
