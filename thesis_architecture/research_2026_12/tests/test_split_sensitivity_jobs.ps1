# Local test only. Use the existing dry run to obtain the real arguments for every stage.
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/../split_sensitivity_jobs.ps1"
$chain = "$PSScriptRoot/../../../Kontext/2026-12-19_autonome_forschung/runs/logs/e1_sens_chain.ps1"
$counts = @{ s1=1200; s2=600; s3=900; s4=750; s6=1200; s7=1200; s8=900; e17=2016 }
$tested = 0
foreach ($stage in $counts.Keys) {
    $lines = powershell.exe -NoProfile -ExecutionPolicy Bypass -File $chain -Stage $stage -DryRun
    if ($LASTEXITCODE -ne 0) { throw "Dry run failed: $stage" }
    $panelCount = 0
    foreach ($line in $lines) {
        if ($line -notmatch '^GPU \[(missions|href)\] (\S+): \S+ (.+)$') { continue }
        $job = @{kind=$Matches[1]; id=$Matches[2]; args=$Matches[3].Split(' '); expected=$counts[$stage]}
        $before = $job.args -join ' '
        $parts = @(Expand-SensitivityMissionJobs -Jobs @($job))
        if ($job.kind -eq 'href') {
            if ($parts.Count -ne 1 -or $parts[0] -ne $job) { throw 'Reference changed' }
            continue
        }
        $panelCount++
        $m = [array]::IndexOf($job.args, '--methods') + 1
        $b = [array]::IndexOf($job.args, '--max_minutes') + 1
        $arms = $job.args[$m].Replace('M1c','dit630+A25,old500+A25,unet630+A25,lin+A100,lawn,igreedy').Split(',')
        $seen = @()
        $total = 0
        foreach ($part in $parts[0..($parts.Count - 2)]) {
            $subset = $part.args[$m].Split(',')
            $seen += $subset
            $nets = @($subset | Where-Object { $_ -match '^(dit630|old500|unet630)' } |
                ForEach-Object { ($_ -split '[@+]')[0] } | Sort-Object -Unique)
            if ($nets.Count -gt 1) { throw 'Mixed models' }
            if ($part.expected * $arms.Count -ne $job.expected * $subset.Count) { throw 'Wrong cell count' }
            $total += $part.expected
            $part.args[$m] = $job.args[$m]
            if (($part.args -join ' ') -ne $before) { throw 'Changed protocol' }
        }
        if ($total -ne $job.expected -or (Compare-Object $seen $arms)) { throw "Wrong partition: $stage" }
        $last = $parts[-1]
        if ($last.expected -ne $job.expected -or $last.args[$b] -ne '0') { throw 'Missing final check' }
        $last.args[$b] = $job.args[$b]
        if (($last.args -join ' ') -ne $before -or ($job.args -join ' ') -ne $before) { throw 'Wrong final check' }
        $tested++
    }
    if (-not $panelCount) { throw "No missions for $stage" }
}
foreach ($bad in 'lawn,lawn', 'other', 'lawn,igreedy,dit630@0') {
    $rejected = $false
    try { Expand-SensitivityMissionJobs -Jobs @(@{kind='missions'; expected=10; args=@('--methods',$bad,'--max_minutes','60')}) | Out-Null }
    catch { $rejected = $true }
    if (-not $rejected) { throw "Accepted invalid panel: $bad" }
}
Write-Output "Passed: $tested panels, unchanged references and three invalid inputs"
