# Optional recovery helper for e1_sens_chain.ps1. Dot-source before processing jobs.
# Use the expanded list ONLY in the GPU loop. Replay and summary still use the original jobs.
# No runner is launched here. Keep the existing queue lease, resume and fingerprint checks.
function Expand-SensitivityMissionJobs {
    param([Parameter(Mandatory = $true)][hashtable[]]$Jobs)
    foreach ($job in $Jobs) {
        if ($job.kind -eq 'href') { $job; continue }
        if ($job.kind -ne 'missions') { throw "Unknown sensitivity job: $($job.kind)" }
        $argv = [string[]]$job.args
        $methods = [array]::IndexOf($argv, '--methods') + 1
        $limit = [array]::IndexOf($argv, '--max_minutes') + 1
        if (-not $methods -or -not $limit -or $methods -ge $argv.Length -or $limit -ge $argv.Length) {
            throw "Missing method list or time limit for $($job.id)"
        }
        $arms = $argv[$methods].Replace('M1c', 'dit630+A25,old500+A25,unet630+A25,lin+A100,lawn,igreedy').Split(',')
        $groups = [ordered]@{ dit630 = @(); old500 = @(); unet630 = @(); baseline = @() }
        foreach ($arm in $arms) {
            if ($arm -cmatch '^(dit630|old500|unet630)(@0|\+A25)$') { $groups[$Matches[1]] += $arm }
            elseif ($arm -cin 'lin+A100', 'lawn', 'igreedy') { $groups.baseline += $arm }
            else { throw "Unknown arm: $arm" }
        }
        if (($arms | Sort-Object -Unique).Count -ne $arms.Count -or
            $job.expected -le 0 -or $job.expected % $arms.Count -ne 0) {
            throw "Invalid panel for $($job.id)"
        }
        foreach ($group in $groups.Values) {
            if ($group.Count -eq 0) { continue }
            $part = $job.Clone()
            $part.args = $argv.Clone()
            $part.args[$methods] = $group -join ','
            $part.expected = [int]($job.expected / $arms.Count) * $group.Count
            $part
        }
        # A partial invocation's status describes its subset only. Re-scan the original panel
        # with zero time for new cells, so missing work cannot silently load multiple models.
        $final = $job.Clone()
        $final.args = $argv.Clone()
        $final.args[$limit] = '0'
        $final
    }
}
