# Isolated check of the GPU queue loop in the three chains that have not been started (#91). Uses a temp queue;
# starts no runner. The loop text is taken from the chain files; sleeping is replaced by a simulated event.
$logs = 'Kontext/2026-12-19_autonome_forschung/runs/logs'
$script:failed = 0
function Start-Sleep { param($Seconds) $script:sleeps += $Seconds; & $script:event $Seconds }
function Get-ChildItem {
  [CmdletBinding()] param([Parameter(Position = 0)]$Path, $Filter)
  if ($script:breakListing -and $ErrorActionPreference -eq 'Stop') { $script:breakListing = $false; throw 'listing failed' }
  Microsoft.PowerShell.Management\Get-ChildItem -Path $Path -Filter $Filter
}
foreach ($f in 'e1_4_5', 'w6', 'e2_3_6') {
  $path = "$logs/${f}_chain.ps1"
  $err = $null
  [void][Management.Automation.Language.Parser]::ParseFile((Resolve-Path $path), [ref]$null, [ref]$err)
  $text = (Get-Content $path -Raw).Replace("`r`n", "`n")
  $m = [regex]::Match($text, '(?ms)^while \(\$true\) \{\n.*?^\}\n')
  if ($err.Count -or -not $m.Success) { Write-Output "$f FAIL parse"; $script:failed++; continue }
  if ($text -notmatch '(?m)^while \(-not \(Test-Path \$gate\)\) \{') { Write-Output "$f FAIL gate"; $script:failed++ }
  foreach ($case in 'free', 'competitor', 'listing_error') {
    $queue = Join-Path $env:TEMP "queue_$([guid]::NewGuid().ToString('N'))"
    [void](New-Item -ItemType Directory $queue)
    $Stage = 'x'; $req = "$queue/x.request"; $other = "$queue/other.request"
    $script:sleeps = @(); $script:breakListing = ($case -eq 'listing_error')
    $script:event = {
      param($s)
      if ($case -eq 'competitor') {
        if ($s -eq 10 -and $script:sleeps.Count -eq 1) { Set-Content $other 'x' }   # appears next to our request
        elseif ($s -eq 120) { Remove-Item $other }                                  # finishes while we wait
      }
    }
    . ([scriptblock]::Create($m.Value))
    $left = @(Microsoft.PowerShell.Management\Get-ChildItem $queue -Filter *.request | ForEach-Object Name) -join ','
    $retries = @($script:sleeps | Where-Object { $_ -eq 10 }).Count
    $ok = $left -eq 'x.request' -and $retries -eq $(if ($case -eq 'free') { 1 } else { 2 })
    if (-not $ok) { $script:failed++ }
    Write-Output "$f $case ok=$ok requests=[$left] attempts=$retries sleeps=$($script:sleeps -join ',')"
    Remove-Item -Recurse -Force $queue
  }
}
exit $script:failed
