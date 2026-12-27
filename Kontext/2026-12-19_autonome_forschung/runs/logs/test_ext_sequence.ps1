# Self-test of ext_sequence.ps1 with fake stages (no GPU, no real chain, about one minute).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File test_ext_sequence.ps1
$ErrorActionPreference = 'Stop'
$seq = Join-Path $PSScriptRoot 'ext_sequence.ps1'
$dir = Join-Path $PSScriptRoot "ext_sequence_test_$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory $dir | Out-Null
$d = $dir -replace '\\', '/'
$fake = "$d/fake.ps1"
Set-Content -Encoding utf8 $fake 'param([string]$Name, [int]$Code); Write-Output "fake $Name"; Start-Sleep -Seconds 2; exit $Code'
$bad = 0

function Invoke-Case([string]$name, [string]$gateCode, [int[]]$codes, [int]$expected, [string]$order, [switch]$Keep) {
  if (-not $Keep) { Get-ChildItem $dir -Filter 's*.log*' | Remove-Item -Force }
  Set-Content "$d/gate" $gateCode
  $stages = @(for ($i = 0; $i -lt $codes.Count; $i++) { @{log = "s$i.log"; file = $fake; args = "-Name s$i -Code $($codes[$i])"} })
  @{logs = $d; gate = "$d/gate"; stages = $stages} | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 "$d/spec.json"
  powershell -NoProfile -ExecutionPolicy Bypass -File $seq -TestSpec "$d/spec.json" | Out-File "$d/out.txt"
  $rc = $LASTEXITCODE
  $ran = @(Select-String -Path "$d/out.txt" -Pattern '^\[ext\] (s\d)\.log start' | ForEach-Object { $_.Matches[0].Groups[1].Value })
  $got = @($ran | Where-Object { Select-String -Path "$d/$_.log" -Pattern "^fake $_" -Quiet }) -join ','
  $ok = $rc -eq $expected -and $got -eq $order
  if (-not $ok) { $script:bad += 1; Get-Content "$d/out.txt" }
  "$(if ($ok) { 'PASS' } else { 'FAIL' }) $name (exit $rc, order '$got')"
}

Invoke-Case 'all stages in order' '0' @(0, 4, 0) 0 's0,s1,s2'
Invoke-Case 'finished stages are skipped' '0' @(0, 0, 0) 0 '' -Keep
Invoke-Case 'failed stage does not block the next one' '1' @(0, 3, 0) 3 's0,s1,s2'
Invoke-Case 'restart repeats only the failed stage' '0' @(0, 0, 0) 0 's1' -Keep
$lock = [IO.File]::Open("$dir\gpu_queue\ext_sequence.lock", 'OpenOrCreate', 'ReadWrite', 'None')
Invoke-Case 'second sequence refused' '0' @(0) 6 ''
$lock.Close()
Remove-Item -Recurse -Force $dir
exit $bad
