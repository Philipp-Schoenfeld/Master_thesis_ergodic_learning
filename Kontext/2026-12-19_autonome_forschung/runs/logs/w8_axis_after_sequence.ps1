param([switch]$DryRun, [string]$Gate = '')
$ErrorActionPreference = 'Stop'
# Starts the reviewed, unchanged axis chain (w8_axis_chain.ps1 -IncludeTR1) once gpu_sequence.ps1 has ended
# with any exit code. If the sequence stopped on an error, the axis runs use the idle GPU and yield to the
# gpu_queue request of a repaired stage. Must be launched with relay_detach --log w8_axis_chain.log, because
# w8_full_chain.ps1 requires w8_axis_chain.log.exitcode == 0. The exit code of the axis chain is passed on.
if (-not $Gate) { $Gate = "$PSScriptRoot/gpu_sequence.log.exitcode" }
Write-Output "[w8axis-wait] waiting for $Gate since $(Get-Date -Format o)"
while (-not (Test-Path -LiteralPath $Gate)) { Start-Sleep -Seconds 120 }
Write-Output "[w8axis-wait] GPU sequence ended with '$("$(Get-Content -LiteralPath $Gate -Raw)".Trim())' at $(Get-Date -Format o)"
$a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "$PSScriptRoot/w8_axis_chain.ps1", '-IncludeTR1')
if ($DryRun) { $a += '-DryRun' }
& powershell.exe @a
exit $LASTEXITCODE
