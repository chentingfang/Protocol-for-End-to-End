$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$runtimeRoot = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies'
$nodeExe = Join-Path $runtimeRoot 'node\bin\node.exe'
$packageRoot = Join-Path $runtimeRoot 'node\node_modules'
$linkPath = Join-Path $PSScriptRoot 'node_modules'
if (!(Test-Path -LiteralPath $nodeExe)) { throw 'The bundled Node runtime is unavailable.' }
if (!(Test-Path -LiteralPath $linkPath)) { New-Item -ItemType Junction -Path $linkPath -Target $packageRoot | Out-Null }
& $nodeExe (Join-Path $PSScriptRoot 'build_tables.mjs')
$nativeExit = $LASTEXITCODE
foreach ($number in 1..3) {
    $output = Join-Path $taskRoot "tables\Table_$number.xlsx"
    if (!(Test-Path -LiteralPath $output)) { throw "Missing table $number" }
}
@{nativeExit=$nativeExit;filesPresent=3} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot 'qa\table_process_status.json') -Encoding utf8
