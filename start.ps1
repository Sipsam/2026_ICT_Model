param(
    [ValidateRange(1, 65535)][int]$Port,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.ict-venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Run setup.ps1 first.' }
$arguments = @('--start')
if ($PSBoundParameters.ContainsKey('Port')) { $arguments += @('--port', [string]$Port) }
if ($NoBrowser) { $arguments += '--no-browser' }
& $python (Join-Path $PSScriptRoot 'scripts/prepare_application.py') @arguments
exit $LASTEXITCODE
