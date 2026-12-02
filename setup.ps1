param(
    [string]$ModelWorkspace,
    [string]$AppRoot,
    [string]$FrontendDist,
    [string]$LocalArchive,
    [ValidateSet('github', 'drive')][string]$Provider,
    [ValidateRange(1, 65535)][int]$Port
)

$ErrorActionPreference = 'Stop'
$arguments = @()
foreach ($entry in @{
    ModelWorkspace = '--model-workspace'; AppRoot = '--app-root'; FrontendDist = '--frontend-dist'
    LocalArchive = '--local-archive'; Provider = '--provider'; Port = '--port'
}.GetEnumerator()) {
    if ($PSBoundParameters.ContainsKey($entry.Key)) {
        $arguments += @($entry.Value, [string]$PSBoundParameters[$entry.Key])
    }
}

$environment = Join-Path $PSScriptRoot '.ict-venv'
$python = Join-Path $environment 'Scripts/python.exe'
$lockPath = Join-Path $PSScriptRoot '.ict-setup.lock'
try {
    $lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
} catch [IO.IOException] {
    throw 'Cannot acquire the setup lock. Close another setup in this folder and check write access.'
}
try {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        if (-not (Get-Command py.exe -ErrorAction SilentlyContinue)) {
            throw 'Install Python 3.11.9 x64 and the Windows Python Launcher (py.exe).'
        }
        $available = & py.exe -3.11 -c 'import platform; print(platform.python_version(), platform.machine())'
        if ($LASTEXITCODE -ne 0 -or $available -ne '3.11.9 AMD64') {
            throw 'Install Python 3.11.9 x64 and select it with py -3.11.'
        }
        & py.exe -3.11 -m venv $environment
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $python (Join-Path $PSScriptRoot 'scripts/prepare_application.py') @arguments
    exit $LASTEXITCODE
} finally {
    $lock.Dispose()
}
