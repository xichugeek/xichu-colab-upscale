[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$InputDir,
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$Python = $(if ($env:XICHUCOLAB_PYTHON) { $env:XICHUCOLAB_PYTHON } else { 'python' }),
    [ValidateRange(32,512)][int]$Tile = 512,
    [switch]$VerifyOnly
)
$ErrorActionPreference = 'Stop'
$cli = @(
    (Join-Path $PSScriptRoot 'upscale_on_colab.py'),
    '--input-dir', $InputDir, '--output-dir', $OutputDir, '--machine', 'T4', '--tile', "$Tile"
)
if ($VerifyOnly) { $cli += '--verify-only' }
& $Python @cli
exit $LASTEXITCODE
