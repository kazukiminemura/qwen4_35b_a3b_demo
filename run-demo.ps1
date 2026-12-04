[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8080,

    [string]$ModelPath,

    [switch]$Check
)

$ErrorActionPreference = 'Stop'
if (-not $ModelPath) { $ModelPath = Join-Path $PSScriptRoot 'models/Qwen4-35B-A3B-INT4-OV' }
$python = Join-Path $PSScriptRoot '.runtime/ov-export-env/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'The OpenVINO environment is missing. Run prepare-openvino.ps1 first.'
}

if (-not (Test-Path -LiteralPath $ModelPath -PathType Container)) {
    throw "The converted Qwen4 OpenVINO IR directory is missing: $ModelPath"
}
$model = Get-Item -LiteralPath $ModelPath
if (-not (Test-Path -LiteralPath (Join-Path $model.FullName 'openvino_language_model.xml') -PathType Leaf)) {
    throw 'Expected a converted Qwen4 OpenVINO IR directory.'
}

$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$arguments = @((Join-Path $PSScriptRoot 'openvino_chat.py'), '--model', $model.FullName, '--port', $Port)
if ($Check) { $arguments += '--check' }
& $python @arguments
exit $LASTEXITCODE
