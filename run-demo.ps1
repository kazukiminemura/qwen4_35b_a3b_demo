[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8080,

    [string]$ModelPath,

    [switch]$Check,

    [ValidateSet('mobile', '14.7GB', 'openvino')]
    [string]$Model = 'mobile',

    [ValidateSet('stock', 'fast')]
    [string]$RouterMode = 'stock'
)

$ErrorActionPreference = 'Stop'
if ($ModelPath) {
    if ($PSBoundParameters.ContainsKey('Model') -and $Model -ne 'openvino') {
        throw '-ModelPath is for the OpenVINO IR. Use -Model openvino with it.'
    }
    $Model = 'openvino'
}
if ($Model -ne 'mobile' -and $PSBoundParameters.ContainsKey('RouterMode')) {
    throw '-RouterMode is for the mobile split model.'
}
if ($Model -ne 'openvino') {
    $runtime = Join-Path $PSScriptRoot '.runtime'
    $environment = Join-Path $runtime 'lamq-win'
    $python = Join-Path $environment 'Scripts/python.exe'
    $cache = Join-Path $runtime 'uv-cache'
    $revision = '42cd33945fe88e9908b16f2dfe5f41d025f16cb0'
    $ready = Join-Path $environment "ready-$revision"

    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        uv venv --cache-dir $cache --managed-python --python 3.11 $environment
        if ($LASTEXITCODE) { throw 'Could not create the Windows Python environment.' }
    }
    if (-not (Test-Path -LiteralPath $ready -PathType Leaf)) {
        uv pip install --cache-dir $cache --python $python --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.0+cu130'
        if ($LASTEXITCODE) { throw 'Could not install the Windows PyTorch CUDA wheel.' }
        $package = "lookatmyquant[cuda] @ git+https://github.com/ShinMegamiBoson/lookatmyquant.git@$revision"
        uv pip install --cache-dir $cache --python $python $package 'triton-windows==3.8.0.post28'
        if ($LASTEXITCODE) { throw 'Could not install LookAtMyQuant and Triton for Windows.' }
        New-Item -ItemType File -Path $ready -Force | Out-Null
    }

    $arguments = @('-X', 'utf8', '-u', (Join-Path $PSScriptRoot 'lookatmyquant_chat.py'),
        '--model', $Model.ToLowerInvariant(), '--port', $Port, '--router-mode', $RouterMode.ToLowerInvariant())
    if ($Check) { $arguments += '--check' }
    & $python @arguments
    exit $LASTEXITCODE
}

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
