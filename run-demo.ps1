[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8080,

    [string]$ModelPath,

    [switch]$Check,

    [ValidateSet('mobile', '14.7GB', 'openvino')]
    [string]$Model = 'mobile',

    [ValidateSet('stock', 'fast')]
    [string]$RouterMode = 'stock',

    [ValidateSet('GPU', 'CPU')]
    [string]$Device = 'GPU'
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
if ($Model -ne 'openvino' -and $PSBoundParameters.ContainsKey('Device')) {
    throw '-Device is for the OpenVINO GenAI model.'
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

if (-not $ModelPath) {
    $converted = Join-Path $PSScriptRoot 'models/Qwen4-35B-A3B-LookAtMyQuant-14.0GB-OV'
    if (Test-Path -LiteralPath (Join-Path $converted 'openvino_language_model.xml') -PathType Leaf) {
        $ModelPath = $converted
    } else {
        $ModelPath = Join-Path $PSScriptRoot 'models/Qwen4-35B-A3B-INT4-OV'
    }
}
if (-not (Test-Path -LiteralPath $ModelPath -PathType Container)) {
    throw "The Qwen4 OpenVINO model directory is missing: $ModelPath. See README.md for download instructions."
}
$modelDirectory = (Get-Item -LiteralPath $ModelPath).FullName
if ((Test-Path -LiteralPath (Join-Path $modelDirectory 'layer_00_packed.safetensors') -PathType Leaf) -and
    -not (Test-Path -LiteralPath (Join-Path $modelDirectory 'openvino_language_model.xml') -PathType Leaf)) {
    throw 'This LookAtMyQuant checkpoint uses packed weights. OpenVINO GenAI requires the Qwen4 OpenVINO IR.'
}
foreach ($component in @('language_model', 'text_embeddings_model', 'ngram_embeddings_model', 'tokenizer', 'detokenizer')) {
    foreach ($extension in @('xml', 'bin')) {
        $file = "openvino_${component}.$extension"
        if (-not (Test-Path -LiteralPath (Join-Path $modelDirectory $file) -PathType Leaf)) {
            throw "The OpenVINO GenAI model is incomplete: missing $file in $modelDirectory."
        }
    }
}

$environment = Join-Path $PSScriptRoot '.runtime/ov-genai-env'
$python = Join-Path $environment 'Scripts/python.exe'
$ready = Join-Path $environment 'ready-20261210'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    uv venv --python 3.12 $environment
    if ($LASTEXITCODE) { throw 'Could not create the OpenVINO GenAI environment.' }
}
if (-not (Test-Path -LiteralPath $ready -PathType Leaf)) {
    $nightly = 'https://storage.openvinotoolkit.org/wheels/nightly'
    $packages = @(
        "$nightly/openvino/openvino-2027.0.0.dev20261210-24297-cp312-cp312-win_amd64.whl",
        "$nightly/openvino-tokenizers/openvino_tokenizers-2027.0.0.0.dev20261210-py3-none-win_amd64.whl",
        "$nightly/openvino-genai/openvino_genai-2027.0.0.0.dev20261210-3005-cp312-cp312-win_amd64.whl"
    )
    uv pip install --python $python @packages
    if ($LASTEXITCODE) { throw 'Could not install the OpenVINO GenAI nightly packages.' }
    New-Item -ItemType File -Path $ready -Force | Out-Null
}

$arguments = @('-X', 'utf8', '-u', (Join-Path $PSScriptRoot 'openvino_chat.py'),
    '--model', $modelDirectory, '--device', $Device.ToUpperInvariant(), '--port', $Port)
if ($Check) { $arguments += '--check' }
& $python @arguments
exit $LASTEXITCODE
