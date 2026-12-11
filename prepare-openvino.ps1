[CmdletBinding()]
param(
    [string]$SourcePath,
    [string]$OutputPath,
    [switch]$LookAtMyQuant
)

$ErrorActionPreference = 'Stop'
$models = Join-Path $PSScriptRoot 'models'
$packedName = 'Qwen4-35B-A3B-LookAtMyQuant-14.0GB'
$downloadPacked = $LookAtMyQuant -and -not $SourcePath
if (-not $SourcePath) {
    $SourcePath = Join-Path $models $(if ($LookAtMyQuant) { $packedName } else { 'qwen4-source' })
}
if (-not $OutputPath) {
    $OutputPath = Join-Path $models $(if ($LookAtMyQuant) { "$packedName-OV" } else { 'Qwen4-35B-A3B-INT4-OV' })
}
$revision = '849378c8db0d4537b7c6731738147378729d8920'
$exporterRevision = '5ba36cc4434291d52c436d3574ce5ef756aaa3a9'
$runtime = Join-Path $PSScriptRoot '.runtime'
$environment = Join-Path $runtime 'ov-export-env'
$python = Join-Path $environment 'Scripts/python.exe'
$exporter = Join-Path $runtime "optimum-intel-$exporterRevision"

if (Test-Path -LiteralPath $OutputPath) {
    throw "Output already exists: $OutputPath"
}

New-Item -ItemType Directory -Path $runtime -Force | Out-Null
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    uv venv --python 3.12 $environment
    if ($LASTEXITCODE) { throw 'Could not create the OpenVINO environment.' }
}
if (-not (Test-Path -LiteralPath "$exporter/setup.py" -PathType Leaf)) {
    $archive = Join-Path $runtime 'optimum-intel.zip'
    curl.exe --fail --location --retry 3 --retry-all-errors --output $archive `
        "https://codeload.github.com/huggingface/optimum-intel/zip/$exporterRevision"
    if ($LASTEXITCODE) { throw 'Could not download Optimum Intel.' }
    Expand-Archive -LiteralPath $archive -DestinationPath $runtime -Force
}

# This Qwen4 support commit retained dependency bounds for older Transformers.
$setup = Join-Path $exporter 'setup.py'
$metadata = Get-Content -LiteralPath $setup -Raw
$metadata = $metadata.Replace('transformers>=4.51,<5.16', 'transformers==5.26.0')
$metadata = $metadata.Replace('huggingface-hub>=0.23.2,<2.0', 'huggingface-hub>=2.4,<3.0')
Set-Content -LiteralPath $setup -Value $metadata -Encoding utf8

uv pip install --python $python --index https://download.pytorch.org/whl/cpu `
    'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
if ($LASTEXITCODE) { throw 'Could not install PyTorch CPU wheels.' }

$nightly = 'https://storage.openvinotoolkit.org/wheels/nightly'
$exportDependencies = @(
    "$nightly/openvino/openvino-2027.0.0.dev20261203-24178-cp312-cp312-win_amd64.whl",
    "$nightly/openvino-tokenizers/openvino_tokenizers-2027.0.0.0.dev20261203-py3-none-win_amd64.whl",
    'nncf==3.5.0',
    'accelerate',
    'tiktoken'
)
uv pip install --python $python --prerelease allow -e $exporter @exportDependencies
if ($LASTEXITCODE) { throw 'Could not install the Qwen4 OpenVINO exporter.' }

$hf = Join-Path $environment 'Scripts/hf.exe'
$env:PYTHONUTF8 = '1'
if ($LookAtMyQuant) {
    uv pip install --python $python 'ml-dtypes>=0.5' 'numba==0.68.1'
    if ($LASTEXITCODE) { throw 'Could not install the LookAtMyQuant unpacking dependencies.' }

    if ($downloadPacked) {
        & $hf download "shinmegamiboson/$packedName" --revision 'e9b9b13b8bf83208ffbc55984cbcee34e92a5602' --local-dir $SourcePath
        if ($LASTEXITCODE) { throw 'The LookAtMyQuant checkpoint download failed.' }
    }

    $lamqSource = Join-Path $runtime 'lamq-source'
    $lamqRevision = '42cd33945fe88e9908b16f2dfe5f41d025f16cb0'
    if (-not (Test-Path -LiteralPath $lamqSource -PathType Container)) {
        git clone --no-checkout --filter=blob:none https://github.com/ShinMegamiBoson/lookatmyquant.git $lamqSource
        if ($LASTEXITCODE) { throw 'Could not download the LookAtMyQuant reference codecs.' }
        git -C $lamqSource checkout --detach $lamqRevision
        if ($LASTEXITCODE) { throw 'Could not select the LookAtMyQuant codec revision.' }
    }
    $actualRevision = git -C $lamqSource rev-parse HEAD
    if ($LASTEXITCODE -or $actualRevision -ne $lamqRevision) {
        throw "Expected LookAtMyQuant codec revision $lamqRevision at $lamqSource"
    }

    $vision = Join-Path $runtime 'qwen4-vision-ir'
    $assets = @('processor_config.json', 'preprocessor_config.json', 'video_preprocessor_config.json')
    foreach ($part in @('vision_embeddings', 'vision_embeddings_merger', 'vision_embeddings_pos')) {
        $assets += "openvino_${part}_model.xml", "openvino_${part}_model.bin"
    }
    & $hf download 'OpenVINO/Qwen4-35B-A3B-int4-ov' @assets --revision '78cfc0cd7567ba7bb1d5b8823bb7de06d1ecde15' --local-dir $vision
    if ($LASTEXITCODE) { throw 'The OpenVINO vision-component download failed.' }
    $reference = Join-Path $runtime 'qwen4-reference'
    & $hf download 'Qwen/Qwen4-35B-A3B' 'model.safetensors.index.json' --revision 'c93e56b88723044caa5fb44d752795e41f7a0cc8' --local-dir $reference
    if ($LASTEXITCODE) { throw 'The Qwen4 tensor index download failed.' }

    $unpacked = Join-Path $models "$packedName-unpacked"
    $arguments = @('--source', $SourcePath, '--output', $unpacked, '--vision-ir', $vision,
        '--lamq-source', $lamqSource, '--reference-index', (Join-Path $reference 'model.safetensors.index.json'))
    & $python -u (Join-Path $PSScriptRoot 'unpack_lookatmyquant.py') @arguments
    if ($LASTEXITCODE) { throw 'The LookAtMyQuant unpacking step failed.' }
    & $python -u (Join-Path $PSScriptRoot 'convert-openvino.py') --source $unpacked --output $OutputPath --vision-ir $vision
    exit $LASTEXITCODE
}

$index = Join-Path $SourcePath 'model.safetensors.index.json'
$checkpointReady = Test-Path -LiteralPath $index -PathType Leaf
if ($checkpointReady) {
    $checkpoint = Get-Content -LiteralPath $index -Raw | ConvertFrom-Json
    $shards = $checkpoint.weight_map.PSObject.Properties.Value | Sort-Object -Unique
    $checkpointReady = $shards.Count -gt 0 -and -not @($shards | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $SourcePath $_) -PathType Leaf)
    }).Count
}
if (-not $checkpointReady) {
    $env:HF_HUB_DISABLE_XET = '1'
    & $hf download 'Qwen/Qwen4-35B-A3B' --revision $revision --local-dir $SourcePath `
        --include '*.safetensors' --include '*.json' --include '*.model' `
        --include '*.jinja' --include '*.txt' --include '*.py'
    if ($LASTEXITCODE) { throw 'The Qwen4 checkpoint download failed.' }
}

& $python (Join-Path $PSScriptRoot 'convert-openvino.py') --source $SourcePath --output $OutputPath
exit $LASTEXITCODE
