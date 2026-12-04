[CmdletBinding()]
param(
    [string]$SourcePath,
    [string]$OutputPath
)

$ErrorActionPreference = 'Stop'
if (-not $SourcePath) { $SourcePath = Join-Path $PSScriptRoot 'models/qwen4-source' }
if (-not $OutputPath) { $OutputPath = Join-Path $PSScriptRoot 'models/Qwen4-35B-A3B-INT4-OV' }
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
    $hf = Join-Path $environment 'Scripts/hf.exe'
    & $hf download 'Qwen/Qwen4-35B-A3B' --revision $revision --local-dir $SourcePath `
        --include '*.safetensors' --include '*.json' --include '*.model' `
        --include '*.jinja' --include '*.txt' --include '*.py'
    if ($LASTEXITCODE) { throw 'The Qwen4 checkpoint download failed.' }
}

$env:PYTHONUTF8 = '1'
& $python (Join-Path $PSScriptRoot 'convert-openvino.py') --source $SourcePath --output $OutputPath
exit $LASTEXITCODE
