# Resolve the QueryForge project root.
$projectRoot = Split-Path -Parent $PSScriptRoot

# Activate the project virtual environment.
$activateScript = Join-Path $projectRoot ".venv\Scripts\Activate.ps1"

if (-not (Test-Path -LiteralPath $activateScript)) {
    throw "QueryForge virtual environment was not found."
}

. $activateScript

# Configure project-local cache directories.
$cacheRoot = Join-Path $projectRoot ".cache"

$env:PIP_CACHE_DIR = Join-Path $cacheRoot "pip"

$env:HF_HOME = Join-Path $cacheRoot "huggingface"
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
$env:HF_DATASETS_CACHE = Join-Path $env:HF_HOME "datasets"

$env:TORCH_HOME = Join-Path $cacheRoot "torch"
$env:TRITON_CACHE_DIR = Join-Path $cacheRoot "triton"
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $cacheRoot "torchinductor"

$env:TEMP = Join-Path $cacheRoot "temp"
$env:TMP = $env:TEMP

# Preserve the 4-bit base model during QLoRA training.
$env:UNSLOTH_LORA_BASE_INT8_FROM_4BIT = "0"

# Create directories if they do not already exist.
$cacheDirectories = @(
    $env:PIP_CACHE_DIR
    $env:HF_HOME
    $env:HF_HUB_CACHE
    $env:HF_DATASETS_CACHE
    $env:TORCH_HOME
    $env:TRITON_CACHE_DIR
    $env:TORCHINDUCTOR_CACHE_DIR
    $env:TEMP
)

foreach ($directory in $cacheDirectories) {
    New-Item -ItemType Directory -Path $directory -Force |
        Out-Null
}

Write-Host "QueryForge environment activated." -ForegroundColor Green
Write-Host "Project root: $projectRoot"
Write-Host "Cache root:   $cacheRoot"