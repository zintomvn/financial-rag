param([switch]$SkipInstall, [switch]$SkipDocker)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
Push-Location $repo
try {
    $python = Join-Path $repo 'financial-rag-venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        if ($SkipInstall) { throw 'No existing environment. Run setup without -SkipInstall.' }
        py -3.12 -m venv financial-rag-venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 environment creation failed.' }
    }
    if (-not $SkipInstall) {
        & $python -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    }
    if (-not (Test-Path -LiteralPath '.env')) { Copy-Item -LiteralPath '.env.example' -Destination '.env' }
    & $python scripts/prepare_dataset.py
    if ($LASTEXITCODE -ne 0) { throw 'Dataset preparation failed.' }
    if (-not $SkipDocker) {
        docker compose up -d --build --wait qdrant
        if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop and retry Qdrant setup.' }
    }
    Write-Output 'Local setup complete. Add VLLM_API_KEY to .env, start server.py, and follow README to configure endpoints and build the index.'
}
finally { Pop-Location }
