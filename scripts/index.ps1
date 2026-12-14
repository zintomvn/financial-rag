param([ValidateSet('start', 'status', 'logs', 'stop')][string]$Action = 'status')
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$statePath = Join-Path $repo 'artifacts/index-process.json'
$logPath = Join-Path $repo 'artifacts/setup.log'
$errorPath = Join-Path $repo 'artifacts/setup-error.log'
$tracked = $null
if (Test-Path -LiteralPath $statePath) {
    $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    $candidate = Get-Process -Id $state.process_id -ErrorAction SilentlyContinue
    if ($candidate -and $candidate.StartTime -and $candidate.StartTime.ToUniversalTime().ToString('o') -eq $state.started_utc) {
        $tracked = $candidate
    }
}
switch ($Action) {
    'start' {
        if ($tracked) { Write-Output "Indexing is already running (PID $($tracked.Id))."; break }
        New-Item -ItemType Directory -Path (Join-Path $repo 'artifacts') -Force | Out-Null
        $python = Join-Path $repo 'financial-rag-venv/Scripts/python.exe'
        $process = Start-Process -FilePath $python -ArgumentList '-u', '-m', 'src.workflow', 'setup' -WorkingDirectory $repo -WindowStyle Hidden -RedirectStandardOutput $logPath -RedirectStandardError $errorPath -PassThru
        @{process_id=$process.Id; started_utc=$process.StartTime.ToUniversalTime().ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath $statePath
        Write-Output "Started index setup (PID $($process.Id))."
    }
    'status' {
        if ($tracked) { Write-Output "Index setup is running (PID $($tracked.Id))." }
        else { Write-Output 'Index setup is not running. Check logs and run workflow check to confirm completion.' }
        if (Test-Path -LiteralPath $logPath) { Get-Content -LiteralPath $logPath -Tail 5 }
        if (Test-Path -LiteralPath $errorPath) { Get-Content -LiteralPath $errorPath -Tail 5 }
    }
    'logs' { Get-Content -LiteralPath $logPath -Tail 15 -Wait }
    'stop' {
        if (-not $tracked) { Write-Output 'No tracked index process is running.'; break }
        $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($tracked.Id)"
        foreach ($child in $children) {
            if ($child.Name -eq 'python.exe' -and $child.CommandLine -match 'src\.workflow\s+setup') {
                Stop-Process -Id $child.ProcessId -ErrorAction SilentlyContinue
            }
        }
        Stop-Process -Id $tracked.Id -ErrorAction SilentlyContinue
        Write-Output 'Index setup stopped. A later start safely upserts the same chunk IDs.'
    }
}
