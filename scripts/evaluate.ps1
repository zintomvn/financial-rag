param(
    [ValidateSet('start', 'resume', 'status', 'logs', 'stop')][string]$Action = 'status',
    [switch]$Follow,
    [ValidateSet('bge', 'qwen')][string]$Treatment = 'bge',
    [ValidateRange(1, 2147483647)][int]$Samples = 200,
    [string]$ResumeSession,
    [string]$HostNote = 'remote GPU T4 x2; retain serving bundle for this host segment',
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$variant = if ($Treatment -eq 'bge') { 'E1' } else { 'E2' }
$statePath = Join-Path $repo "artifacts/evaluate-$Treatment-process.json"
$logPath = Join-Path $repo "artifacts/evaluate-$Treatment.log"
$errorPath = Join-Path $repo "artifacts/evaluate-$Treatment-error.log"
$stopPath = Join-Path $repo "artifacts/evaluate-$Treatment-stop.request"
$sessionPath = Join-Path $repo "artifacts/evaluate-$Treatment-session.json"
if ($HostNote -match '["\r\n]') { throw 'HostNote must not contain quotes or newlines.' }
if ($Action -eq 'resume') {
    if (-not $ResumeSession) {
        if (-not (Test-Path -LiteralPath $sessionPath)) { throw 'No saved session pointer. Supply -ResumeSession with the results directory.' }
        $ResumeSession = (Get-Content -LiteralPath $sessionPath -Raw | ConvertFrom-Json).session
    }
    $Action = 'start'
}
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
        if ($tracked) { Write-Output "Evaluation is already running (PID $($tracked.Id))."; break }
        $existing = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
            $_.CommandLine -match 'src\.workflow\s+measure' -and $_.CommandLine -match 'experiment\.local\.json'
        })
        if ($existing.Count) { throw "An evaluation is already running (PID $($existing.ProcessId -join ', '))." }
        New-Item -ItemType Directory -Path (Join-Path $repo 'artifacts') -Force | Out-Null
        $python = Join-Path $repo 'financial-rag-venv/Scripts/python.exe'
        if (Test-Path -LiteralPath $stopPath) { Remove-Item -LiteralPath $stopPath }
        $arguments = @('-u', '-m', 'src.workflow', 'measure', '--config', 'configs/experiment.local.json', '--variants', 'E0', $variant, '--split', 'test', '--samples', $Samples, '--stop-file', "artifacts/evaluate-$Treatment-stop.request", '--session-file', "artifacts/evaluate-$Treatment-session.json", '--host-note', ('"' + $HostNote + '"'))
        if ($ResumeSession) {
            $resolvedSession = (Resolve-Path -LiteralPath $ResumeSession).Path
            $arguments += @('--resume', ('"' + $resolvedSession + '"'))
        }
        elseif (Test-Path -LiteralPath $sessionPath) { Remove-Item -LiteralPath $sessionPath }
        foreach ($path in @($logPath, $errorPath)) {
            if (Test-Path -LiteralPath $path) {
                Copy-Item -LiteralPath $path -Destination ($path + '.' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff') + '.bak')
            }
        }
        $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $repo -WindowStyle Hidden -RedirectStandardOutput $logPath -RedirectStandardError $errorPath -PassThru
        @{process_id=$process.Id; started_utc=$process.StartTime.ToUniversalTime().ToString('o'); checkpoint_version=1} | ConvertTo-Json | Set-Content -LiteralPath $statePath
        Write-Output "Started E0/$variant test evaluation: $Samples samples per run, 5 runs (PID $($process.Id))."
        if ($Follow) { & $PSCommandPath -Action logs -Treatment $Treatment }
    }
    'status' {
        if ($tracked) { Write-Output "Evaluation is running (PID $($tracked.Id))." }
        else { Write-Output 'Evaluation is not running. Check the logs and result manifest for completion.' }
        $config = Get-Content -LiteralPath (Join-Path $repo 'configs/experiment.local.json') -Raw | ConvertFrom-Json
        $resultsPath = Join-Path (Join-Path $repo $config.measurement.results_root) $config.experiment_id
        $session = Get-ChildItem -LiteralPath $resultsPath -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Where-Object {
            $candidateManifest = Join-Path $_.FullName 'manifest.json'
            if (Test-Path -LiteralPath $candidateManifest) {
                $candidateData = Get-Content -LiteralPath $candidateManifest -Raw | ConvertFrom-Json
                $candidateData.variants -contains $variant
            }
        } | Select-Object -First 1
        if (Test-Path -LiteralPath $sessionPath) {
            $savedSession = (Get-Content -LiteralPath $sessionPath -Raw | ConvertFrom-Json).session
            if (Test-Path -LiteralPath $savedSession) { $session = Get-Item -LiteralPath $savedSession }
        }
        if ($session) {
            $manifestPath = Join-Path $session.FullName 'manifest.json'
            if (Test-Path -LiteralPath $manifestPath) {
                $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
                Write-Output "Latest session: $($session.Name); manifest status: $($manifest.status)."
                $runsPath = Join-Path $session.FullName 'runs'
                if (Test-Path -LiteralPath $runsPath) {
                    $rawFiles = @(Get-ChildItem -LiteralPath $runsPath -Filter 'queries.jsonl' -Recurse -File)
                    $totalTraces = 0
                    foreach ($rawFile in $rawFiles) {
                        $traceCount = 0
                        $stream = [System.IO.File]::Open($rawFile.FullName, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
                        $reader = [System.IO.StreamReader]::new($stream)
                        try { while ($null -ne ($line = $reader.ReadLine())) { if ($line.Length) { $traceCount++ } } }
                        finally { $reader.Dispose() }
                        $totalTraces += $traceCount
                        $completedQueries = [math]::Floor($traceCount / $manifest.variants.Count)
                        if ($manifest.checkpoint_version -eq 1) {
                            $checkpointDir = Join-Path $rawFile.Directory.FullName 'checkpoints'
                            $completedQueries = @(Get-ChildItem -LiteralPath $checkpointDir -Filter '*.json' -File -ErrorAction SilentlyContinue).Count
                        }
                        Write-Output "$($rawFile.Directory.Parent.Name)/$($rawFile.Directory.Name): $completedQueries/$($manifest.query_ids.Count) paired queries ($traceCount raw variant records)."
                    }
                    Write-Output "Total measured variant records: $totalTraces."
                }
            }
        }
        if (Test-Path -LiteralPath $logPath) { Get-Content -LiteralPath $logPath -Tail 8 }
        if (Test-Path -LiteralPath $errorPath) { Get-Content -LiteralPath $errorPath -Tail 8 }
    }
    'logs' {
        $readers = @()
        try {
            foreach ($path in @($logPath, $errorPath)) {
                if (-not (Test-Path -LiteralPath $path)) { continue }
                Write-Output "--- $([System.IO.Path]::GetFileName($path)) ---"
                $stream = [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
                $readers += [System.IO.StreamReader]::new($stream)
            }
            if (-not $readers.Count) { Write-Output 'No evaluation logs exist yet.'; break }
            Write-Output 'Following stdout and stderr. Ctrl+C exits this viewer; evaluation continues.'
            while ($true) {
                foreach ($reader in $readers) {
                    while ($null -ne ($line = $reader.ReadLine())) { Write-Output $line }
                }
                if (-not $tracked) { break }
                $tracked.Refresh()
                if ($tracked.HasExited) {
                    foreach ($reader in $readers) {
                        while ($null -ne ($line = $reader.ReadLine())) { Write-Output $line }
                    }
                    Write-Output 'Evaluation process exited. Check status and the session manifest.'
                    break
                }
                Start-Sleep -Milliseconds 500
            }
        }
        finally { foreach ($reader in $readers) { $reader.Dispose() } }
    }
    'stop' {
        if (-not $tracked) { Write-Output 'No tracked evaluation process is running.'; break }
        if ($state.checkpoint_version -eq 1 -and -not $Force) {
            New-Item -ItemType File -Path $stopPath -Force | Out-Null
            Write-Output 'Pause requested. The current query pair/request finishes first (or reaches its timeout). Wait until status shows paused/interrupted before restarting remote GPU or resuming.'
            break
        }
        $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($tracked.Id)"
        foreach ($child in $children) {
            if ($child.Name -eq 'python.exe' -and $child.CommandLine -match 'src\.workflow\s+measure') {
                Stop-Process -Id $child.ProcessId -ErrorAction SilentlyContinue
            }
        }
        Stop-Process -Id $tracked.Id -ErrorAction SilentlyContinue
        Write-Output 'Process stopped. Only sessions created with checkpoint_version=1 can resume; an unfinished pair is rerun.'
    }
}
