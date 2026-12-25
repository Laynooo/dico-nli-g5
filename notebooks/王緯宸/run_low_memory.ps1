param([string]$PythonScript)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if (-not $PythonScript) { $PythonScript = Join-Path $PSScriptRoot 'run_seq2seq_full.py' }
$pythonExe = (Resolve-Path (Join-Path $repoRoot '../.venv/Scripts/python.exe')).Path
$logFolder = Join-Path $repoRoot 'outputs/wang_memory_monitor'
New-Item -ItemType Directory -Force -Path $logFolder | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$stdoutLog = Join-Path $logFolder "$stamp.stdout.log"
$stderrLog = Join-Path $logFolder "$stamp.stderr.log"
$env:HF_HOME = Join-Path $repoRoot 'outputs/hf_cache'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$child = Start-Process -FilePath $pythonExe -ArgumentList @('"' + $PythonScript + '"') -WorkingDirectory $repoRoot `
    -WindowStyle Hidden -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru
$null = $child.Handle # Retain the process handle so Windows PowerShell preserves ExitCode.
$lastLine = 0
$lastReclaim = (Get-Date).AddMinutes(-1)
try {
    while (-not $child.HasExited) {
        $available = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
        if ($available -lt 6 -and ((Get-Date)-$lastReclaim).TotalSeconds -ge 20) {
            $memoryLines = & wsl -d Ubuntu-24.04 -- cat /proc/meminfo
            $cachedLine = $memoryLines | Where-Object { $_ -match '^Cached:' }
            $cachedGiB = [double]([regex]::Match($cachedLine, '\d+').Value) / 1MB
            if ($cachedGiB -gt 2) {
                Write-Output ("[RAM] available={0:N1}GiB; reclaiming WSL file cache={1:N1}GiB" -f $available,$cachedGiB)
                & wsl -d Ubuntu-24.04 -u root -- sh -lc 'sync; echo 3 > /proc/sys/vm/drop_caches'
                if ($LASTEXITCODE -ne 0) { throw 'WSL cache reclaim failed' }
                $lastReclaim = Get-Date
            }
        }
        if (Test-Path -LiteralPath $stdoutLog) {
            $lines = @(Get-Content -LiteralPath $stdoutLog -Encoding utf8)
            if ($lines.Count -gt $lastLine) {
                $lines[$lastLine..($lines.Count-1)] | Write-Output
                $lastLine = $lines.Count
            }
        }
        Start-Sleep -Seconds 5
        $child.Refresh()
    }
    $child.WaitForExit()
    $lines = @(Get-Content -LiteralPath $stdoutLog -Encoding utf8)
    if ($lines.Count -gt $lastLine) { $lines[$lastLine..($lines.Count-1)] | Write-Output }
    Get-Content -LiteralPath $stderrLog -Encoding utf8 | Write-Output
    if ($child.ExitCode -ne 0) { throw "Training stopped (exit $($child.ExitCode)); progress checkpoints retained" }
    Write-Output '[OK] Low-memory run completed'
} finally {
    if (-not $child.HasExited) {
        Write-Output '[RAM] Monitor stopped; stopping only its own training process tree'
        & taskkill /PID $child.Id /T /F | Out-Null
    }
    $child.Dispose()
}
