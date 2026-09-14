[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$StartDependencies,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$repoRoot = $PSScriptRoot
$pythonPath = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'The local .venv is missing. Follow README Local Development first.'
}

# Read literal OUTREACH values without evaluating commands or printing secrets.
$envPath = Join-Path $repoRoot '.env'
if (Test-Path -LiteralPath $envPath) {
    foreach ($line in Get-Content -LiteralPath $envPath) {
        if ($line -match '^\s*(OUTREACH_[A-Z0-9_]+)\s*=(.*)$') {
            $key = $Matches[1]
            $value = $Matches[2].Trim()
            if ($value.Length -ge 2 -and (($value.StartsWith('"') -and $value.EndsWith('"')) -or ($value.StartsWith("'") -and $value.EndsWith("'")))) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            if ($null -eq [Environment]::GetEnvironmentVariable($key, 'Process')) {
                [Environment]::SetEnvironmentVariable($key, $value, 'Process')
            }
        }
    }
}

function Test-HttpReady([string]$Url) {
    try { $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2; return ($response.StatusCode -eq 200) }
    catch { return $false }
}

function Test-DockerReady {
    # Windows PowerShell 5.1 treats native stderr as an error even when redirected.
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'SilentlyContinue'
        & docker info *> $null
        return ($LASTEXITCODE -eq 0)
    } finally { $ErrorActionPreference = $previousPreference }
}

Push-Location -LiteralPath $repoRoot
try {
    $settingsJson = & $pythonPath -c 'import json; from dataclasses import asdict; from outreach_mvp.config import load_config; print(json.dumps(asdict(load_config())))'
    if ($LASTEXITCODE -ne 0) { throw 'Application configuration failed to load.' }
    $settings = $settingsJson | ConvertFrom-Json
    $dockerReady = $false
    if (Get-Command docker -ErrorAction SilentlyContinue) {
        $dockerReady = Test-DockerReady
        if (-not $dockerReady -and $StartDependencies -and -not $CheckOnly) {
            $desktopPath = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
            if (Test-Path -LiteralPath $desktopPath) {
                Start-Process -FilePath $desktopPath -WindowStyle Hidden
                for ($attempt = 0; $attempt -lt 30; $attempt++) {
                    Start-Sleep -Seconds 1
                    if (Test-DockerReady) { $dockerReady = $true; break }
                }
            }
        }
    }
    if ($dockerReady) {
        Write-Output 'Docker: ready'
        if ($StartDependencies -and -not $CheckOnly) {
            $containers = & docker ps -a --format '{{.Names}}|{{.Image}}|{{.State}}'
            foreach ($container in $containers) {
                $parts = $container -split '\|'
                if ($parts.Count -eq 3 -and $parts[1] -match '(n8nio/n8n|searxng/searxng)' -and $parts[2] -eq 'exited') {
                    & docker start $parts[0] | Out-Null
                }
            }
        }
    } else { Write-Warning 'Docker Desktop is stopped or unavailable. Existing n8n/SearXNG containers cannot run. Use -StartDependencies after Docker is installed.' }

    $ollamaReady = Test-HttpReady ($settings.ollama_url.TrimEnd('/') + '/api/tags')
    if (-not $ollamaReady -and $StartDependencies -and -not $CheckOnly) {
        $ollamaCommand = Get-Command ollama.exe -ErrorAction SilentlyContinue
        if ($ollamaCommand) { Start-Process -FilePath $ollamaCommand.Source -ArgumentList 'serve' -WindowStyle Hidden }
    }
    foreach ($service in @(
        @{Name='Ollama'; Url=($settings.ollama_url.TrimEnd('/') + '/api/tags')},
        @{Name='SearXNG'; Url=($settings.searxng_url.TrimEnd('/') + '/')},
        @{Name='n8n'; Url=($settings.n8n_url.TrimEnd('/') + '/healthz')}
    )) {
        $state = if (Test-HttpReady $service.Url) { 'ready' } else { 'offline' }
        Write-Output ($service.Name + ': ' + $state)
    }

    $browserHost = if ($settings.api_host -in @('0.0.0.0', '::', '127.0.0.1')) { 'localhost' } else { $settings.api_host }
    $baseUrl = 'http://' + $browserHost + ':' + $settings.api_port
    # Probe the bound address, avoiding localhost IPv6 fallback delays on Windows.
    $probeHost = if ($settings.api_host -eq '0.0.0.0') { '127.0.0.1' } elseif ($settings.api_host -eq '::') { '[::1]' } else { $settings.api_host }
    $probeUrl = 'http://' + $probeHost + ':' + $settings.api_port
    $apiReady = Test-HttpReady ($probeUrl + '/health')
    if (-not $apiReady -and -not $CheckOnly) {
        $listener = Get-NetTCPConnection -LocalPort $settings.api_port -State Listen -ErrorAction SilentlyContinue
        if ($listener) { throw 'The configured API port is occupied by another service. Set OUTREACH_API_PORT to an unused port.' }
        $logDirectory = Join-Path $repoRoot 'logs'
        New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
        $runScript = Join-Path $repoRoot 'scripts\run_api.py'
        Start-Process -FilePath $pythonPath -ArgumentList @('-u', ('"' + $runScript + '"')) -WorkingDirectory $repoRoot -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $logDirectory 'api.stdout.log') -RedirectStandardError (Join-Path $logDirectory 'api.stderr.log')
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            Start-Sleep -Seconds 1
            if (Test-HttpReady ($probeUrl + '/health')) { $apiReady = $true; break }
        }
    }
    Write-Output ('FastAPI: ' + $(if ($apiReady) { 'ready' } else { 'offline' }))
    if ($apiReady) {
        Write-Output ('Operator console: ' + $baseUrl + '/operator')
        if (-not $NoBrowser -and -not $CheckOnly) { Start-Process ($baseUrl + '/operator') }
    } elseif (-not $CheckOnly) { throw 'FastAPI did not become ready. Inspect logs/api.stderr.log.' }
} finally { Pop-Location }
