# startup.ps1 - SIH26104 Voice Integrity Verification Framework Startup
param (
    [string]$HostAddress = "0.0.0.0",
    [int]$Port = 8000,
    [switch]$NoBrowser,
    [switch]$KillExisting
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  SIH26104 - Voice Integrity Verification Framework Startup" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Ensure working directory is repo root
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir
Write-Host "[1/6] Working Directory: $ScriptDir" -ForegroundColor Green

# 2. Check Python availability
try {
    $pyVersion = python --version 2>&1
    Write-Host "[2/6] Python Environment: $pyVersion" -ForegroundColor Green
} catch {
    Write-Error "Python is not found in PATH. Please install or activate the environment."
    exit 1
}

# 3. Kill existing process on port if requested or if already in use
$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    if ($KillExisting) {
        $pid = $existing[0].OwningProcess
        $procName = (Get-Process -Id $pid -ErrorAction SilentlyContinue).ProcessName
        Write-Host "[3/6] Killing existing process on port $Port (PID: $pid, Name: $procName)..." -ForegroundColor Yellow
        Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
        $still = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        if ($still) {
            Write-Error "Failed to free port $Port. Process $($still[0].OwningProcess) still listening."
            exit 1
        }
        Write-Host "       Port $Port freed." -ForegroundColor Green
    } else {
        Write-Warning "Port $Port is already in use (PID: $($existing[0].OwningProcess))."
        Write-Warning "Run with -KillExisting to auto-kill the conflicting process."
        exit 1
    }
} else {
    Write-Host "[3/6] Port $Port is free." -ForegroundColor Green
}

# 4. Initialize Database
Write-Host "[4/6] Initializing Database (Postgres / SQLite fallback)..." -ForegroundColor Yellow
python init_db.py
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Database initialization reported an issue, continuing with fallback..."
} else {
    Write-Host "       Database initialized successfully." -ForegroundColor Green
}

# 5. Optional: check docker compose if docker is present
if (Get-Command docker -ErrorAction SilentlyContinue) {
    Write-Host "       Docker detected. Starting background infrastructure..." -ForegroundColor Yellow
    try {
        docker compose -f deploy/docker-compose.yml up -d 2>&1 | Out-Null
        Write-Host "       Docker containers started." -ForegroundColor Green
    } catch {
        Write-Warning "       Failed to start Docker containers. Falling back to local mode."
    }
} else {
    Write-Host "       Docker not detected. Using local fallbacks (SQLite + LocalFS)." -ForegroundColor Gray
}

# 6. URLs
$RootUrl = "http://localhost:$Port/"
$DocsUrl = "http://localhost:$Port/docs"

Write-Host ""
Write-Host "[5/6] Starting Cloud Server on http://${HostAddress}:${Port} ..." -ForegroundColor Green
Write-Host "       (ML model loading may take 15-30 seconds)" -ForegroundColor DarkGray
Write-Host ""
Write-Host "  Crimson Console:   $RootUrl" -ForegroundColor Magenta
Write-Host "  API Documentation: $DocsUrl" -ForegroundColor Cyan
Write-Host ""

if (-not $NoBrowser) {
    Start-Process $RootUrl
}

# 7. Start Uvicorn (foreground — blocks until Ctrl+C)
try {
    python -m uvicorn cloud.api.ws:app --host $HostAddress --port $Port
} catch {
    Write-Host ""
    Write-Host "Server stopped." -ForegroundColor Yellow
}
