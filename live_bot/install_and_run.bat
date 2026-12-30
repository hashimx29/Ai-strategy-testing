@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   CHAMPION_V6 Live MT5 Bot - Isolated Installer & Launcher
echo ============================================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11+ not found on PATH. Please install Python 3.11+ (64-bit).
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating isolated virtual environment inside live_bot\.venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
)

echo [2/3] Verifying/installing dependencies inside live_bot\.venv ...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

if not exist "config\config.yaml" (
    echo [3/3] Creating default config\config.yaml from config.example.yaml (DRY-RUN mode)...
    copy "config\config.example.yaml" "config\config.yaml" >nul
)

echo [OK] Environment ready. Starting watchdog...
call "%~dp0run_watchdog.bat"
