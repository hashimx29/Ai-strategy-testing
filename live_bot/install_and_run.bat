@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   CHAMPION_V6 Live MT5 Bot - Isolated Installer ^& Launcher
echo ============================================================
echo.

rem Find a working Python 3.11+ interpreter (handles py launcher & ignores MS Store stub)
set "SYS_PY="
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "SYS_PY=python"
) else (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
    if not errorlevel 1 (
        set "SYS_PY=py -3"
    )
)

if "%SYS_PY%"=="" (
    echo [ERROR] Python 3.11+ 64-bit was not found on PATH.
    echo         Please install Python 3.11 or 3.12 64-bit from python.org
    echo         and check "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo [OK] Using interpreter: %SYS_PY%

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating isolated virtual environment inside live_bot\.venv ...
    %SYS_PY% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Virtual environment live_bot\.venv already exists.
)

echo [2/3] Installing dependencies inside live_bot\.venv ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed. See output above.
    pause
    exit /b 1
)

if not exist "config\config.yaml" (
    echo [3/3] Creating default config\config.yaml from config.example.yaml - DRY-RUN mode...
    copy "config\config.example.yaml" "config\config.yaml" >nul
) else (
    echo [3/3] Using existing config\config.yaml.
)

echo.
echo [OK] Environment ready. Starting watchdog...
call "%~dp0run_watchdog.bat"
pause
