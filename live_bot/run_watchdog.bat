@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "LOCK_FILE=%~dp0locks\DD_HARD_LOCK.lock"
set "PY_EXE=%~dp0.venv\Scripts\python.exe"

if not exist "%PY_EXE%" (
    echo [ERROR] Virtual environment missing. Run install_and_run.bat first.
    pause
    exit /b 1
)

:LOOP
if exist "%LOCK_FILE%" (
    echo.
    echo ====================================================================
    echo   [HARD LOCK ACTIVE] Bot startup REFUSED!
    echo   Lock file exists: %LOCK_FILE%
    echo   Contents:
    type "%LOCK_FILE%"
    echo.
    echo   You MUST manually review and delete the lock file to resume.
    echo ====================================================================
    pause
    exit /b 42
)

echo [%date% %time%] Launching CHAMPION_V6 MT5 Bot...
"%PY_EXE%" -m src.bot_main --config "%~dp0config\config.yaml"
set "EXIT_CODE=%ERRORLEVEL%"

if exist "%LOCK_FILE%" (
    echo.
    echo [HARD LOCK TRIGGERED] Bot exited with hard drawdown lock. Not restarting.
    type "%LOCK_FILE%"
    pause
    exit /b 42
)

if "%EXIT_CODE%"=="0" (
    echo [%date% %time%] Bot exited cleanly with code 0. Watchdog stopping.
    exit /b 0
)

if "%EXIT_CODE%"=="42" (
    echo [%date% %time%] Hard lock exit code 42. Watchdog stopping.
    pause
    exit /b 42
)

echo [%date% %time%] Bot exited with code %EXIT_CODE%. Restarting in 10 seconds...
timeout /t 10 /nobreak >nul
goto LOOP
