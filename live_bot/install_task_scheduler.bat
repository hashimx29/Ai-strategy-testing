@echo off
setlocal
cd /d "%~dp0"

set "TASK_NAME=ChampionV6_MT5_Bot"
set "WATCHDOG=%~dp0run_watchdog.bat"

echo Registering Windows Task Scheduler entry "%TASK_NAME%" at user logon...
schtasks /create /tn "%TASK_NAME%" /tr "\"%WATCHDOG%\"" /sc onlogon /rl limited /f
if errorlevel 1 (
    echo [ERROR] Failed to register scheduled task. Try running as Administrator.
    pause
    exit /b 1
)
echo [OK] Scheduled task "%TASK_NAME%" registered.
echo To remove later: schtasks /delete /tn "%TASK_NAME%" /f
pause
