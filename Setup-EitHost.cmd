@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup-eithost.ps1"
set "returnCode=%ERRORLEVEL%"
echo.
if "%returnCode%"=="0" (
    echo Setup complete. See docs\start.html for the EitHost settings.
) else (
    echo Setup stopped. See the error above. No EitHost settings were changed.
)
pause
exit /b %returnCode%
