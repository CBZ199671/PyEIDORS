@echo off
setlocal
if exist "%~dp0PyEIDORS.exe" (
    start "" "%~dp0PyEIDORS.exe"
    exit /b 0
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0examples\eithost\run.ps1" -Paper -Open
if errorlevel 1 (
    echo.
    echo Could not start the example. See the error above or use the Windows x64 portable package.
    pause
    exit /b 1
)
