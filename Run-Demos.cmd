@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist "runtime\win64\python.exe" (
  "runtime\win64\python.exe" -B -X utf8 -u "examples\api\demo.py" --open
) else (
  echo Please use the extracted Windows CPU package or install the SDK first.
  echo See docs\manual.html and docs\API.md.
  popd
  pause
  exit /b 1
)
set "code=%ERRORLEVEL%"
if not "%code%"=="0" pause
popd
exit /b %code%
