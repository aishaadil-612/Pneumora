@echo off
setlocal
echo Running Pneumora CD_READY automated build...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_cd.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Build failed with exit code %ERRORLEVEL%.
    pause
    exit /b %ERRORLEVEL%
)
echo.
echo Build completed successfully! Output is in CD_READY\
pause
