@echo off
setlocal
cd /d "%~dp0"
if defined KPX_V10_PYTHON goto launch
if exist ".venv-v10\Scripts\python.exe" (
    set "KPX_V10_PYTHON=.venv-v10\Scripts\python.exe"
    goto launch
)
where py >nul 2>nul
if errorlevel 1 (
    set "KPX_V10_PYTHON=python"
) else (
    set "KPX_V10_PYTHON=py"
)
:launch
"%KPX_V10_PYTHON%" run_campaign_monitor.py %*
exit /b %errorlevel%
