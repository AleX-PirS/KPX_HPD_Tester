@echo off
setlocal
cd /d "%~dp0"
if defined KPX_V071_PYTHON goto check
if exist ".venv-v071\Scripts\python.exe" (
    set "KPX_V071_PYTHON=.venv-v071\Scripts\python.exe"
    goto check
)
where py >nul 2>nul
if errorlevel 1 (
    set "KPX_V071_PYTHON=python"
) else (
    set "KPX_V071_PYTHON=py"
)
:check
"%KPX_V071_PYTHON%" -c "import PyQt6.QtWidgets, numpy, pandas, matplotlib, psutil, pyvisa" >nul 2>nul
if not errorlevel 1 goto launch
"%KPX_V071_PYTHON%" --version >nul 2>nul
if errorlevel 1 goto failed
if not exist ".venv-v071\Scripts\python.exe" (
    "%KPX_V071_PYTHON%" -m venv ".venv-v071"
    if errorlevel 1 goto failed
)
set "KPX_V071_PYTHON=.venv-v071\Scripts\python.exe"
echo Installing KPX runtime dependencies...
"%KPX_V071_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:launch
"%KPX_V071_PYTHON%" run_hardware_control_v071.py
if not errorlevel 1 exit /b 0
:failed
echo.
echo KPX v07.1 could not start. See FIRST_RUN_WINDOWS_v071.md.
pause
exit /b 1
