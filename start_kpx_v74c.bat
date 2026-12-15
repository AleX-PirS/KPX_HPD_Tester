@echo off
setlocal
cd /d "%~dp0"
if defined KPX_V72C_PYTHON goto check
if exist ".venv-v72c\Scripts\python.exe" (
    set "KPX_V72C_PYTHON=.venv-v72c\Scripts\python.exe"
    goto check
)
where py >nul 2>nul
if errorlevel 1 (
    set "KPX_V72C_PYTHON=python"
) else (
    set "KPX_V72C_PYTHON=py"
)
:check
"%KPX_V72C_PYTHON%" -c "import PyQt6.QtWidgets, numpy, pandas, matplotlib, psutil, pyvisa" >nul 2>nul
if not errorlevel 1 goto launch
"%KPX_V72C_PYTHON%" --version >nul 2>nul
if errorlevel 1 goto failed
if not exist ".venv-v72c\Scripts\python.exe" (
    "%KPX_V72C_PYTHON%" -m venv ".venv-v72c"
    if errorlevel 1 goto failed
)
set "KPX_V72C_PYTHON=.venv-v72c\Scripts\python.exe"
echo Installing KPX runtime dependencies...
"%KPX_V72C_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:launch
"%KPX_V72C_PYTHON%" run_hardware_control_v74c.py
if not errorlevel 1 exit /b 0
:failed
echo.
echo KPX v7.4c could not start. See FIRST_RUN_WINDOWS_v74c.md.
pause
exit /b 1
