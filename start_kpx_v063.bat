@echo off
setlocal
cd /d "%~dp0"
if defined KPX_V063_PYTHON goto check
if exist ".venv-v063\Scripts\python.exe" (
    set "KPX_V063_PYTHON=.venv-v063\Scripts\python.exe"
    goto check
)
where py >nul 2>nul
if errorlevel 1 (
    set "KPX_V063_PYTHON=python"
) else (
    set "KPX_V063_PYTHON=py"
)
:check
"%KPX_V063_PYTHON%" -c "import PyQt6.QtWidgets, numpy, pandas, matplotlib, psutil, pyvisa" >nul 2>nul
if not errorlevel 1 goto launch
"%KPX_V063_PYTHON%" --version >nul 2>nul
if errorlevel 1 goto failed
if not exist ".venv-v063\Scripts\python.exe" (
    "%KPX_V063_PYTHON%" -m venv ".venv-v063"
    if errorlevel 1 goto failed
)
set "KPX_V063_PYTHON=.venv-v063\Scripts\python.exe"
echo Installing KPX runtime dependencies...
"%KPX_V063_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:launch
"%KPX_V063_PYTHON%" run_hardware_control_v063.py
if not errorlevel 1 exit /b 0
:failed
echo.
echo KPX v06.3 could not start. See FIRST_RUN_WINDOWS_v06_3.md.
pause
exit /b 1
