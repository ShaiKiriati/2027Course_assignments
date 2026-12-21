@echo off
setlocal
cd /d "%~dp0"
echo Installing Read4D 2.2 (Qt desktop interface)...
if not exist "requirements_v2.2.txt" goto missing
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if errorlevel 1 (
        python -m venv .venv || goto fail
    ) else (
        py -3 -m venv .venv || goto fail
    )
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements_v2.2.txt || goto fail
".venv\Scripts\python.exe" -c "import numpy, h5py, hdf5plugin, psutil; from PySide6 import QtCore, QtGui, QtWidgets" || goto fail
echo.
echo Installation successful. Double-click run_read4D.bat to start.
pause
exit /b 0
:missing
echo requirements_v2.2.txt not found. Keep this file in the Read4D folder.
pause
exit /b 1
:fail
echo.
echo Installation failed. Check the errors above. Python 3.10-3.13 64-bit is recommended.
pause
exit /b 1
