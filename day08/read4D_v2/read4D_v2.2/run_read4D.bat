@echo off
setlocal
cd /d "%~dp0"
if not exist "read4D_v2.2.py" (
    echo read4D_v2.2.py not found. Keep this file in the Read4D folder.
    pause
    exit /b 1
)
if not exist ".venv\Scripts\pythonw.exe" goto install
".venv\Scripts\python.exe" -c "import numpy, h5py, hdf5plugin, psutil; from PySide6 import QtCore, QtGui, QtWidgets" >nul 2>&1
if errorlevel 1 goto install
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0read4D_v2.2.py" %*
exit /b 0
:install
echo Read4D 2.2 dependencies are missing. Double-click install.bat first.
pause
exit /b 1
