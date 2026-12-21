@echo off
setlocal
cd /d "%~dp0"
echo Installing Read4D...
if not exist "requirements.txt" goto missing
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if errorlevel 1 (
        python -m venv .venv || goto fail
    ) else (
        py -3 -m venv .venv || goto fail
    )
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" -c "import tkinter, numpy, h5py, hdf5plugin, matplotlib" || goto fail
echo.
echo Installation successful. Double-click run_read4D.bat to start.
pause
exit /b 0
:missing
echo requirements.txt not found. Keep this file in the Read4D folder.
pause
exit /b 1
:fail
echo.
echo Installation failed. Check the errors above and ensure Python 3 with Tkinter is installed.
pause
exit /b 1
