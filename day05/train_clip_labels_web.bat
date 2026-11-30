@echo off
rem Starts the CLIP label-training interface with a visible console and saved log.
rem Keep this file in the same folder as hidden_objects_web.py and its model modules.
setlocal
set "ENV_NAME=web-obj-game"
set "PYEXE="
set "LOG=%~dp0train_clip_labels_web.log"

rem If conda is installed somewhere unusual, put the full path to the environment's python.exe here:
rem set "PYEXE=C:\path\to\envs\web-obj-game\python.exe"

if not defined PYEXE (
  for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\mambaforge" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3") do (
    if exist "%%~D\envs\%ENV_NAME%\python.exe" if not defined PYEXE set "PYEXE=%%~D\envs\%ENV_NAME%\python.exe"
  )
)

if not defined PYEXE (
  echo Could not find the conda environment "%ENV_NAME%".
  echo Open an Anaconda Prompt, type:  conda activate %ENV_NAME%
  echo then type:  where python
  echo and put the first path it prints into the PYEXE line near the top of this file.
  pause
  exit /b 1
)

echo CLIP label-training log: "%LOG%"
echo --- New run: %DATE% %TIME% --->>"%LOG%"
"%PYEXE%" -u "%~dp0hidden_objects_web.py" --training --port 5001>>"%LOG%" 2>&1
set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo === CLIP label-training stopped (exit code %EXIT_CODE%) ===
type "%LOG%" | more
echo.
echo The complete output was saved to:
echo "%LOG%"
pause
