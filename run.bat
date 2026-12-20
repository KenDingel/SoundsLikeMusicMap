@echo off
rem Double-click this, or drag a music folder onto it.
setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
  echo Python is not installed.
  echo Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo ffmpeg is missing. Trying to install it...
  winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
  where ffmpeg >nul 2>&1
  if errorlevel 1 (
    echo Could not install ffmpeg automatically. Install it, reopen this window, try again.
    pause
    exit /b 1
  )
)

if not exist .venv (
  echo First run. Downloading what this needs. Takes a few minutes and about 3 GB.
  python -m venv .venv
  call .venv\Scripts\activate.bat
  python -m pip install -q --upgrade pip
  nvidia-smi >nul 2>&1
  if not errorlevel 1 (
    echo NVIDIA GPU found, installing the fast version.
    python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  )
  python -m pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)

set "MUSIC=%~1"
if "%MUSIC%"=="" set /p "MUSIC=Drag your music folder into this window and press enter: "
set "MUSIC=%MUSIC:"=%"
if "%MUSIC%"=="" (
  echo No folder given.
  pause
  exit /b 1
)

python musicmap.py "%MUSIC%"
pause
