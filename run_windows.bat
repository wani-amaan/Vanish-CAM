@echo off
setlocal
cd /d "%~dp0"

echo [VanishCam] Checking Python environment...
where python >nul 2>nul
if errorlevel 1 (
    echo [VanishCam] Python was not found in PATH. Install Python 3.10 - 3.12 from python.org and check "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [VanishCam] Creating virtual environment...
    python -m venv .venv
)

call ".venv\Scripts\activate.bat"

echo [VanishCam] Installing/updating dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

echo [VanishCam] Checking MediaPipe models...
python setup_models.py

echo [VanishCam] Starting VanishCam...
python vanish_cam.py

pause
