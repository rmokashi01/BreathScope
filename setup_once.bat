@echo off
cd /d "%~dp0"
echo Installing the Python packages BreathScope needs. This is needed only once and needs internet.
echo.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Installation failed. Check that Python 3.9 or newer is installed and that the command "python" works in Command Prompt.
  pause
  exit /b 1
)
echo.
echo Done. Now double-click run_app.bat to start BreathScope.
pause
