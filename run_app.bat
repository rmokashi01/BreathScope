@echo off
cd /d "%~dp0"
echo Starting BreathScope. Your browser will open at http://localhost:8501
echo Keep this window open while you use the app. Close it to stop BreathScope.
start "" /b cmd /c "timeout /t 7 >nul & start http://localhost:8501"
python -m streamlit run app.py --server.port 8501
pause
