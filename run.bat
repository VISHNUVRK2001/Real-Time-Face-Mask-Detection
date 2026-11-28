@echo off
cd /d "%~dp0"
echo ========================================================
echo       Real-Time Face Mask Detection System
echo ========================================================
echo.
echo Activating Python 3.11 virtual environment...
if exist ".venv\Scripts\python.exe" (
    echo Starting web application at http://127.0.0.1:5000 ...
    ".venv\Scripts\python.exe" run.py
) else (
    echo [ERROR] Virtual environment not found in .venv.
    echo Please make sure the virtual environment exists.
)
pause
