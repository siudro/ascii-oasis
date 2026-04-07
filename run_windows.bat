@echo off
title واحة الابتكار — ASCII Camera
color 06

echo.
echo  ============================================
echo    واحة الابتكار   ASCII ART CAMERA
echo  ============================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python not found.
    echo  Install Python 3.10+ from https://python.org
    pause
    exit /b 1
)

:: Install / upgrade dependencies silently
echo  Checking dependencies...
pip install -r requirements.txt -q
if errorlevel 1 (
    echo  Retrying with --break-system-packages...
    pip install -r requirements.txt -q --break-system-packages
)

echo  Starting server...
echo  Browser will open automatically at http://localhost:5000
echo.

:: Open browser after 2 s in background
start /min "" cmd /c "timeout /t 2 /nobreak >nul && start http://localhost:5000"

:: Run app
python app.py

pause
