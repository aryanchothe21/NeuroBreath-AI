@echo off
title NeuroBreathe AI - Clinical Platform Launcher
echo =========================================================
echo       Starting NeuroBreathe AI Clinical Platform...
echo =========================================================

cd /d "%~dp0Capstone_project-main\neurobreath-detection\neurobreathe-ai" 2>nul || cd /d "%~dp0neurobreath-detection\neurobreathe-ai" 2>nul

if exist "..\venv\Scripts\python.exe" (
    echo [Environment] Found dedicated project venv.
    "..\venv\Scripts\python.exe" run_app.py
) else if exist "..\.venv\Scripts\python.exe" (
    echo [Environment] Found workspace venv.
    "..\.venv\Scripts\python.exe" run_app.py
) else (
    echo [Environment] Using system python.
    python run_app.py
)

pause
