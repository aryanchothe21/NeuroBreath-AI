@echo off
title NeuroBreathe AI - Dual Clinical Diagnostics
echo =========================================================
echo       Starting NeuroBreathe AI Platform...
echo =========================================================

REM Check for virtual environment python
if exist "..\venv\Scripts\python.exe" (
    echo [Environment] Found dedicated project venv.
    "..\venv\Scripts\python.exe" run_app.py
) else if exist "..\.venv\Scripts\python.exe" (
    echo [Environment] Found root workspace venv.
    "..\.venv\Scripts\python.exe" run_app.py
) else if exist "neurobreathe-ai\ml_training\venv\Scripts\python.exe" (
    echo [Environment] Found ml_training venv.
    "neurobreathe-ai\ml_training\venv\Scripts\python.exe" run_app.py
) else (
    echo [Environment] Using system python.
    python run_app.py
)

pause
