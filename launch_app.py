@echo off
chcp 65001 >nul 2>&1
title JH Business Analysis Tool

echo ==================================================
echo   JH Business Analysis Tool
echo   Kumoh National Institute of Technology
echo ==================================================
echo.

REM --- Find Python ---
set PYTHON_CMD=
where python3 >nul 2>&1 && set PYTHON_CMD=python3
if "%PYTHON_CMD%"=="" where python >nul 2>&1 && set PYTHON_CMD=python
if "%PYTHON_CMD%"=="" (
    echo [ERROR] Python not found. Please install Python 3.9+
    echo         https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [INFO] Using: %PYTHON_CMD%
%PYTHON_CMD% --version
echo.

REM --- Install dependencies ---
echo [INFO] Installing dependencies...
%PYTHON_CMD% -m pip install --upgrade pip >nul 2>&1
%PYTHON_CMD% -m pip install -r "%~dp0requirements.txt" --quiet
if errorlevel 1 (
    echo [WARN] Some packages may have failed. Trying individually...
    for /F "tokens=*" %%p in (%~dp0requirements.txt) do (
        %PYTHON_CMD% -m pip install %%p --quiet 2>nul
    )
)
echo [OK] Dependencies installed.
echo.

REM --- Launch app ---
echo [INFO] Starting JH Business Analysis Tool...
echo [INFO] Browser will open automatically.
echo [INFO] To stop, close this window or press Ctrl+C.
echo.
%PYTHON_CMD% "%~dp0launch_app.py"

pause
