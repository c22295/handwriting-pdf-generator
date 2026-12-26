@echo off
setlocal
chcp 65001 >nul
title Handwriting PDF Generator (Portable)
cd /d "%~dp0"

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY_EXE="

if exist "%~dp0portable_python\python.exe" set "PY_EXE=%~dp0portable_python\python.exe"
if not defined PY_EXE if exist "%~dp0.venv\Scripts\python.exe" set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not defined PY_EXE goto :missing

"%PY_EXE%" "%~dp0launcher.py"
echo.
echo [Info] Server stopped.
pause
exit /b 0

:missing
echo [Error] portable_python\python.exe not found. Please copy the entire folder.
pause
exit /b 1
