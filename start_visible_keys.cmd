@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m mlpiano.wide_trial %*
if errorlevel 1 pause
