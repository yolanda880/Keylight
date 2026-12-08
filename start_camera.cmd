@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m mlpiano.trial --monitor %*
if errorlevel 1 pause
