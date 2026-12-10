@echo off
rem Start AISnowVRC with the project's main virtual environment.
setlocal
set TMP=%~dp0.tmp
set TEMP=%TMP%
if not exist "%TMP%" mkdir "%TMP%"
cd /d "%~dp0"
if not exist config.yml (
  echo config.yml not found, copying config.example.yml
  copy /y config.example.yml config.yml >nul
)
".venv\Scripts\python.exe" snow.py %*
endlocal
