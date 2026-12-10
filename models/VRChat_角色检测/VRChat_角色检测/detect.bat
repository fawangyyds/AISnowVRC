@echo off
cd /d "%~dp0"
if "%~1"=="" (
 python predict.py
) else (
 python predict.py "%~1"
)
pause
