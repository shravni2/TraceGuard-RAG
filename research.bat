@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m scripts.benchmark --cases 60 || goto fail
.venv\Scripts\python.exe -m scripts.evaluate || goto fail
.venv\Scripts\python.exe -m scripts.analyze || goto fail
echo Results are in results. For generation experiments see README.md.
pause
exit /b 0
:fail
echo Research pipeline stopped. Review the error above.
pause
exit /b 1
