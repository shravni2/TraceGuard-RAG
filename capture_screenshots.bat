@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Run setup.bat before capturing screenshots.
 exit /b 1
)
.venv\Scripts\python.exe -c "import playwright" >nul 2>&1
if errorlevel 1 (
 echo Installing optional local screenshot dependency...
 .venv\Scripts\python.exe -m pip install "playwright>=1.49,<2" || exit /b 1
)
.venv\Scripts\python.exe -m scripts.capture_readme_screenshots %*
if errorlevel 1 (
 echo If automated capture is unavailable, run capture_screenshots.bat --manual.
 echo See docs\SCREENSHOTS.md for manual capture instructions.
 exit /b 1
)
echo Review docs\screenshots before publishing.
