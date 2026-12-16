@echo off
setlocal
cd /d "%~dp0"
echo [1/5] Checking Python 3.11 or 3.12...
set "PY_CMD="
py -3.11 -c "import sys" >nul 2>&1 && set "PY_CMD=py -3.11"
if not defined PY_CMD py -3.12 -c "import sys" >nul 2>&1 && set "PY_CMD=py -3.12"
if not defined PY_CMD (
  echo Install Python 3.11 or 3.12 from https://www.python.org/downloads/windows/ with the launcher enabled.
  goto fail
)
if not exist .venv\Scripts\python.exe %PY_CMD% -m venv .venv || goto fail
set "PY=.venv\Scripts\python.exe"
echo [2/5] Installing dependencies...
"%PY%" -m pip install --upgrade pip || goto fail
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto fail
"%PY%" -m pip install -r requirements.txt || goto fail
echo [3/5] Downloading and indexing real WitFoo data...
"%PY%" -m scripts.prepare --cases 1200 || goto fail
echo [4/5] Checking Ollama...
where ollama >nul 2>&1
if errorlevel 1 (
  echo Ollama was not found on PATH. Install https://ollama.com/download/windows then reopen Command Prompt and run setup.bat again.
  echo Evidence browsing and retrieval-only mode will work without Ollama.
  goto finish
)
ollama pull qwen2.5:3b-instruct || goto fail
:finish
echo [5/5] Setup complete. Run start.bat to launch the application.
pause
exit /b 0
:fail
echo Setup stopped. Read the error above and README.md, then rerun setup.bat.
pause
exit /b 1
