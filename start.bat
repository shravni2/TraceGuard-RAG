@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Run setup.bat first.
 pause
 exit /b 1
)
if exist pages\1_VAE_Lab.py if not exist pages\1_VAE_Lab.py.bak move /Y pages\1_VAE_Lab.py pages\1_VAE_Lab.py.bak >nul
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
pause
