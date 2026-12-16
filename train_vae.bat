@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Run setup.bat first.
 exit /b 1
)
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
.venv\Scripts\python.exe -m scripts.train_vae --epochs 25
if errorlevel 1 (
 echo VAE training failed. Read the error above.
 exit /b 1
)
echo VAE ready. Run evaluate_integrated.bat, then start.bat.
