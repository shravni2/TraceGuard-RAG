@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Run setup.bat first.
 exit /b 1
)
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
.venv\Scripts\python.exe -m scripts.evaluate_integrated --dense --generate-cases 4 %*
if errorlevel 1 (
 echo Evaluation stopped. Review the error above.
 exit /b 1
)
echo Qwen pilot and integrated results saved in results\integrated.
