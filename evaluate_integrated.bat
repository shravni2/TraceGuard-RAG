@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Run setup.bat first.
 exit /b 1
)
if not exist results\vae\weights.npz (
 echo Run train_vae.bat first.
 exit /b 1
)
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
.venv\Scripts\python.exe -m scripts.evaluate_integrated --dense %*
if errorlevel 1 (
 echo Evaluation failed. Review the error above. Try the manual BM25-only command in README_CONSOLIDATED.md if dense embeddings are unavailable.
 exit /b 1
)
echo Integrated evaluation finished. Open Evaluation in the application.
