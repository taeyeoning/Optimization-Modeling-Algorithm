@echo off
chcp 65001 >nul
cd /d "%~dp0"
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
python -u run_experiment2_parallel.py --workers 5 --episodes 12000 --max-hours-per-run 0 --eval-every 500 --out results_exp2_12k
pause
