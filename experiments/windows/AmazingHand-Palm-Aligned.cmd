@echo off
cd /d "%~dp0..\.."
set PYTHONUTF8=1
set OMP_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=1
set YOLO_CONFIG_DIR=%CD%\.yolo
set YOLO_OFFLINE=true
".venv\Scripts\python.exe" launch.py grip_sway_aligned %*
if errorlevel 1 pause