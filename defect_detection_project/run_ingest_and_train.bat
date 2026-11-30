@echo off
setlocal

title Surface Defect Detection - Ingest and Train Window
echo =====================================================================
echo  Surface Defect Detection - 1-Click Ingestion and Training
echo =====================================================================
echo.

cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    set "PY_EXE=venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

echo [STEP 1/2] Ingesting verified new photos from raw_photos\new_captures...
"%PY_EXE%" scripts\ingest_new_photos.py --source ..\raw_photos\new_captures

if errorlevel 1 (
    echo [ERROR] Ingestion failed. Check the error above.
    pause
    exit /b 1
)

echo.
echo =====================================================================
echo [STEP 2/2] Launching High-Accuracy Retraining on RTX GPU...
echo =====================================================================
echo.

"%PY_EXE%" scripts\train.py --model runs\defect_opt_iter2\weights\best.pt --epochs 40 --batch 8 --imgsz 1024 --name defect_opt_iter4

echo.
echo =====================================================================
echo  Ingestion and Retraining Complete!
echo =====================================================================
pause

