@echo off
setlocal

echo =====================================================================
echo  Surface Defect Detection - Model Inference Launcher
echo =====================================================================
echo.

cd /d "%~dp0"

REM 1. Locate Python in local venv
if exist "venv\Scripts\python.exe" (
    set "PY_EXE=venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

REM 2. Locate trained weights
REM Updated to defect_opt_iter2 (best real-world F1-score: 0.77, 88% chip recall, 77% scratch recall)
set "WEIGHTS=runs\defect_opt_iter2\weights\best.pt"

if not exist "%WEIGHTS%" (
    echo [ERROR] Model weights not found at %WEIGHTS%
    pause
    exit /b 1
)

echo [INFO] Python: %PY_EXE%
echo [INFO] Weights: %WEIGHTS%
echo.

REM 3. If file/folder passed as argument or drag-and-drop
if not "%~1"=="" (
    echo [INFO] Running high-accuracy tiled inference on: "%~1"
    "%PY_EXE%" scripts\infer.py --weights "%WEIGHTS%" --source "%~1" --tiled --overlap 250 --conf 0.35 --chip-conf 0.60 --min-chip-size 20 --save
    echo.
    echo Saved to: runs\detect\predict
    pause
    exit /b 0
)

REM 4. Interactive menu
echo Select inference target:
echo   [1] Validation set (dataset\images\val)
echo   [2] Raw photos (..\raw_photos\Group_A) - Tiled 1024px
echo   [3] Live Camera feed (Real-Time Inspection Window)
echo   [4] Enter a custom path
echo.
set "CHOICE=2"
set /p "CHOICE=Enter choice (1-4) [default 2]: "

if "%CHOICE%"=="1" (
    "%PY_EXE%" scripts\infer.py --weights "%WEIGHTS%" --source dataset\images\val --tiled --overlap 250 --conf 0.35 --chip-conf 0.60 --min-chip-size 20 --save
)
if "%CHOICE%"=="2" (
    "%PY_EXE%" scripts\infer.py --weights "%WEIGHTS%" --source ..\raw_photos\Group_A --tiled --overlap 250 --conf 0.35 --chip-conf 0.60 --min-chip-size 20 --save
)
if "%CHOICE%"=="3" (
    set "CAM_IDX=0"
    set /p "CAM_IDX=Enter camera index (0 for webcam/default, 1 for external, or stream URL) [default 0]: "
    echo.
    echo [INFO] Starting Live Inspection... Press 'q' or 'ESC' in the window to stop.
    "%PY_EXE%" scripts\infer.py --weights "%WEIGHTS%" --source %CAM_IDX% --conf 0.35 --chip-conf 0.60 --min-chip-size 20
)
if "%CHOICE%"=="4" (
    set "CUSTOM_PATH="
    set /p "CUSTOM_PATH=Enter image or folder path: "
    "%PY_EXE%" scripts\infer.py --weights "%WEIGHTS%" --source "%CUSTOM_PATH%" --tiled --overlap 250 --conf 0.35 --chip-conf 0.60 --min-chip-size 20 --save
)

echo.
echo =====================================================================
echo  Inference finished!
echo =====================================================================
pause
