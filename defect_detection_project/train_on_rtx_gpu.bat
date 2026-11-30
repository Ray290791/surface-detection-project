@echo off
setlocal enabledelayedexpansion

title Surface Defect Detection - Live Training Window
echo =====================================================================
echo  Surface Defect Detection - RTX GPU High-Accuracy Training Launcher
echo =====================================================================
echo.

cd /d "%~dp0"

REM 1. Locate Python executable (check local venv first, then system python)
if exist "venv\Scripts\python.exe" (
    set "PY_EXE=venv\Scripts\python.exe"
    echo [INFO] Using project virtual environment: venv\Scripts\python.exe
) else (
    set "PY_EXE=python"
    echo [INFO] Using system Python
)

REM 2. Check Python & PyTorch CUDA status
echo [INFO] Checking PyTorch and CUDA availability...
%PY_EXE% -c "import torch; print('  PyTorch Version:', torch.__version__); print('  CUDA Available :', torch.cuda.is_available()); print('  Device Name    :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
if errorlevel 1 (
    echo [ERROR] Failed to run Python. Make sure Python and dependencies are installed.
    pause
    exit /b 1
)

echo.
echo =====================================================================
echo  Starting Training (1024px Resolution, AdamW, Cosine LR, RAM Cached)
echo =====================================================================
echo.

REM 3. If arguments were passed via CLI, run directly
if not "%~1"=="" (
    echo [INFO] Running with custom arguments: %*
    %PY_EXE% scripts/train.py --preset high_accuracy %*
    goto :finished
)

REM 4. Interactive menu when double-clicked with no arguments
echo Select training mode:
echo   [1] Fine-tune from Champion Model (defect_opt_iter2) - 40 epochs [Recommended]
echo   [2] Full training from pretrained YOLOv8 Medium (yolov8m.pt) - 70 epochs
echo   [3] Fast sanity check (yolov8n.pt, 640px) - 5 epochs
echo.
set "CHOICE=1"
set /p "CHOICE=Enter choice (1-3) [default 1]: "

if "%CHOICE%"=="1" (
    echo.
    echo [INFO] Fine-tuning from defect_opt_iter2...
    %PY_EXE% scripts/train.py --model runs/defect_opt_iter2/weights/best.pt --epochs 40 --batch 8 --imgsz 1024 --name defect_opt_iter4
)
if "%CHOICE%"=="2" (
    echo.
    echo [INFO] Training full 70-epoch model from yolov8m.pt...
    %PY_EXE% scripts/train.py --model yolov8m.pt --epochs 70 --batch 8 --imgsz 1024 --name defect_opt_full
)
if "%CHOICE%"=="3" (
    echo.
    echo [INFO] Running fast 5-epoch sanity run...
    %PY_EXE% scripts/train.py --model yolov8n.pt --epochs 5 --imgsz 640 --name defect_sanity
)

:finished
echo.
echo =====================================================================
echo  Training session finished!
echo =====================================================================
pause
