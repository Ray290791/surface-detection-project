@echo off
REM ============================================================
REM  iter7 — Frozen-backbone fine-tune from iter2 champion
REM  Strategy: freeze first 10 backbone layers (prevent catastrophic forgetting)
REM            fine-tune detection head + neck with expanded crop+background pool
REM  Expected: F1 >= 0.84 on 16-photo 4K real-world benchmark
REM ============================================================
echo.
echo [iter7] Starting frozen-backbone fine-tune from iter2 champion...
echo   Base model  : runs\defect_opt_iter2\weights\best.pt
echo   Freeze      : 10 backbone layers
echo   LR          : 0.00015 (very conservative for fine-tune)
echo   Epochs      : 40
echo   Dataset     : 1800 train / 200 val (45 backgrounds, 423 crops)
echo.

cd /d "%~dp0"

defect_detection_project\venv\Scripts\python.exe defect_detection_project\scripts\train.py ^
    --model runs\defect_opt_iter2\weights\best.pt ^
    --epochs 40 ^
    --batch 8 ^
    --imgsz 1024 ^
    --lr0 0.00015 ^
    --lrf 0.05 ^
    --cls 1.5 ^
    --freeze 10 ^
    --patience 20 ^
    --name defect_opt_iter7

echo.
echo [iter7] Training complete. Running real-world benchmark...
echo.

defect_detection_project\venv\Scripts\python.exe defect_detection_project\scripts\evaluate_real_world.py ^
    --weights defect_detection_project\runs\defect_opt_iter7\weights\best.pt ^
    --calibrated

pause
