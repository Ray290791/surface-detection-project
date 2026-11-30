@echo off
title Surface Defect Detection — Live Demo
color 0A

echo.
echo  ===================================================================
echo   SURFACE DEFECT DETECTION SYSTEM — LIVE DEMO
echo   YOLOv8m  ^|  Real-World F1 = 0.822  ^|  RTX 5080 GPU
echo  ===================================================================
echo.
echo  Classes Detected:
echo    - SCRATCH  (surface abrasions on tile glaze)
echo    - CHIP     (edge/corner material loss)
echo    - CRACK    (structural fractures)
echo.
echo  Benchmark: 16 real 4K photos, IoU-matched ground truth
echo    Overall  : F1 = 0.822  (P=84.8%%  R=79.8%%)
echo    Scratch  : F1 = 0.839  (P=92.9%%  R=76.5%%)
echo    Chip     : F1 = 0.867  (P=85.7%%  R=87.8%%)
echo    Crack    : F1 = 0.556  (P=55.6%%  R=55.6%%)
echo.

cd /d "%~dp0"

:MENU
echo  What do you want to run?
echo.
echo    [1] Run inference on benchmark photos (16 real 4K tiles)
echo    [2] Run full benchmark evaluation (prints F1/P/R per class)
echo    [3] Open output folder (view annotated results)
echo    [4] Run inference on a CUSTOM image (drag and drop)
echo    [Q] Quit
echo.
set /p choice="  Enter choice: "

if /i "%choice%"=="1" goto INFER_BENCHMARK
if /i "%choice%"=="2" goto BENCHMARK
if /i "%choice%"=="3" goto OPEN_OUTPUTS
if /i "%choice%"=="4" goto CUSTOM_INFER
if /i "%choice%"=="Q" goto END
goto MENU

:INFER_BENCHMARK
echo.
echo  Running inference on 16 real 4K benchmark photos...
echo  Annotated outputs -> defect_detection_project\runs\detect\predict\
echo.
defect_detection_project\venv\Scripts\python.exe defect_detection_project\scripts\infer.py ^
    --weights defect_detection_project\runs\defect_opt_iter2\weights\best.pt ^
    --source raw_photos\original_uncropped_backup ^
    --tiled --overlap 250 --conf 0.35 --chip-conf 0.60 --min-chip-size 20 --save
echo.
echo  Done! Open output folder? [Y/N]
set /p openq="  > "
if /i "%openq%"=="Y" start "" "defect_detection_project\runs\detect\predict"
goto MENU

:BENCHMARK
echo.
echo  Running real-world benchmark evaluation...
echo.
defect_detection_project\venv\Scripts\python.exe defect_detection_project\scripts\evaluate_real_world.py ^
    --weights defect_detection_project\runs\defect_opt_iter2\weights\best.pt ^
    --calibrated
echo.
pause
goto MENU

:OPEN_OUTPUTS
start "" "defect_detection_project\runs\detect\predict"
goto MENU

:CUSTOM_INFER
echo.
echo  Drag and drop an image file here (or type the full path):
set /p imgpath="  Image path: "
if "%imgpath%"=="" goto MENU
echo.
echo  Running inference on: %imgpath%
defect_detection_project\venv\Scripts\python.exe defect_detection_project\scripts\infer.py ^
    --weights defect_detection_project\runs\defect_opt_iter2\weights\best.pt ^
    --source "%imgpath%" ^
    --tiled --overlap 250 --conf 0.35 --chip-conf 0.60 --min-chip-size 20 --save
echo.
echo  Saved to defect_detection_project\runs\detect\predict\
pause
goto MENU

:END
echo.
echo  Goodbye!
timeout /t 2 >nul
