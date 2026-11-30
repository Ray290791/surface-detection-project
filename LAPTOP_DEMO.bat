@echo off
setlocal
title Surface Defect Detection - Laptop (CPU) Demo
cd /d "%~dp0defect_detection_project"

REM ---- Python: project venv if present, else system python ----
if exist "venv\Scripts\python.exe" ( set "PY=venv\Scripts\python.exe" ) else ( set "PY=python" )

REM ---- Weights: first argument, or common locations ----
set "WEIGHTS=%~1"
if "%WEIGHTS%"=="" if exist "runs\defect_opt_iter2\weights\best.pt" set "WEIGHTS=runs\defect_opt_iter2\weights\best.pt"
if "%WEIGHTS%"=="" if exist "best.pt" set "WEIGHTS=best.pt"
if "%WEIGHTS%"=="" if exist "..\best.pt" set "WEIGHTS=..\best.pt"
if "%WEIGHTS%"=="" (
    echo [ERROR] best.pt not found. Put it in defect_detection_project\best.pt
    echo         or run:  LAPTOP_DEMO.bat "C:\full\path\to\best.pt"
    pause & exit /b 1
)

echo =====================================================================
echo  SURFACE DEFECT DETECTION - LAPTOP (CPU) DEMO
echo  Weights: %WEIGHTS%
echo =====================================================================
:MENU
echo.
echo   [1] Live camera (Iriun phone webcam)  - fast preview, SPACE = accurate scan
echo   [2] Analyse a photo or folder (accurate tiled mode, slower on CPU)
echo   [3] Find which camera index is the phone
echo   [4] Install requirements (first time only, needs internet)
echo   [Q] Quit
set /p CH="Choice: "
if /i "%CH%"=="1" goto LIVE
if /i "%CH%"=="2" goto PHOTO
if /i "%CH%"=="3" goto FINDCAM
if /i "%CH%"=="4" goto INSTALL
if /i "%CH%"=="Q" exit /b 0
goto MENU

:LIVE
set "CAM=1"
set /p CAM="Camera index [default 1; use option 3 if unsure]: "
"%PY%" scripts\infer.py --weights "%WEIGHTS%" --source %CAM% --device cpu --chip-conf 0.60 --crack-conf 0.50 --min-chip-size 20 --overlap 250
pause
goto MENU

:PHOTO
set "SRC="
set /p SRC="Path to photo or folder: "
"%PY%" scripts\infer.py --weights "%WEIGHTS%" --source "%SRC%" --device cpu --tiled --overlap 250 --conf 0.35 --chip-conf 0.60 --crack-conf 0.50 --min-chip-size 20 --save
echo Results saved in defect_detection_project\runs\detect\predict
pause
goto MENU

:FINDCAM
"%PY%" scripts\find_camera_index.py
echo Check the saved camera_index_*.jpg images in scripts\camera_index_test to see which one is the phone.
pause
goto MENU

:INSTALL
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"%PY%" -m pip install -r requirements.txt
pause
goto MENU
