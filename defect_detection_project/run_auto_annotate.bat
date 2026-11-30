@echo off
setlocal

title Surface Defect Detection - AI Auto-Annotation Window
echo =====================================================================
echo  Surface Defect Detection - AI Auto-Annotation Launcher
echo =====================================================================
echo.

cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    set "PY_EXE=venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

set "WEIGHTS=runs\defect_opt_iter2\weights\best.pt"
set "SOURCE=..\raw_photos\new_captures"

echo [INFO] Python: %PY_EXE%
echo [INFO] Weights: %WEIGHTS%
echo [INFO] Source: %SOURCE%
echo.

"%PY_EXE%" scripts\auto_annotate.py --source "%SOURCE%" --weights "%WEIGHTS%"

echo.
echo =====================================================================
echo  Auto-annotation complete!
echo  Check previews in: raw_photos\new_captures\annotation_previews\
echo =====================================================================
pause

