@echo off
cd /d "%~dp0defect_detection_project"
call train_on_rtx_gpu.bat %*
