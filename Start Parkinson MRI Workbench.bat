@echo off
setlocal
set "PROJECT_DIR=%~dp0"
title Parkinson MRI Research Workbench
echo Starting the Parkinson MRI Research Workbench...
echo.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PROJECT_DIR%scripts\run_project.ps1"
if errorlevel 1 (
  echo.
  echo The workbench could not start. See the message above for details.
  pause
)
endlocal
