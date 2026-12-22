@echo off
setlocal
cd /d "%~dp0"
if not exist "GUIDE_SOUTENANCE_SMARTSAFETY.md" exit /b 1
if /i "%~1"=="--check" (
  call Demo.cmd --check
  exit /b
)
start "" notepad.exe "GUIDE_SOUTENANCE_SMARTSAFETY.md"
if exist "FINAL_DELIVERY\SmartSafety_AI_Soutenance.pdf" start "" "FINAL_DELIVERY\SmartSafety_AI_Soutenance.pdf"
call Demo.cmd
