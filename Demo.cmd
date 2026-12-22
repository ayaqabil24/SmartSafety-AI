@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
if not exist "models\best.pt" goto missing
if /i "%~1"=="--check" (
  ".venv\Scripts\python.exe" -c "import streamlit,cv2; from src.inference.service import detect; assert detect(cv2.imread('data/processed_v2/images/train/v2_00000.jpg'))['workers']; print('Inference OK')"
  exit /b
)
".venv\Scripts\python.exe" scripts\launch.py
exit /b %errorlevel%
:missing
echo Environnement Python ou checkpoint absent. Voir README.md
exit /b 1
