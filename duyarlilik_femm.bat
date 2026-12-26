@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ..\venv\Scripts\activate.bat call ..\venv\Scripts\activate.bat
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
start "" /b cmd /c "python -u duyarlilik_femm.py A > duy_log_A.txt 2>&1"
start "" /b cmd /c "python -u duyarlilik_femm.py B > duy_log_B.txt 2>&1"
echo Ek FEMM cozumleri calisiyor. Bu pencereyi kapatmayin.
python -u duyarlilik_femm.py C > duy_log_C.txt 2>&1
timeout /t 7200 >nul
