@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
start "" /b cmd /c "python -u tablolar.py --lc 20 35 50 > tablo_log_1.txt 2>&1"
start "" /b cmd /c "python -u tablolar.py --lc 25 40 > tablo_log_2.txt 2>&1"
start "" /b cmd /c "python -u tablolar.py --lc 30 45 > tablo_log_3.txt 2>&1"
python -u dogrulama.py > dogrulama_log.txt 2>&1
echo Tablolar arka planda uretiliyor; pencereyi kapatmayin.
timeout /t 36000 >nul
