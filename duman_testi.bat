@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
start "" /b cmd /c "python -u duman.py B > duman_log_B.txt 2>&1"
python -u duman.py A > duman_log_A.txt 2>&1
timeout /t 20 /nobreak >nul
type duman_log_A.txt
type duman_log_B.txt
pause
