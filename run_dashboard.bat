@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_CMD=python"
if exist ".venv\Scripts\python.exe" set "PYTHON_CMD=.venv\Scripts\python.exe"
echo Nusa Citra - http://127.0.0.1:8501
"%PYTHON_CMD%" -m streamlit run app.py
if errorlevel 1 pause
endlocal