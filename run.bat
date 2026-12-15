@echo off
cd /d "%~dp0"
if not exist .venv (
  echo [1/2] Creating virtual environment...
  python -m venv .venv || (echo Please install Python 3.10+ from https://www.python.org & pause & exit /b 1)
)
echo [2/2] Installing / updating packages...
.venv\Scripts\pip install -q -U -r requirements.txt
start "" .venv\Scripts\pythonw.exe app.py
