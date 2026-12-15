@echo off
cd /d "%~dp0"
if not exist .venv python -m venv .venv
.venv\Scripts\pip install -U -r requirements.txt pyinstaller
.venv\Scripts\pyinstaller --noconfirm --onefile --windowed --name VoiceFXRecorder --icon icon.ico --add-data "icon.ico;." --collect-all imageio_ffmpeg --collect-submodules yt_dlp app.py
echo.
echo Done: dist\VoiceFXRecorder.exe
pause
