@echo off
cd /d "%~dp0"
echo Open http://127.0.0.1:7863 when the server is ready
python3.13 live.py
pause
