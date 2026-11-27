@echo off
cd /d %~dp0
if not exist .venv (
  py -3.11 -m venv .venv 2>nul || python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if "%WHISPER_COMPUTE_TYPE%"=="" set WHISPER_COMPUTE_TYPE=int8_float16
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
