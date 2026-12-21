@echo off
rem Run from this folder. Creates nothing; expects .venv and .env to exist.
cd /d "%~dp0"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --log-level debug --workers 1 --env-file .env
pause
