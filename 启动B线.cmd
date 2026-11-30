@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run the install CMD first. & pause & exit /b 1)
if not defined DEEPSEEK_API_KEY echo Set DEEPSEEK_API_KEY before starting model runs. Opening the UI is free.
.venv\Scripts\python.exe run_b_ui.py
pause
