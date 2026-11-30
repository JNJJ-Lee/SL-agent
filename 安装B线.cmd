@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -c constraints-python312.txt .
if errorlevel 1 goto fail
echo Installation complete. Run the startup CMD.
pause
exit /b 0
:fail
echo Installation failed. Install 64-bit Python 3.12 and check the error above.
pause
exit /b 1
