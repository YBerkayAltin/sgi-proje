@echo off
setlocal
cd /d "%~dp0"
set "SSG_STAGE14_PY=.venv\Scripts\python.exe"
if /i "%~1"=="diagnose" set "SSG_COVERAGE_DIAGNOSTICS=%~dp0stage15_hotfix2_live.jsonl"
if not exist "%SSG_STAGE14_PY%" goto missing
if not exist ".venv\Scripts\pythonw.exe" goto missing
"%SSG_STAGE14_PY%" -c "import PySide6.QtWidgets" >nul 2>&1
if errorlevel 1 goto missing
start "" ".venv\Scripts\pythonw.exe" "%~dp0launcher.py" --gui
exit /b 0
:missing
echo SensitiveScreenGuard: .venv veya PySide6 eksik.
echo README.md dosyasindaki Windows kurulum adimlarini uygulayin.
pause
exit /b 1
