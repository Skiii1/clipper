@echo off
rem Arranca el panel web de Clipper (con el worker) y abre el navegador.
rem Doble clic para usarlo. Cierra esta ventana para pararlo.
setlocal
cd /d "%~dp0"
title Clipper

if not exist ".venv\Scripts\clipper.exe" (
  echo No encuentro .venv\Scripts\clipper.exe
  echo Instala primero:  python -m venv .venv  y  .venv\Scripts\pip install -e ".[dev]"
  pause
  exit /b 1
)

set "PORT=8000"
if defined CLIPPER_WEB_PORT set "PORT=%CLIPPER_WEB_PORT%"

rem Si ya esta corriendo, solo abre el navegador.
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:%PORT%/healthz | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
  echo Clipper ya esta en marcha en http://127.0.0.1:%PORT%
  if /i not "%~1"=="--sin-navegador" start "" "http://127.0.0.1:%PORT%"
  exit /b 0
)

if /i not "%~1"=="--sin-navegador" (
  start "" /min powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep 5; Start-Process 'http://127.0.0.1:%PORT%'"
)
echo Clipper en http://127.0.0.1:%PORT%  (cierra esta ventana para pararlo)
".venv\Scripts\clipper.exe" --plain-logs web --port %PORT% --with-worker
echo.
echo Clipper se ha detenido.
pause
