@echo off
title Learning Automata from Examples: RPNI vs Neural Networks
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv
    echo Run: python -m venv .venv ^&^& .venv\Scripts\pip install -r backend\requirements.txt
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [INFO] Installing frontend dependencies...
    pushd "%~dp0frontend"
    call npm.cmd install
    if errorlevel 1 (
        popd
        echo [ERROR] npm install failed.
        pause
        exit /b 1
    )
    popd
)

echo Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "Automata Backend (FastAPI)" /D "%~dp0" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

echo Starting React Frontend on http://127.0.0.1:5173 ...
start "Automata Frontend (Vite)" /D "%~dp0frontend" cmd /k "npm.cmd run dev -- --host 127.0.0.1 --port 5173"

echo Waiting for servers to become ready (up to 15s)...
powershell -NoProfile -Command "$deadline=(Get-Date).AddSeconds(15); while((Get-Date) -lt $deadline){ $b=$false; $f=$false; try{ $c=New-Object Net.Sockets.TcpClient('127.0.0.1',8000); $c.Close(); $b=$true }catch{}; try{ $c=New-Object Net.Sockets.TcpClient('127.0.0.1',5173); $c.Close(); $f=$true }catch{}; if($b -and $f){ exit 0 }; Start-Sleep -Milliseconds 500 }; exit 0"

start "" "http://127.0.0.1:5173"
echo Both servers launched! Open http://127.0.0.1:5173 if browser did not open automatically.
