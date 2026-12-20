@echo off
title Sync Project with GitHub
cd /d "%~dp0"

git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Ye folder abhi Git repository nahi hai.
    pause
    exit /b 1
)

git remote get-url origin >nul 2>&1
if errorlevel 1 (
    echo [INFO] GitHub remote 'origin' abhi connect nahi hua.
    echo Pehle GitHub Desktop khol kar "Publish repository" click karein,
    echo phir agli dafa is file par double-click kar ke updates push karein!
    pause
    exit /b 1
)

echo [1/3] Latest teammate changes pull ho rahi hain (git pull --rebase origin main)...
git pull --rebase origin main
if errorlevel 1 (
    echo [WARNING] Pull conflict ya network error aaya. GitHub Desktop mein check karein.
    pause
    exit /b 1
)

echo [2/3] Changes check aur stage ho rahi hain (git add -A)...
git add -A
git diff --cached --quiet
if not errorlevel 1 (
    echo [OK] Koi nayi change nahi mili. Sab kuch pehle se GitHub par updated hai!
    pause
    exit /b 0
)

set "MSG="
set /p MSG="Commit message likhein (khaali chhorne par 'Update project files'): "
if "%MSG%"=="" set "MSG=Update project files"

git commit -m "%MSG%"
if errorlevel 1 (
    echo [ERROR] Commit fail hua.
    pause
    exit /b 1
)

echo [3/3] GitHub par push ho raha hai (git push origin main)...
git push origin main
if errorlevel 1 (
    echo [ERROR] Push fail hua. GitHub Desktop mein sign-in ya internet check karein.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] Saari changes GitHub par safely update ho gayi hain!
pause
