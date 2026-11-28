@echo off
REM ============================================================
REM  Cupellum - one-time environment setup (Windows)
REM ============================================================
setlocal
cd /d "%~dp0"

echo.
echo === Cupellum setup ===
echo folder: %CD%
echo.

set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY goto :nopython

echo [1/6] python found:
%PY% --version
if errorlevel 1 goto :nopython

if exist ".venv\Scripts\python.exe" goto :havevenv
echo [2/6] creating .venv ...
%PY% -m venv .venv
if errorlevel 1 goto :venvfail
goto :venvdone
:havevenv
echo [2/6] .venv already exists, keeping it
:venvdone

set "VPY=.venv\Scripts\python.exe"

echo [3/6] upgrading pip ...
"%VPY%" -m pip install --upgrade pip --quiet

echo [4/6] installing the project and its dependencies ...
echo       (streamlit + pandas, a few minutes the first time)
"%VPY%" -m pip install -e ".[dev,dash]"
if errorlevel 1 goto :pipfail

if exist ".env" goto :haveenv
echo [5/6] creating .env from .env.example ...
copy /y ".env.example" ".env" >nul
echo       -> open .env and paste your MISTRAL_API_KEY when you want live models
goto :envdone
:haveenv
echo [5/6] .env already exists, untouched
:envdone

echo [6/6] checking the environment ...
echo.
"%VPY%" check_env.py

echo.
echo ============================================================
echo  done. in every new terminal:
echo.
echo      .venv\Scripts\activate
echo.
echo  then:
echo      pytest -q
echo      cupellum run --model fake --benchmark benchmarks/smoke_tests.jsonl
echo      python tools\seed_demo.py
echo      streamlit run dashboard/app.py
echo ============================================================
pause
exit /b 0

:nopython
echo [FAIL] python not found.
echo        install it from https://www.python.org/downloads/
echo        and TICK "Add python.exe to PATH" during the install.
pause
exit /b 1

:venvfail
echo [FAIL] could not create the venv.
pause
exit /b 1

:pipfail
echo [FAIL] install failed. check the internet connection and run this again.
pause
exit /b 1
