@echo off
rem One-time setup for Low-Light Edge Detection on a new Windows laptop.
rem Needs Python 3.11 and internet access to pypi.org.
rem After it finishes, start the app with run_system.bat.

setlocal
cd /d "%~dp0"
title Low-Light Edge Detection - Setup

echo ============================================================
echo  Low-Light Edge Detection - setup
echo ============================================================
echo.

rem ---- 1. Find Python 3.11 ---------------------------------------------
set "PY="
py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11"
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python 3.11 was not found.
    echo.
    echo Install Python 3.11 from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during installation.
    echo Then run setup.bat again.
    goto :fail
)
echo [1/4] Using Python:
%PY% --version
echo.

rem ---- 2. Create or repair the virtual environment ----------------------
rem A .venv copied from another laptop points to that laptop's Python
rem and fails to start, so it is rebuilt here.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [2/4] The existing .venv does not work on this laptop. Rebuilding it...
        %PY% -m venv --clear .venv || goto :fail
    ) else (
        echo [2/4] Using the existing .venv
    )
) else (
    echo [2/4] Creating .venv...
    %PY% -m venv .venv || goto :fail
)
echo.

rem ---- 3. Install the pinned packages -----------------------------------
echo [3/4] Installing packages from requirements.txt...
".venv\Scripts\python.exe" -m pip install --timeout 120 --retries 10 -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed.
    echo If you see "connection forcibly closed" or "timed out", this network
    echo is blocking pypi.org. Check that https://pypi.org opens in a browser.
    echo If it does not, turn on a VPN such as Cloudflare WARP, run setup.bat
    echo again, then turn the VPN off before measuring processing time.
    goto :fail
)
echo.

rem ---- 4. Check the installation ----------------------------------------
echo [4/4] Checking the installation...
".venv\Scripts\python.exe" -c "import docx, scipy, cv2, numpy, customtkinter, PIL; print('OK  opencv', cv2.__version__, ' numpy', numpy.__version__, ' scipy', scipy.__version__)" || goto :fail
".venv\Scripts\python.exe" -m unittest discover -s tests
if errorlevel 1 (
    echo.
    echo [ERROR] Some tests failed. See the messages above.
    goto :fail
)

echo.
echo ============================================================
echo  Setup complete. Start the app with run_system.bat
echo ============================================================
echo.
pause
exit /b 0

:fail
echo.
echo Setup did not finish.
pause
exit /b 1
