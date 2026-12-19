@echo off
setlocal
cd /d "%~dp0"

if not exist "logs_daily.txt" type nul > "logs_daily.txt"

where python >nul 2>nul
if %errorlevel%==0 (
    set "PYTHON=python"
) else (
    where py >nul 2>nul
    if %errorlevel%==0 (
        set "PYTHON=py -3"
    ) else (
        echo Python was not found. Install Python 3 and add it to PATH.
        exit /b 1
    )
)

echo.>> "logs_daily.txt"
echo Run at %date% %time%>> "logs_daily.txt"

%PYTHON% --version >> "logs_daily.txt" 2>&1
if errorlevel 1 goto failed

%PYTHON% 01_download_data.py >> "logs_daily.txt" 2>&1
if errorlevel 1 goto failed

%PYTHON% 02_clean_data.py >> "logs_daily.txt" 2>&1
if errorlevel 1 goto failed

%PYTHON% 07_kmeans_clustering.py >> "logs_daily.txt" 2>&1
if errorlevel 1 goto failed

%PYTHON% 06_predict_tomorrow.py >> "logs_daily.txt" 2>&1
if errorlevel 1 goto failed

echo Daily update completed successfully.
exit /b 0

:failed
echo Daily update failed. Check logs_daily.txt for details.
exit /b 1
