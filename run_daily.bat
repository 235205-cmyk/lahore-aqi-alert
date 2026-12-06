@echo off
REM Local daily run (use this if you do not use GitHub Actions).
REM Set this to your project folder and Python path.
cd /d "C:\Users\Admin\OneDrive\Desktop\Lahore_AQI_Project"
echo. >> logs_daily.txt
echo Run at %date% %time% >> logs_daily.txt
"C:\Python314\python.exe" 01_download_data.py >> logs_daily.txt 2>&1
"C:\Python314\python.exe" 02_clean_data.py >> logs_daily.txt 2>&1
"C:\Python314\python.exe" 06_predict_tomorrow.py >> logs_daily.txt 2>&1
