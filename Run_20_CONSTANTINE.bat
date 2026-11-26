@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"
set "DIR=%~dp0"
set "SCRIPT=%DIR%20_Constantine_feasibility.py"
set "PY="
call :try "C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe"
for /f "delims=" %%i in ('where python 2^>nul') do call :try "%%i"
if "%PY%"=="" goto :nopy
echo Using: %PY%
echo Results will be written to: C:\Users\User25\Desktop\VEGETATION est\Constantine_feasibility
"%PY%" "%SCRIPT%"
echo.
echo Finished. Send to Claude: FEASIBILITY_report.txt, the CSV files and the 4 PNG figures from that folder.
pause
goto :eof

:try
if not "%PY%"=="" goto :eof
if not exist "%~1" goto :eof
"%~1" -c "from osgeo import gdal, ogr, osr; import numpy, scipy, matplotlib" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
goto :eof

:nopy
echo No Python with GDAL, numpy, scipy and matplotlib was found.  Send this window to Claude.
pause
exit /b 1
