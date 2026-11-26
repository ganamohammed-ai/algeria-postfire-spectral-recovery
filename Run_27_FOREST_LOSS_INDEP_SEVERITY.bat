@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"
set "DIR=%~dp0"
set "SCRIPT=%DIR%27_Forest_loss_independent_severity.py"
set "PY="
call :try "C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe"
for /f "delims=" %%i in ('where python 2^>nul') do call :try "%%i"
if "%PY%"=="" goto :nopy
echo Using: %PY%
echo Results will be written to: C:\Users\User25\Desktop\VEGETATION est\Forest_loss_independent_severity
"%PY%" "%SCRIPT%" --wilayas Skikda,Jijel,Annaba,"El Tarf",Guelma,"Souk Ahras",Bejaia
echo.
echo Finished. Results are in the Forest_loss_independent_severity folder (POOLED\FOREST_LOSS_INDEPENDENT_SEVERITY_report.txt).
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
