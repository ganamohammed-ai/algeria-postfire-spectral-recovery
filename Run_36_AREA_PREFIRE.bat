@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"
set "DIR=%~dp0"
set "SCRIPT=%DIR%36_Area_weighted_and_prefire_class.py"
set "PY="
call :try "C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe"
for /f "delims=" %%i in ('where python 2^>nul') do call :try "%%i"
if "%PY%"=="" goto :nopy
echo Using: %PY%
"%PY%" "%SCRIPT%" "%DIR:~0,-1%"
echo.
echo Finished. Results are in the Area_weighted_prefire_class folder.
pause
goto :eof

:try
if not "%PY%"=="" goto :eof
if not exist "%~1" goto :eof
"%~1" -c "import numpy, scipy, pandas" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
goto :eof

:nopy
echo No Python with numpy, scipy and pandas was found.  Send this window to Claude.
pause
exit /b 1
