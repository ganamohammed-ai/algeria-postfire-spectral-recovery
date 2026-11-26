@echo off
chcp 65001 >nul
set "SRC=E:\MYD13Q1_NordALG_2002_2025\aligned_UTM32_250m"
set "DST=D:\MYD13Q1_fast\aligned_UTM32_250m"
echo ================================================================
echo Step 1: size of the MODIS folder (nothing is copied yet)
echo ================================================================
robocopy "%SRC%" "%DST%" /E /L /NFL /NDL /NJH /NP /R:0 /W:0 | findstr /i "Bytes Octets Files Fichiers"
echo.
echo D: has about 94 GB free. If the Bytes/Octets total above is below about 70 GB, continue.
echo Close the other scripts first if you can (they also read from E:).
pause
echo.
echo Step 2: copying (the originals on E: are NOT deleted)
robocopy "%SRC%" "%DST%" /E /MT:2 /R:1 /W:2 /NP /NFL /NDL
echo.
echo Step 3: do the copied VRT files still point to E:  (a list of files below means YES - tell Claude)
findstr /s /m /i /c:"E:\\MYD13Q1" "%DST%\*.vrt"
echo (end of list)
echo.
echo Finished. Now edit line 29 of 21_East_feasibility.py to:
echo MODIS_ROOT = r"D:\MYD13Q1_fast\aligned_UTM32_250m"
pause
