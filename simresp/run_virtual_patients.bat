@echo off
cd /d "%~dp0"
echo Virtual patients: true breathing rate against the rate that each method reports.
echo A star marks an answer that is wrong by more than 1 breath per minute. This takes about a minute.
echo.
python virtual_patients.py --patients 1
pause
