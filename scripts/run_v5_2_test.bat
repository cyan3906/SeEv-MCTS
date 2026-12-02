@echo off
REM Quick launcher for v5.2 on v5.1's wrong problems
REM Usage: run_v5_2_test.bat

echo ========================================
echo Running v5.2 on v5.1's 13 Wrong Problems
echo ========================================
echo.
echo This will test the quality-guided search improvements
echo Output: newoutputs/aime2026_vpw_v5_2_wrong_only/
echo.

cd /d "%~dp0.."

REM Activate virtual environment if it exists
if exist .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
)

REM Run the script
python -u scripts/run_v5_2_wrong_only.py --rollouts 2

echo.
echo ========================================
echo Test Complete!
echo ========================================
pause
