@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
 echo ERROR: Extract package into EcoTwin_A\member_a_final and keep the existing .venv.
 exit /b 1
)
call .venv\Scripts\activate.bat
if errorlevel 1 exit /b 1
if exist "phase13_7\scripts\test_optional_with_mock_data.py" if not exist "phase13_7\scripts\run_optional_with_mock_data.py" ren "phase13_7\scripts\test_optional_with_mock_data.py" run_optional_with_mock_data.py
python -m scripts.run_safe_tests -q tests
if errorlevel 1 exit /b 1
python -m scripts.check_data
if errorlevel 1 exit /b 1
python member_a_final\run_member_a.py
if errorlevel 1 exit /b 1
python member_a_final\collect_handover.py
if errorlevel 1 exit /b 1
echo Completed. See reports\member_a_final\HANDOVER_RESULTS.md
endlocal
