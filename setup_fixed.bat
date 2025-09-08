@echo off
echo ============================================
echo    PCB Defect Detection Setup - YOLO11
echo ============================================
echo.

echo Checking Python installation...

REM Try different Python commands
set PYTHON_CMD=
where python >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=python
    goto :python_found
)

where py >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=py
    goto :python_found
)

where python3 >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=python3
    goto :python_found
)

REM Check if Python is available in common locations
if exist "C:\Python*\python.exe" (
    for /f "delims=" %%i in ('dir /b /o-n "C:\Python*\python.exe" 2^>nul') do (
        set PYTHON_CMD=C:\%%i
        goto :python_found
    )
)

if exist "%USERPROFILE%\AppData\Local\Programs\Python\Python*\python.exe" (
    for /f "delims=" %%i in ('dir /b /o-n "%USERPROFILE%\AppData\Local\Programs\Python\Python*\python.exe" 2^>nul') do (
        set PYTHON_CMD=%USERPROFILE%\AppData\Local\Programs\Python\%%i
        goto :python_found
    )
)

echo ERROR: Python not found!
echo Please install Python from https://python.org/downloads/
echo Make sure to check "Add Python to PATH" during installation
echo.
echo Alternative: Install Python from Microsoft Store
pause
exit /b 1

:python_found
echo Found Python: %PYTHON_CMD%
%PYTHON_CMD% --version
if %errorlevel% neq 0 (
    echo ERROR: Python command failed
    echo Please install Python from https://python.org/downloads/
    pause
    exit /b 1
)

echo.
echo [1/4] Installing Python dependencies...
%PYTHON_CMD% -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies
    echo Try: %PYTHON_CMD% -m pip install --upgrade pip
    echo Then run this script again
    pause
    exit /b 1
)

echo.
echo [2/4] Creating project directories...
if not exist "models" mkdir models
if not exist "runs" mkdir runs
if not exist "results" mkdir results
if not exist "logs" mkdir logs

echo.
echo [3/4] Validating data configuration...
%PYTHON_CMD% -c "import yaml; print('Data config OK') if yaml.safe_load(open('Data/data.yaml')) else print('Data config ERROR')"

echo.
echo [4/4] Setup complete!
echo.
echo ============================================
echo    Available Commands:
echo ============================================
echo 1. Quick Start:           %PYTHON_CMD% quick_start.py
echo 2. Advanced Training:     %PYTHON_CMD% train_advanced.py --epochs 100 --batch 16
echo 3. Simple Training:       %PYTHON_CMD% train_yolo11.py
echo 4. Model Evaluation:      %PYTHON_CMD% evaluate_model.py
echo 5. Single Image Test:     %PYTHON_CMD% inference.py --model path/to/best.pt --source image.jpg --show
echo 6. Batch Inference:       %PYTHON_CMD% inference.py --model path/to/best.pt --source images/folder/
echo 7. Web Application:       streamlit run app.py
echo.
echo ============================================
echo    Recommended Workflow:
echo ============================================
echo 1. Run: %PYTHON_CMD% quick_start.py
echo 2. Wait for training to complete
echo 3. Run: %PYTHON_CMD% evaluate_model.py
echo 4. Test: streamlit run app.py
echo ============================================

pause
