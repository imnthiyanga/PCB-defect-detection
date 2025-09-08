@echo off
echo ============================================
echo    PCB Defect Detection Setup - YOLO11
echo ============================================
echo.

echo [1/4] Installing Python dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies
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
python -c "import yaml; print('Data config OK') if yaml.safe_load(open('Data/data.yaml')) else print('Data config ERROR')"

echo.
echo [4/4] Setup complete!
echo.
echo ============================================
echo    Available Commands:
echo ============================================
echo 1. Quick Start:           python quick_start.py
echo 2. Advanced Training:     python train_advanced.py --epochs 100 --batch 16
echo 3. Simple Training:       python train_yolo11.py
echo 4. Model Evaluation:      python evaluate_model.py
echo 5. Single Image Test:     python inference.py --model path/to/best.pt --source image.jpg --show
echo 6. Batch Inference:       python inference.py --model path/to/best.pt --source images/folder/
echo 7. Web Application:       streamlit run app.py
echo.
echo ============================================
echo    Recommended Workflow:
echo ============================================
echo 1. Run: python quick_start.py
echo 2. Wait for training to complete
echo 3. Run: python evaluate_model.py
echo 4. Test: streamlit run app.py
echo ============================================

pause
