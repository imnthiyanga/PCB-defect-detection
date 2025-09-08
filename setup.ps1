# PCB Defect Detection Setup Script
Write-Host "============================================" -ForegroundColor Green
Write-Host "   PCB Defect Detection Setup - YOLO11" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host ""

# Function to find Python
function Find-Python {
    $pythonCommands = @("python", "py", "python3")
    
    foreach ($cmd in $pythonCommands) {
        try {
            $version = & $cmd --version 2>$null
            if ($LASTEXITCODE -eq 0) {
                Write-Host "Found Python: $cmd ($version)" -ForegroundColor Green
                return $cmd
            }
        }
        catch {
            # Command not found, continue
        }
    }
    
    # Check common installation paths
    $commonPaths = @(
        "C:\Python*\python.exe",
        "$env:USERPROFILE\AppData\Local\Programs\Python\Python*\python.exe",
        "$env:PROGRAMFILES\Python*\python.exe"
    )
    
    foreach ($path in $commonPaths) {
        $found = Get-ChildItem -Path $path -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) {
            try {
                $version = & $found.FullName --version 2>$null
                if ($LASTEXITCODE -eq 0) {
                    Write-Host "Found Python: $($found.FullName) ($version)" -ForegroundColor Green
                    return $found.FullName
                }
            }
            catch {
                # Continue searching
            }
        }
    }
    
    return $null
}

# Find Python installation
Write-Host "Checking Python installation..."
$pythonCmd = Find-Python

if ($null -eq $pythonCmd) {
    Write-Host "ERROR: Python not found!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please install Python from https://python.org/downloads/" -ForegroundColor Yellow
    Write-Host "Make sure to check 'Add Python to PATH' during installation" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Alternative: Install Python from Microsoft Store" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Step 1: Install dependencies
Write-Host ""
Write-Host "[1/4] Installing Python dependencies..." -ForegroundColor Cyan
try {
    & $pythonCmd -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed"
    }
    Write-Host "Dependencies installed successfully!" -ForegroundColor Green
}
catch {
    Write-Host "ERROR: Failed to install dependencies" -ForegroundColor Red
    Write-Host "Try running: $pythonCmd -m pip install --upgrade pip" -ForegroundColor Yellow
    Write-Host "Then run this script again" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Step 2: Create directories
Write-Host ""
Write-Host "[2/4] Creating project directories..." -ForegroundColor Cyan
$directories = @("models", "runs", "results", "logs")
foreach ($dir in $directories) {
    if (!(Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
        Write-Host "Created directory: $dir" -ForegroundColor Gray
    }
}

# Step 3: Validate data configuration
Write-Host ""
Write-Host "[3/4] Validating data configuration..." -ForegroundColor Cyan
try {
    $result = & $pythonCmd -c "import yaml; config = yaml.safe_load(open('Data/data.yaml')); print('Data config OK - Classes:', len(config['names']))"
    Write-Host $result -ForegroundColor Green
}
catch {
    Write-Host "Data config validation failed" -ForegroundColor Yellow
}

# Step 4: Complete
Write-Host ""
Write-Host "[4/4] Setup complete!" -ForegroundColor Green
Write-Host ""

Write-Host "============================================" -ForegroundColor Green
Write-Host "   Available Commands:" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host "1. Quick Start:           $pythonCmd quick_start.py" -ForegroundColor White
Write-Host "2. Advanced Training:     $pythonCmd train_advanced.py --epochs 100 --batch 16" -ForegroundColor White
Write-Host "3. Simple Training:       $pythonCmd train_yolo11.py" -ForegroundColor White
Write-Host "4. Model Evaluation:      $pythonCmd evaluate_model.py" -ForegroundColor White
Write-Host "5. Single Image Test:     $pythonCmd inference.py --model path/to/best.pt --source image.jpg --show" -ForegroundColor White
Write-Host "6. Batch Inference:       $pythonCmd inference.py --model path/to/best.pt --source images/folder/" -ForegroundColor White
Write-Host "7. Web Application:       streamlit run app.py" -ForegroundColor White
Write-Host ""

Write-Host "============================================" -ForegroundColor Green
Write-Host "   Recommended Workflow:" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host "1. Run: $pythonCmd quick_start.py" -ForegroundColor Yellow
Write-Host "2. Wait for training to complete" -ForegroundColor Yellow
Write-Host "3. Run: $pythonCmd evaluate_model.py" -ForegroundColor Yellow
Write-Host "4. Test: streamlit run app.py" -ForegroundColor Yellow
Write-Host "============================================" -ForegroundColor Green

Read-Host "Press Enter to exit"
