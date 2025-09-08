#!/usr/bin/env python3
"""
Quick start script for PCB Defect Detection with YOLO11
"""

import os
import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

from train_yolo11 import PCBDefectDetector

def main():
    print("🔧 PCB Defect Detection with YOLO11")
    print("=" * 50)
    
    # Check if data exists
    data_path = current_dir / "Data" / "data.yaml"
    if not data_path.exists():
        print("❌ Error: Data configuration file not found!")
        print(f"Expected: {data_path}")
        return
    
    print("✅ Data configuration found")
    
    # Initialize detector
    print("\n📊 Initializing PCB Defect Detector...")
    detector = PCBDefectDetector()
    
    # Load model
    print("🤖 Loading YOLO11 model...")
    detector.load_model()
    
    # Ask user for training parameters
    print("\n⚙️ Training Configuration")
    print("-" * 30)
    
    try:
        epochs = int(input("Enter number of epochs (default: 100): ") or "100")
        batch_size = int(input("Enter batch size (default: 16): ") or "16")
        imgsz = int(input("Enter image size (default: 640): ") or "640")
    except ValueError:
        print("Using default values...")
        epochs = 100
        batch_size = 16
        imgsz = 640
    
    print(f"\n🚀 Starting training with:")
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {batch_size}")
    print(f"   Image size: {imgsz}")
    print(f"   Device: {detector.device}")
    
    # Start training
    results = detector.train(
        epochs=epochs,
        batch_size=batch_size,
        imgsz=imgsz
    )
    
    if results:
        print("\n🎉 Training completed successfully!")
        print("📁 Results saved to: runs/train/pcb_defect_detection/")
        print("\n📋 Next steps:")
        print("1. Check training results in the runs folder")
        print("2. Run evaluation: python evaluate_model.py")
        print("3. Start web app: streamlit run app.py")
    else:
        print("\n❌ Training failed!")

if __name__ == "__main__":
    main()
