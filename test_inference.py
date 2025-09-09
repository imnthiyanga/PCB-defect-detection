#!/usr/bin/env python3
"""
Simple test script for PCB defect detection inference
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np

def test_model_inference():
    """Test the trained model on sample images"""
    
    # Model path
    model_path = "runs/train/pcb_defect_detection/weights/best.pt"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Please train the model first using: python quick_start.py")
        return False
    
    print(f"🤖 Loading model from: {model_path}")
    
    try:
        # Load model
        model = YOLO(model_path)
        print("✅ Model loaded successfully!")
        
        # Model info
        print(f"📊 Model info:")
        print(f"   - Classes: {model.names}")
        print(f"   - Number of classes: {len(model.names)}")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False
    
    # Test directories
    test_dirs = [
        "Data/valid/images",
        "Data/train/images"
    ]
    
    # Find test images
    test_images = []
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            # Get first 3 images from directory
            image_files = list(Path(test_dir).glob("*.jpg"))[:3]
            test_images.extend(image_files)
            break
    
    if not test_images:
        print("❌ No test images found in Data/valid/images or Data/train/images")
        return False
    
    print(f"🔍 Testing on {len(test_images)} sample images...")
    
    # Test each image
    for i, image_path in enumerate(test_images, 1):
        print(f"\n📸 Testing image {i}/{len(test_images)}: {image_path.name}")
        
        try:
            # Run inference
            results = model.predict(
                source=str(image_path),
                conf=0.25,
                save=True,
                project="runs/test",
                name="sample_inference",
                exist_ok=True,
                show_labels=True,
                show_conf=True
            )
            
            # Process results
            result = results[0]
            
            if result.boxes is not None and len(result.boxes) > 0:
                print(f"   ✅ Found {len(result.boxes)} defects:")
                
                for box in result.boxes:
                    # Get detection info
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    class_name = model.names[cls]
                    
                    print(f"      - {class_name}: {conf:.3f}")
            else:
                print("   ✅ No defects detected (clean PCB)")
                
        except Exception as e:
            print(f"   ❌ Error processing {image_path.name}: {e}")
    
    print(f"\n🎉 Testing completed!")
    print(f"📁 Results saved to: runs/test/sample_inference/")
    print(f"\n💡 Next steps:")
    print(f"   1. Check the results in the runs/test folder")
    print(f"   2. Run the web app: streamlit run app.py")
    print(f"   3. Test with your own images")
    
    return True

def main():
    print("🔧 PCB Defect Detection - Model Test")
    print("=" * 50)
    
    success = test_model_inference()
    
    if success:
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Tests failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
