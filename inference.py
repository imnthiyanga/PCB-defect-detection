import os
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import argparse

def predict_single_image(model_path, image_path, conf=0.25, iou=0.7, save=True, show=False):
    """
    Predict defects in a single PCB image
    
    Args:
        model_path (str): Path to trained model weights
        image_path (str): Path to input image
        conf (float): Confidence threshold
        iou (float): IoU threshold for NMS
        save (bool): Save annotated results
        show (bool): Display results
    """
    # Load model
    model = YOLO(model_path)
    
    # Class names for PCB defects
    class_names = ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']
    
    # Run prediction
    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        save=save,
        project='runs/predict',
        name='pcb_inference',
        exist_ok=True,
        show_labels=True,
        show_conf=True,
        save_txt=True,
        save_conf=True,
        line_width=2
    )
    
    # Process results
    for r in results:
        # Get image
        img = r.orig_img
        
        # Print detection summary
        print(f"\n📋 Detection Results for: {Path(image_path).name}")
        print("=" * 50)
        
        if r.boxes is not None and len(r.boxes) > 0:
            detections = []
            for box in r.boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf_score = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                
                detection_info = {
                    'class': class_names[cls],
                    'confidence': f"{conf_score:.3f}",
                    'bbox': f"({int(x1)}, {int(y1)}, {int(x2)}, {int(y2)})"
                }
                detections.append(detection_info)
                
                print(f"🔍 {class_names[cls]}: {conf_score:.3f} at {detection_info['bbox']}")
            
            print(f"\n📊 Total detections: {len(detections)}")
            
            # Show image if requested
            if show:
                # Draw bounding boxes
                img_display = img.copy()
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf_score = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    # Draw rectangle
                    cv2.rectangle(img_display, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    
                    # Draw label
                    label = f"{class_names[cls]}: {conf_score:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(img_display, (int(x1), int(y1) - label_size[1] - 10), 
                                 (int(x1) + label_size[0], int(y1)), (0, 255, 0), -1)
                    cv2.putText(img_display, label, (int(x1), int(y1) - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                # Display image
                cv2.imshow('PCB Defect Detection', img_display)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                
        else:
            print("✅ No defects detected!")
    
    return results

def predict_batch(model_path, input_dir, conf=0.25, iou=0.7, save=True):
    """
    Predict defects in multiple PCB images
    
    Args:
        model_path (str): Path to trained model weights
        input_dir (str): Directory containing input images
        conf (float): Confidence threshold
        iou (float): IoU threshold for NMS
        save (bool): Save annotated results
    """
    # Load model
    model = YOLO(model_path)
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(f"*{ext}"))
        image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"❌ No images found in {input_dir}")
        return
    
    print(f"🔍 Found {len(image_files)} images to process")
    
    # Run batch prediction
    results = model.predict(
        source=input_dir,
        conf=conf,
        iou=iou,
        save=save,
        project='runs/predict',
        name='pcb_batch_inference',
        exist_ok=True,
        show_labels=True,
        show_conf=True,
        save_txt=True,
        save_conf=True,
        line_width=2
    )
    
    # Summary statistics
    total_detections = 0
    images_with_defects = 0
    class_counts = {
        'missing_hole': 0,
        'mouse_bite': 0, 
        'open_circuit': 0,
        'short': 0,
        'spur': 0,
        'spurious_copper': 0
    }
    
    class_names = ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']
    
    for r in results:
        if r.boxes is not None and len(r.boxes) > 0:
            images_with_defects += 1
            total_detections += len(r.boxes)
            
            for box in r.boxes:
                cls = int(box.cls[0].cpu().numpy())
                class_counts[class_names[cls]] += 1
    
    # Print summary
    print(f"\n📊 Batch Processing Summary")
    print("=" * 50)
    print(f"📁 Total images processed: {len(image_files)}")
    print(f"🔍 Images with defects: {images_with_defects}")
    print(f"📈 Total detections: {total_detections}")
    print(f"📉 Average detections per image: {total_detections/len(image_files):.2f}")
    
    print(f"\n🏷️ Defect Type Distribution:")
    for defect_type, count in class_counts.items():
        percentage = (count / total_detections * 100) if total_detections > 0 else 0
        print(f"   {defect_type}: {count} ({percentage:.1f}%)")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='PCB Defect Detection Inference')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model weights (.pt file)')
    parser.add_argument('--source', type=str, required=True,
                       help='Path to input image or directory')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (0-1)')
    parser.add_argument('--iou', type=float, default=0.7,
                       help='IoU threshold for NMS (0-1)')
    parser.add_argument('--save', action='store_true', default=True,
                       help='Save annotated results')
    parser.add_argument('--show', action='store_true',
                       help='Display results (single image only)')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save results')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"❌ Model file not found: {args.model}")
        return
    
    # Check if source exists
    if not os.path.exists(args.source):
        print(f"❌ Source not found: {args.source}")
        return
    
    # Override save if no-save is specified
    if args.no_save:
        args.save = False
    
    print(f"🤖 Loading model: {args.model}")
    print(f"📁 Source: {args.source}")
    print(f"🎯 Confidence threshold: {args.conf}")
    print(f"🔄 IoU threshold: {args.iou}")
    
    # Determine if source is file or directory
    if os.path.isfile(args.source):
        # Single image prediction
        print(f"\n🔍 Processing single image...")
        results = predict_single_image(
            args.model, 
            args.source, 
            conf=args.conf, 
            iou=args.iou, 
            save=args.save, 
            show=args.show
        )
    else:
        # Batch prediction
        print(f"\n🔍 Processing batch of images...")
        results = predict_batch(
            args.model, 
            args.source, 
            conf=args.conf, 
            iou=args.iou, 
            save=args.save
        )
    
    if args.save:
        print(f"\n💾 Results saved to: runs/predict/")

if __name__ == "__main__":
    main()
