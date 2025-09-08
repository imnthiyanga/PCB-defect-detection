import os
import yaml
from ultralytics import YOLO
import torch
from pathlib import Path

class PCBDefectDetector:
    def __init__(self, model_name='yolo11n.pt', data_config='Data/data.yaml'):
        """
        Initialize PCB Defect Detector with YOLO11
        
        Args:
            model_name (str): YOLO11 model variant (yolo11n.pt, yolo11s.pt, yolo11m.pt, yolo11l.pt, yolo11x.pt)
            data_config (str): Path to data configuration file
        """
        self.model_name = model_name
        self.data_config = data_config
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Create necessary directories
        self.create_directories()
        
        print(f"Using device: {self.device}")
        
    def create_directories(self):
        """Create necessary directories for the project"""
        directories = [
            'models',
            'runs',
            'results',
            'logs'
        ]
        
        for directory in directories:
            Path(directory).mkdir(exist_ok=True)
            
    def load_model(self):
        """Load YOLO11 model"""
        try:
            self.model = YOLO(self.model_name)
            print(f"Model {self.model_name} loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            
    def train(self, epochs=100, imgsz=640, batch_size=16, patience=50, save_period=10):
        """
        Train the YOLO11 model on PCB defect data
        
        Args:
            epochs (int): Number of training epochs
            imgsz (int): Image size for training
            batch_size (int): Batch size for training
            patience (int): Early stopping patience
            save_period (int): Save model every N epochs
        """
        if self.model is None:
            self.load_model()
            
        try:
            # Start training
            results = self.model.train(
                data=self.data_config,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch_size,
                patience=patience,
                save_period=save_period,
                device=self.device,
                project='runs/train',
                name='pcb_defect_detection',
                exist_ok=True,
                verbose=True,
                save=True,
                plots=True,
                val=True,
                cache=True,
                workers=8,
                optimizer='AdamW',
                lr0=0.01,
                lrf=0.01,
                momentum=0.937,
                weight_decay=0.0005,
                warmup_epochs=3,
                warmup_momentum=0.8,
                warmup_bias_lr=0.1,
                box=7.5,
                cls=0.5,
                dfl=1.5,
                pose=12.0,
                kobj=2.0,
                label_smoothing=0.0,
                nbs=64,
                hsv_h=0.015,
                hsv_s=0.7,
                hsv_v=0.4,
                degrees=0.0,
                translate=0.1,
                scale=0.5,
                shear=0.0,
                perspective=0.0,
                flipud=0.0,
                fliplr=0.5,
                mosaic=1.0,
                mixup=0.0,
                copy_paste=0.0
            )
            
            print("Training completed successfully!")
            return results
            
        except Exception as e:
            print(f"Error during training: {e}")
            return None
            
    def validate(self, model_path=None):
        """
        Validate the trained model
        
        Args:
            model_path (str): Path to trained model weights
        """
        if model_path:
            self.model = YOLO(model_path)
        elif self.model is None:
            print("No model loaded. Please train or specify model path.")
            return None
            
        try:
            results = self.model.val(
                data=self.data_config,
                project='runs/val',
                name='pcb_defect_validation',
                exist_ok=True,
                save_json=True,
                save_hybrid=True
            )
            
            print("Validation completed successfully!")
            return results
            
        except Exception as e:
            print(f"Error during validation: {e}")
            return None
            
    def predict(self, source, model_path=None, conf=0.25, iou=0.7, save=True):
        """
        Run inference on images
        
        Args:
            source (str): Path to image(s) or directory
            model_path (str): Path to trained model weights
            conf (float): Confidence threshold
            iou (float): IoU threshold for NMS
            save (bool): Save results
        """
        if model_path:
            self.model = YOLO(model_path)
        elif self.model is None:
            print("No model loaded. Please train or specify model path.")
            return None
            
        try:
            results = self.model.predict(
                source=source,
                conf=conf,
                iou=iou,
                save=save,
                project='runs/predict',
                name='pcb_defect_prediction',
                exist_ok=True,
                show_labels=True,
                show_conf=True,
                save_txt=True,
                save_conf=True,
                line_width=2
            )
            
            print("Prediction completed successfully!")
            return results
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return None
            
    def export_model(self, model_path, format='onnx'):
        """
        Export trained model to different formats
        
        Args:
            model_path (str): Path to trained model weights
            format (str): Export format (onnx, torchscript, coreml, etc.)
        """
        try:
            model = YOLO(model_path)
            model.export(format=format)
            print(f"Model exported to {format} format successfully!")
            
        except Exception as e:
            print(f"Error exporting model: {e}")

if __name__ == "__main__":
    # Initialize detector
    detector = PCBDefectDetector()
    
    # Load model
    detector.load_model()
    
    # Start training
    print("Starting training...")
    results = detector.train(epochs=100, imgsz=640, batch_size=16)
    
    if results:
        print("Training completed! Check runs/train/pcb_defect_detection for results.")
