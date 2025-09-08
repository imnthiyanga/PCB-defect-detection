import os
import yaml
import torch
from ultralytics import YOLO
from pathlib import Path
import argparse

def setup_environment():
    """Setup directories and check requirements"""
    directories = ['models', 'runs', 'results', 'logs']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    
    print(f"✅ Environment setup complete")
    print(f"📊 PyTorch version: {torch.__version__}")
    print(f"🔥 CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
        print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

def validate_data_config(data_path):
    """Validate data configuration file"""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data config file not found: {data_path}")
    
    with open(data_path, 'r') as f:
        config = yaml.safe_load(f)
    
    required_keys = ['train', 'val', 'nc', 'names']
    for key in required_keys:
        if key not in config:
            raise KeyError(f"Missing required key in data config: {key}")
    
    print(f"✅ Data config validated")
    print(f"📁 Classes: {config['names']}")
    print(f"🔢 Number of classes: {config['nc']}")
    
    return config

def train_model(args):
    """Train YOLO11 model with specified parameters"""
    
    # Setup environment
    setup_environment()
    
    # Validate data configuration
    config = validate_data_config(args.data)
    
    # Load model
    print(f"🤖 Loading YOLO11 model: {args.model}")
    model = YOLO(args.model)
    
    # Training parameters
    train_params = {
        'data': args.data,
        'epochs': args.epochs,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'patience': args.patience,
        'save_period': args.save_period,
        'device': args.device,
        'project': 'runs/train',
        'name': args.name,
        'exist_ok': True,
        'verbose': True,
        'save': True,
        'plots': True,
        'val': True,
        'cache': args.cache,
        'workers': args.workers,
        'optimizer': args.optimizer,
        'lr0': args.lr0,
        'lrf': args.lrf,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'warmup_epochs': args.warmup_epochs,
        'warmup_momentum': args.warmup_momentum,
        'warmup_bias_lr': args.warmup_bias_lr,
        'box': args.box,
        'cls': args.cls,
        'dfl': args.dfl,
        'pose': args.pose,
        'kobj': args.kobj,
        'label_smoothing': args.label_smoothing,
        'nbs': args.nbs,
        'hsv_h': args.hsv_h,
        'hsv_s': args.hsv_s,
        'hsv_v': args.hsv_v,
        'degrees': args.degrees,
        'translate': args.translate,
        'scale': args.scale,
        'shear': args.shear,
        'perspective': args.perspective,
        'flipud': args.flipud,
        'fliplr': args.fliplr,
        'mosaic': args.mosaic,
        'mixup': args.mixup,
        'copy_paste': args.copy_paste,
    }
    
    print(f"🚀 Starting training with parameters:")
    for key, value in train_params.items():
        if key in ['data', 'epochs', 'imgsz', 'batch', 'device', 'optimizer']:
            print(f"   {key}: {value}")
    
    # Start training
    try:
        results = model.train(**train_params)
        print("🎉 Training completed successfully!")
        
        # Print final metrics
        if hasattr(results, 'box'):
            print(f"📊 Final mAP@0.5: {results.box.map50:.4f}")
            print(f"📊 Final mAP@0.5:0.95: {results.box.map:.4f}")
        
        # Save final model info
        best_model_path = f"runs/train/{args.name}/weights/best.pt"
        if os.path.exists(best_model_path):
            print(f"💾 Best model saved to: {best_model_path}")
        
        return results
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Train YOLO11 for PCB Defect Detection')
    
    # Data parameters
    parser.add_argument('--data', type=str, default='Data/data.yaml',
                       help='Path to data configuration file')
    parser.add_argument('--model', type=str, default='yolo11n.pt',
                       help='YOLO11 model variant (yolo11n.pt, yolo11s.pt, yolo11m.pt, yolo11l.pt, yolo11x.pt)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Image size for training')
    parser.add_argument('--patience', type=int, default=50,
                       help='Early stopping patience')
    parser.add_argument('--save-period', type=int, default=10,
                       help='Save model every N epochs')
    parser.add_argument('--device', type=str, default='',
                       help='Device to use (0, 1, 2, etc. for GPU, cpu for CPU)')
    parser.add_argument('--name', type=str, default='pcb_defect_detection',
                       help='Experiment name')
    parser.add_argument('--cache', type=bool, default=True,
                       help='Cache images for faster training')
    parser.add_argument('--workers', type=int, default=8,
                       help='Number of worker threads')
    
    # Optimization parameters
    parser.add_argument('--optimizer', type=str, default='AdamW',
                       help='Optimizer (SGD, Adam, AdamW, etc.)')
    parser.add_argument('--lr0', type=float, default=0.01,
                       help='Initial learning rate')
    parser.add_argument('--lrf', type=float, default=0.01,
                       help='Final learning rate')
    parser.add_argument('--momentum', type=float, default=0.937,
                       help='SGD momentum/Adam beta1')
    parser.add_argument('--weight-decay', type=float, default=0.0005,
                       help='Optimizer weight decay')
    parser.add_argument('--warmup-epochs', type=float, default=3.0,
                       help='Warmup epochs')
    parser.add_argument('--warmup-momentum', type=float, default=0.8,
                       help='Warmup initial momentum')
    parser.add_argument('--warmup-bias-lr', type=float, default=0.1,
                       help='Warmup initial bias lr')
    
    # Loss parameters
    parser.add_argument('--box', type=float, default=7.5,
                       help='Box loss gain')
    parser.add_argument('--cls', type=float, default=0.5,
                       help='Class loss gain')
    parser.add_argument('--dfl', type=float, default=1.5,
                       help='Distribution focal loss gain')
    parser.add_argument('--pose', type=float, default=12.0,
                       help='Pose loss gain')
    parser.add_argument('--kobj', type=float, default=2.0,
                       help='Keypoint objectness loss gain')
    parser.add_argument('--label-smoothing', type=float, default=0.0,
                       help='Label smoothing epsilon')
    parser.add_argument('--nbs', type=int, default=64,
                       help='Nominal batch size')
    
    # Augmentation parameters
    parser.add_argument('--hsv-h', type=float, default=0.015,
                       help='HSV-Hue augmentation (fraction)')
    parser.add_argument('--hsv-s', type=float, default=0.7,
                       help='HSV-Saturation augmentation (fraction)')
    parser.add_argument('--hsv-v', type=float, default=0.4,
                       help='HSV-Value augmentation (fraction)')
    parser.add_argument('--degrees', type=float, default=0.0,
                       help='Image rotation (+/- deg)')
    parser.add_argument('--translate', type=float, default=0.1,
                       help='Image translation (+/- fraction)')
    parser.add_argument('--scale', type=float, default=0.5,
                       help='Image scale (+/- gain)')
    parser.add_argument('--shear', type=float, default=0.0,
                       help='Image shear (+/- deg)')
    parser.add_argument('--perspective', type=float, default=0.0,
                       help='Image perspective (+/- fraction)')
    parser.add_argument('--flipud', type=float, default=0.0,
                       help='Image flip up-down (probability)')
    parser.add_argument('--fliplr', type=float, default=0.5,
                       help='Image flip left-right (probability)')
    parser.add_argument('--mosaic', type=float, default=1.0,
                       help='Image mosaic (probability)')
    parser.add_argument('--mixup', type=float, default=0.0,
                       help='Image mixup (probability)')
    parser.add_argument('--copy-paste', type=float, default=0.0,
                       help='Segment copy-paste (probability)')
    
    args = parser.parse_args()
    
    # Run training
    results = train_model(args)
    
    if results:
        print("\n🎯 Training Summary:")
        print("=" * 50)
        print(f"📁 Results saved to: runs/train/{args.name}")
        print("📋 Next steps:")
        print("1. Run evaluation: python evaluate_model.py")
        print("2. Test inference: python -c \"from ultralytics import YOLO; YOLO('runs/train/pcb_defect_detection/weights/best.pt').predict('path/to/image.jpg')\"")
        print("3. Start web app: streamlit run app.py")

if __name__ == "__main__":
    main()
