# PCB Defect Detection with YOLO11

A comprehensive machine learning project for detecting defects in Printed Circuit Boards (PCBs) using YOLO11 (You Only Look Once version 11).

## 🎯 Project Overview

This project implements an automated PCB defect detection system capable of identifying six types of common PCB manufacturing defects:

- **Missing Hole**: Holes that should be present but are missing
- **Mouse Bite**: Small indentations along PCB edges
- **Open Circuit**: Breaks in traces that should be continuous
- **Short**: Unwanted connections between separate traces
- **Spur**: Unwanted extensions or projections from traces
- **Spurious Copper**: Extra copper deposits in incorrect locations

## 📁 Project Structure

```
PCB-Defects-Detection/Digital-Approach/
├── Data/                           # Dataset directory
│   ├── data.yaml                  # YOLO dataset configuration
│   ├── train/                     # Training images and labels
│   ├── valid/                     # Validation images and labels
│   └── test/                      # Test images and labels (if available)
├── train_yolo11.py               # Main training script
├── evaluate_model.py             # Model evaluation and metrics
├── app.py                        # Streamlit web application
├── quick_start.py               # Quick start script
├── requirements.txt             # Python dependencies
├── models/                      # Saved model weights
├── runs/                        # Training and validation results
├── results/                     # Evaluation results and visualizations
└── logs/                        # Training logs
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Quick Start Script

```bash
python quick_start.py
```

This will guide you through the training process with interactive prompts.

### 3. Alternative: Manual Training

```bash
python train_yolo11.py
```

## 📊 Dataset Information

- **Total Classes**: 6 defect types
- **Format**: YOLO format with bounding box annotations
- **Image Size**: Various sizes (automatically resized during training)
- **Data Split**: Train/Validation/Test sets

## 🔧 Configuration

### Model Variants

You can choose from different YOLO11 model sizes:

- `yolo11n.pt` - Nano (fastest, smallest)
- `yolo11s.pt` - Small
- `yolo11m.pt` - Medium
- `yolo11l.pt` - Large
- `yolo11x.pt` - Extra Large (most accurate, slowest)

### Training Parameters

Key training parameters you can adjust:

- **Epochs**: Number of training iterations (default: 100)
- **Batch Size**: Images per batch (default: 16)
- **Image Size**: Input image resolution (default: 640)
- **Learning Rate**: Starting learning rate (default: 0.01)
- **Patience**: Early stopping patience (default: 50)

## 📈 Model Evaluation

After training, evaluate your model:

```bash
python evaluate_model.py
```

This will generate:
- Performance metrics (mAP, precision, recall, F1-score)
- Confusion matrix
- Class-wise performance analysis
- Prediction visualizations

## 🌐 Web Application

Launch the interactive web application:

```bash
streamlit run app.py
```

Features:
- Upload PCB images for real-time defect detection
- Adjustable confidence threshold
- Visual bounding box overlay
- Detection summary table

## 📋 Usage Examples

### Basic Training

```python
from train_yolo11 import PCBDefectDetector

# Initialize detector
detector = PCBDefectDetector()

# Load model
detector.load_model()

# Train with custom parameters
results = detector.train(
    epochs=150,
    batch_size=32,
    imgsz=640
)
```

### Model Evaluation

```python
from evaluate_model import PCBDefectEvaluator

# Initialize evaluator
evaluator = PCBDefectEvaluator("path/to/best.pt")

# Generate comprehensive report
report = evaluator.generate_report()

# Visualize predictions
evaluator.visualize_predictions("path/to/test/images")
```

### Inference

```python
from ultralytics import YOLO

# Load trained model
model = YOLO("runs/train/pcb_defect_detection/weights/best.pt")

# Run inference
results = model.predict("path/to/pcb/image.jpg", conf=0.25)
```

## 📊 Expected Results

After training, you should expect:

- **mAP@0.5**: 0.85-0.95 (depending on data quality and model size)
- **Training Time**: 2-6 hours (depending on dataset size and hardware)
- **Inference Speed**: 10-50 FPS (depending on model size and hardware)

## 🛠️ Hardware Requirements

### Minimum Requirements
- **RAM**: 8GB
- **Storage**: 10GB free space
- **GPU**: Not required (CPU training supported)

### Recommended Requirements
- **RAM**: 16GB or more
- **Storage**: 20GB free space
- **GPU**: NVIDIA GPU with 6GB+ VRAM (RTX 3060 or better)
- **CUDA**: Version 11.0 or later

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size
   - Use smaller model variant (yolo11n.pt)
   - Enable mixed precision training

2. **Slow Training**
   - Enable GPU training
   - Increase batch size (if memory allows)
   - Use data caching

3. **Poor Performance**
   - Increase training epochs
   - Verify data quality and annotations
   - Try data augmentation
   - Use larger model variant

### Data Quality Checklist

- [ ] Images are clear and well-lit
- [ ] Annotations are accurate and complete
- [ ] Dataset is balanced across classes
- [ ] No corrupted images or labels
- [ ] Proper train/validation split

## 📚 Additional Resources

- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
- [YOLO11 Paper](https://arxiv.org/abs/2305.09972)
- [PCB Defect Detection Best Practices](https://docs.roboflow.com/)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ultralytics](https://ultralytics.com/) for the YOLO11 implementation
- [Roboflow](https://roboflow.com/) for dataset management tools
- PCB manufacturing industry for defect classification standards

## 📞 Support

For questions and support:
- Create an issue in the repository
- Check the troubleshooting section
- Review the documentation

---

**Happy Detecting! 🔍✨**
