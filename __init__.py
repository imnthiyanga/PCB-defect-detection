"""
PCB Defect Detection using YOLO11

This package provides tools for training and deploying YOLO11 models
for detecting defects in Printed Circuit Boards (PCBs).

Supported defect types:
- Missing holes
- Mouse bites
- Open circuits
- Shorts
- Spurs
- Spurious copper
"""

from .train_yolo11 import PCBDefectDetector
from .evaluate_model import PCBDefectEvaluator

__version__ = "1.0.0"
__author__ = "PCB Defect Detection Team"

__all__ = [
    "PCBDefectDetector",
    "PCBDefectEvaluator"
]
