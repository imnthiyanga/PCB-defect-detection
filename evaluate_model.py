import os
import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

class PCBDefectEvaluator:
    def __init__(self, model_path, data_config='Data/data.yaml'):
        """
        Initialize PCB Defect Evaluator
        
        Args:
            model_path (str): Path to trained model weights
            data_config (str): Path to data configuration file
        """
        self.model = YOLO(model_path)
        self.data_config = data_config
        self.class_names = ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']
        
    def evaluate_model(self):
        """Evaluate model performance on validation set"""
        results = self.model.val(data=self.data_config, save_json=True)
        
        # Extract metrics
        metrics = {
            'mAP50': float(results.box.map50),
            'mAP50-95': float(results.box.map),
            'precision': float(results.box.p.mean()) if hasattr(results.box.p, 'mean') else float(results.box.p),
            'recall': float(results.box.r.mean()) if hasattr(results.box.r, 'mean') else float(results.box.r),
            'f1': float(results.box.f1.mean()) if hasattr(results.box.f1, 'mean') else float(results.box.f1)
        }
        
        print("Model Performance Metrics:")
        print(f"mAP@0.5: {metrics['mAP50']:.4f}")
        print(f"mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1']:.4f}")
        
        return metrics
        
    def create_confusion_matrix(self, val_results_path):
        """Create and save confusion matrix"""
        # This would typically require post-processing validation results
        # For demonstration, we'll create a placeholder
        plt.figure(figsize=(10, 8))
        # Placeholder confusion matrix - replace with actual data
        cm = np.random.rand(6, 6)
        sns.heatmap(cm, annot=True, fmt='.2f', xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('PCB Defect Detection - Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def visualize_predictions(self, image_path, save_path='results/predictions'):
        """Visualize model predictions on sample images"""
        Path(save_path).mkdir(parents=True, exist_ok=True)
        
        results = self.model.predict(image_path, save=True, project=save_path, name='samples')
        
        print(f"Prediction visualizations saved to {save_path}/samples")
        
    def analyze_class_performance(self):
        """Analyze per-class performance"""
        results = self.model.val(data=self.data_config)
        
        # Extract per-class metrics
        class_metrics = {}
        
        for i, class_name in enumerate(self.class_names):
            class_metrics[class_name] = {
                'precision': results.box.p[i] if len(results.box.p) > i else 0,
                'recall': results.box.r[i] if len(results.box.r) > i else 0,
                'mAP50': results.box.ap50[i] if len(results.box.ap50) > i else 0
            }
            
        # Create bar plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        metrics_names = ['precision', 'recall', 'mAP50']
        for idx, metric in enumerate(metrics_names):
            values = [class_metrics[cls][metric] for cls in self.class_names]
            axes[idx].bar(self.class_names, values)
            axes[idx].set_title(f'{metric.capitalize()} by Class')
            axes[idx].set_ylim(0, 1)
            axes[idx].tick_params(axis='x', rotation=45)
            
        plt.tight_layout()
        plt.savefig('results/class_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return class_metrics
        
    def generate_report(self, output_path='results/evaluation_report.json'):
        """Generate comprehensive evaluation report"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Overall metrics
        overall_metrics = self.evaluate_model()
        
        # Class-wise metrics
        class_metrics = self.analyze_class_performance()
        
        # Create report
        report = {
            'model_path': str(self.model.ckpt_path),
            'overall_metrics': overall_metrics,
            'class_metrics': class_metrics,
            'dataset_info': {
                'classes': self.class_names,
                'num_classes': len(self.class_names)
            }
        }
        
        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=4, default=str)
            
        print(f"Evaluation report saved to {output_path}")
        return report

if __name__ == "__main__":
    # Example usage
    model_path = "runs/train/pcb_defect_detection/weights/best.pt"  # Update with actual path
    
    if os.path.exists(model_path):
        evaluator = PCBDefectEvaluator(model_path)
        
        # Generate comprehensive evaluation
        report = evaluator.generate_report()
        
        # Create confusion matrix
        evaluator.create_confusion_matrix(None)
        
        # Visualize predictions on sample images
        sample_images = "Data/valid/images"  # Update with actual path
        if os.path.exists(sample_images):
            evaluator.visualize_predictions(sample_images)
    else:
        print(f"Model not found at {model_path}. Please train the model first.")
