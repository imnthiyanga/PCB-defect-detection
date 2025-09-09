import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

class PCBDefectApp:
    def __init__(self):
        self.model = None
        self.class_names = ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']
        
    def load_model(self, model_path):
        """Load YOLO model"""
        try:
            self.model = YOLO(model_path)
            return True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
            
    def predict_image(self, image, conf_threshold=0.25):
        """Predict defects in image"""
        if self.model is None:
            return None, "Model not loaded"
            
        try:
            results = self.model.predict(image, conf=conf_threshold)
            return results[0], None
        except Exception as e:
            return None, f"Prediction error: {e}"
            
    def draw_predictions(self, image, results):
        """Draw bounding boxes and labels on image"""
        if results.boxes is None:
            return image
            
        img_copy = image.copy()
        
        for box in results.boxes:
            # Get coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            
            # Draw bounding box
            cv2.rectangle(img_copy, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            
            # Draw label
            label = f"{self.class_names[cls]}: {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(img_copy, (int(x1), int(y1) - label_size[1] - 10), 
                         (int(x1) + label_size[0], int(y1)), (0, 255, 0), -1)
            cv2.putText(img_copy, label, (int(x1), int(y1) - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                       
        return img_copy

def main():
    st.set_page_config(page_title="PCB Defect Detection", layout="wide")
    
    st.title("🔧 PCB Defect Detection with YOLO11")
    st.write("Upload PCB images to detect defects: missing holes, mouse bites, open circuits, shorts, spurs, and spurious copper.")
    
    # Initialize session state
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
        st.session_state.app = PCBDefectApp()
    
    app = st.session_state.app
    
    # Sidebar for model configuration
    st.sidebar.header("Configuration")
    
    model_path = st.sidebar.text_input(
        "Model Path", 
        value="runs/train/pcb_defect_detection/weights/best.pt",
        help="Path to trained YOLO11 model weights"
    )
    
    conf_threshold = st.sidebar.slider(
        "Confidence Threshold", 
        min_value=0.1, 
        max_value=1.0, 
        value=0.25, 
        step=0.05
    )
    
    # Auto-load model if it exists and not already loaded
    if not st.session_state.model_loaded and os.path.exists(model_path):
        with st.sidebar:
            with st.spinner("Loading model..."):
                if app.load_model(model_path):
                    st.session_state.model_loaded = True
                    st.success("✅ Model loaded successfully!")
                else:
                    st.error("❌ Failed to load model")
    
    # Manual model loading button
    if st.sidebar.button("🔄 Reload Model"):
        if os.path.exists(model_path):
            with st.sidebar:
                with st.spinner("Loading model..."):
                    if app.load_model(model_path):
                        st.session_state.model_loaded = True
                        st.success("✅ Model reloaded successfully!")
                    else:
                        st.session_state.model_loaded = False
                        st.error("❌ Failed to load model")
        else:
            st.sidebar.error("❌ Model file not found")
    
    # Show model status
    if st.session_state.model_loaded:
        st.sidebar.success("🤖 Model Ready")
    else:
        st.sidebar.warning("⚠️ No model loaded")
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a PCB image...", 
            type=['jpg', 'jpeg', 'png'],
            help="Upload a PCB image for defect detection"
        )
        
        if uploaded_file is not None:
            # Display original image
            image = Image.open(uploaded_file)
            st.image(image, caption="Original Image", use_container_width=True)
            
            # Convert PIL to OpenCV format
            img_array = np.array(image)
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img_cv = img_array
    
    with col2:
        st.header("Detection Results")
        
        if uploaded_file is not None and st.session_state.model_loaded:
            if st.button("🔍 Detect Defects", type="primary"):
                with st.spinner("Detecting defects..."):
                    # Save uploaded image temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                        image.save(tmp_file.name)
                        
                        # Predict
                        results, error = app.predict_image(tmp_file.name, conf_threshold)
                        
                        if error:
                            st.error(error)
                        elif results:
                            # Draw predictions
                            img_with_predictions = app.draw_predictions(img_cv, results)
                            img_rgb = cv2.cvtColor(img_with_predictions, cv2.COLOR_BGR2RGB)
                            
                            # Display result
                            st.image(img_rgb, caption="Detection Results", use_container_width=True)
                            
                            # Show detection summary
                            if results.boxes is not None:
                                st.subheader("Detected Defects:")
                                detections = []
                                for box in results.boxes:
                                    conf = box.conf[0].cpu().numpy()
                                    cls = int(box.cls[0].cpu().numpy())
                                    detections.append({
                                        'Class': app.class_names[cls],
                                        'Confidence': f"{conf:.2f}"
                                    })
                                
                                if detections:
                                    st.table(detections)
                                else:
                                    st.success("No defects detected!")
                            else:
                                st.success("No defects detected!")
                        
                        # Clean up temporary file (Windows-safe)
                        try:
                            os.unlink(tmp_file.name)
                        except PermissionError:
                            # File might be in use on Windows, try later
                            import time
                            time.sleep(0.1)
                            try:
                                os.unlink(tmp_file.name)
                            except:
                                pass  # Ignore if still can't delete
        
        elif uploaded_file is not None and not st.session_state.model_loaded:
            st.warning("⚠️ Please wait for the model to load automatically, or check the model path in the sidebar.")
    
    # Information section
    st.markdown("---")
    st.header("About PCB Defect Types")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("🕳️ Missing Hole")
        st.write("Holes that should be present but are missing from the PCB.")
        
        st.subheader("🔌 Open Circuit")
        st.write("Breaks in traces that should be continuous.")
    
    with col2:
        st.subheader("🦷 Mouse Bite")
        st.write("Small indentations along the edges of the PCB.")
        
        st.subheader("⚡ Short")
        st.write("Unwanted connections between traces that should be separate.")
    
    with col3:
        st.subheader("🔧 Spur")
        st.write("Unwanted extensions or projections from traces.")
        
        st.subheader("💎 Spurious Copper")
        st.write("Extra copper deposits where they shouldn't be.")

if __name__ == "__main__":
    main()
