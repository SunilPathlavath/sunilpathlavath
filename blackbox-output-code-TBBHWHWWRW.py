# streamlit_app.py
import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import io

# Page config
st.set_page_config(
    page_title="Crack Detection",
    page_icon="🕵️",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    return YOLO('yolov11n.pt')  # Your trained model

model = load_model()

st.title("🕵️ **YOLOv11 Crack Detection System**")
st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Settings")
confidence = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.1)
img_size = st.sidebar.slider("Image Size", 320, 1280, 640, 64)

# File uploader
uploaded_file = st.file_uploader(
    "Choose an image...", 
    type=['png', 'jpg', 'jpeg'],
    help="Upload concrete/bridge surface images"
)

if uploaded_file is not None:
    # Display original image
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(uploaded_file, caption="Original Image", use_column_width=True)
    
    with col2:
        with st.spinner("Detecting cracks..."):
            # Read image
            image = Image.open(uploaded_file)
            image_np = np.array(image)
            
            # Run inference
            results = model(image_np, conf=confidence, imgsz=img_size, verbose=False)
            
            # Display result
            annotated_image = results[0].plot()
            st.image(annotated_image, caption="Cracks Detected", use_column_width=True)
            
            # Detection stats
            st.subheader("📊 Detection Results")
            boxes = results[0].boxes
            if boxes is not None:
                num_detections = len(boxes)
                confidences = boxes.conf.cpu().numpy()
                avg_conf = np.mean(confidences)
                
                st.metric("Cracks Found", num_detections)
                st.metric("Average Confidence", f"{avg_conf:.3f}")
                
                st.write("**Individual Detections:**")
                for i, (box, conf) in enumerate(zip(boxes.xyxy, confidences)):
                    x1, y1, x2, y2 = box.cpu().numpy()
                    st.write(f"**Crack {i+1}:** {conf[0]:.3f} confidence")
            else:
                st.success("✅ No cracks detected!")

# Webcam functionality
st.sidebar.header("📹 Webcam")
if st.sidebar.button("Start Webcam Detection"):
    st.sidebar.video("webcam_placeholder.mp4")  # Placeholder

# Run with: streamlit run streamlit_app.py