# flask_app.py
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import base64
import io

app = Flask(__name__)
model = YOLO('yolov11n.pt')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    confidence = float(request.form.get('confidence', 0.5))
    
    # Read image
    image = Image.open(file.stream).convert('RGB')
    image_np = np.array(image)
    
    # Detect
    results = model(image_np, conf=confidence, verbose=False)
    annotated_image = results[0].plot()
    
    # Convert to base64
    buffered = io.BytesIO()
    annotated_image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    # Detection info
    detections = []
    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            detections.append({'bbox': [float(x1), float(y1), float(x2), float(y2)], 'conf': float(conf)})
    
    return jsonify({
        'image': img_str,
        'detections': detections,
        'count': len(detections)
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)