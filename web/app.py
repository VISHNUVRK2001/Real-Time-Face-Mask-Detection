import os
import time
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify
from tensorflow.keras.models import load_model

# Suppress excessive TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
template_dir = os.path.join(BASE_DIR, 'templates')
static_dir = os.path.join(BASE_DIR, 'static')

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

# Locate trained model (.h5 or .keras)
model = None
model_candidates = [
    os.path.join(BASE_DIR, "mask_detection_model.h5"),
    os.path.join(BASE_DIR, "mask_detection_model.keras"),
    os.path.join(os.getcwd(), "mask_detection_model.h5"),
    os.path.join(os.getcwd(), "mask_detection_model.keras"),
    os.path.join(os.getcwd(), "web", "mask_detection_model.h5")
]

for candidate in model_candidates:
    if os.path.exists(candidate):
        try:
            model = load_model(candidate)
            print(f"Loaded mask detection model from: {candidate}")
            break
        except Exception as err:
            print(f"Failed to load {candidate}: {err}")

if model is None:
    print("WARNING: Model not found. Please run train.py to generate mask_detection_model.h5")

# Define classes
classes = ["Wearing Mask", "Not Wearing Mask"]

# OpenCV Video Capture (lazy initialization / fault-tolerant)
camera = None

def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
    return camera

def detect_mask(frame):
    if model is None:
        return "Model not loaded (run train.py)", 0.0
    try:
        resized_frame = cv2.resize(frame, (224, 224))
        normalized_frame = resized_frame.astype(np.float32) / 255.0
        reshaped_frame = np.reshape(normalized_frame, (1, 224, 224, 3))
        
        # Predict without console spam (verbose=0)
        prediction = model.predict(reshaped_frame, verbose=0)
        class_index = int(np.argmax(prediction))
        confidence = float(prediction[0][class_index])

        return classes[class_index], confidence
    except Exception as e:
        return str(e), 0.0

@app.route('/')
def index():
    return render_template('index.html')

def gen_placeholder_frame(message="Camera Unavailable"):
    """Generate a clean placeholder frame when camera is not detected."""
    placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(placeholder, message, (80, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
    cv2.putText(placeholder, "Connect a webcam to enable live detection", (60, 270),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    _, buffer = cv2.imencode('.jpg', placeholder)
    return buffer.tobytes()

def gen_frames():
    while True:
        cam = get_camera()
        success = False
        frame = None
        if cam is not None and cam.isOpened():
            success, frame = cam.read()

        if not success or frame is None:
            # Yield placeholder frame instead of terminating stream
            frame_bytes = gen_placeholder_frame("Webcam not detected")
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(1.0)
            continue

        label, confidence = detect_mask(frame)
        color = (0, 255, 0) if "Wearing Mask" in label else (0, 0, 255)
        cv2.putText(frame, f"{label} ({confidence:.2f})", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_detection')
def start_detection():
    try:
        cam = get_camera()
        success = False
        frame = None
        if cam is not None and cam.isOpened():
            success, frame = cam.read()
        
        if not success or frame is None:
            return jsonify({
                "message": "Camera is currently not accessible. Please ensure a webcam is connected and permitted."
            }), 200
        
        label, confidence = detect_mask(frame)
        return jsonify({
            "message": f"{label} detected with {confidence*100:.2f}% confidence."
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
