import os
import time
import base64
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request

# Suppress excessive TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
template_dir = os.path.join(BASE_DIR, 'templates')
static_dir = os.path.join(BASE_DIR, 'static')

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

# Define classes
classes = ["Wearing Mask", "Not Wearing Mask"]

# 1. Try loading high-efficiency TFLite model first (extremely low RAM: ~25MB vs 350MB)
interpreter = None
in_idx = None
out_idx = None
model = None

tflite_candidates = [
    os.path.join(BASE_DIR, "mask_detection_model.tflite"),
    os.path.join(os.getcwd(), "mask_detection_model.tflite"),
    os.path.join(os.getcwd(), "web", "mask_detection_model.tflite")
]

for cand in tflite_candidates:
    if os.path.exists(cand):
        try:
            import tensorflow as tf
            interpreter = tf.lite.Interpreter(model_path=cand)
            interpreter.allocate_tensors()
            in_idx = interpreter.get_input_details()[0]['index']
            out_idx = interpreter.get_output_details()[0]['index']
            print(f"Loaded lightweight TFLite model from: {cand}")
            break
        except Exception as err:
            print(f"Failed to load TFLite model {cand}: {err}")

# 2. Fallback to Keras model if TFLite is unavailable
if interpreter is None:
    from tensorflow.keras.models import load_model
    keras_candidates = [
        os.path.join(BASE_DIR, "mask_detection_model.h5"),
        os.path.join(BASE_DIR, "mask_detection_model.keras"),
        os.path.join(os.getcwd(), "mask_detection_model.h5"),
        os.path.join(os.getcwd(), "web", "mask_detection_model.h5")
    ]
    for candidate in keras_candidates:
        if os.path.exists(candidate):
            try:
                model = load_model(candidate)
                print(f"Loaded Keras model from: {candidate}")
                break
            except Exception as err:
                print(f"Failed to load {candidate}: {err}")

if interpreter is None and model is None:
    print("WARNING: No pre-trained model found.")

# OpenCV Video Capture (for local desktop fallback)
camera = None

def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
    return camera

def detect_mask(frame):
    # Use TFLite interpreter if available
    if interpreter is not None:
        try:
            resized_frame = cv2.resize(frame, (224, 224))
            normalized_frame = resized_frame.astype(np.float32) / 255.0
            reshaped_frame = np.reshape(normalized_frame, (1, 224, 224, 3))
            interpreter.set_tensor(in_idx, reshaped_frame)
            interpreter.invoke()
            prediction = interpreter.get_tensor(out_idx)
            class_index = int(np.argmax(prediction))
            confidence = float(prediction[0][class_index])
            return classes[class_index], confidence
        except Exception as e:
            return str(e), 0.0

    # Fallback to Keras model
    if model is not None:
        try:
            resized_frame = cv2.resize(frame, (224, 224))
            normalized_frame = resized_frame.astype(np.float32) / 255.0
            reshaped_frame = np.reshape(normalized_frame, (1, 224, 224, 3))
            prediction = model.predict(reshaped_frame, verbose=0)
            class_index = int(np.argmax(prediction))
            confidence = float(prediction[0][class_index])
            return classes[class_index], confidence
        except Exception as e:
            return str(e), 0.0

    return "Model not loaded", 0.0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict_frame', methods=['POST'])
@app.route('/predict_upload', methods=['POST'])
def predict_frame():
    """Cloud-ready endpoint: receives client-side webcam frame (base64) or uploaded image file."""
    try:
        data = request.get_json(silent=True) or {}
        image_data = data.get('image')

        # Check if file was sent as multipart/form-data
        if not image_data and 'file' in request.files:
            file = request.files['file']
            image_bytes = file.read()
        elif image_data:
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            image_bytes = base64.b64decode(image_data)
        else:
            return jsonify({'error': 'No image provided'}), 400

        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Invalid image format'}), 400

        label, confidence = detect_mask(frame)
        return jsonify({
            'label': label,
            'confidence': round(confidence * 100, 2),
            'message': f"{label} ({confidence * 100:.1f}%)"
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def gen_placeholder_frame(message="Camera Unavailable"):
    """Generate a clean placeholder frame when local server camera is not accessible."""
    placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(placeholder, message, (80, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
    cv2.putText(placeholder, "Use browser camera or upload image above", (70, 270),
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
                "message": "Local camera not detected. Use the browser webcam or upload an image."
            }), 200
        
        label, confidence = detect_mask(frame)
        return jsonify({
            "message": f"{label} detected with {confidence*100:.2f}% confidence."
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
