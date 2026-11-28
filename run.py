import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
web_dir = os.path.join(BASE_DIR, "web")
if web_dir not in sys.path:
    sys.path.insert(0, web_dir)

os.chdir(web_dir)

# Check if model exists (tflite is bundled in repo for ultra-fast low-memory startup)
model_tflite = os.path.join(web_dir, "mask_detection_model.tflite")
model_h5 = os.path.join(web_dir, "mask_detection_model.h5")
model_keras = os.path.join(web_dir, "mask_detection_model.keras")

if not os.path.exists(model_tflite) and not os.path.exists(model_h5) and not os.path.exists(model_keras):
    print("Pre-trained model not found. Automatically training now (takes ~15 seconds)...")
    import train

from app import app

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Face Mask Detection Web Server at http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
