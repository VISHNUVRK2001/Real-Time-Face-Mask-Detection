import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
web_dir = os.path.join(BASE_DIR, "web")
if web_dir not in sys.path:
    sys.path.insert(0, web_dir)

os.chdir(web_dir)

# Auto-train model on first run if weights are not present
model_h5 = os.path.join(web_dir, "mask_detection_model.h5")
model_keras = os.path.join(web_dir, "mask_detection_model.keras")
if not os.path.exists(model_h5) and not os.path.exists(model_keras):
    print("Pre-trained model not found. Automatically training now (takes ~15 seconds)...")
    import train

from app import app

if __name__ == '__main__':
    print("Starting Face Mask Detection Web Server at http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False)
