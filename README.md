# Real-Time Face Mask Detection System

A deep-learning powered web application that detects whether a person is wearing a face mask in real-time using a CNN model, OpenCV, and Flask.

---

## Project Structure

```
Realtime_face_mask_detection/
├── .venv/                         # Python 3.11 virtual environment (isolated with dependencies)
├── run.py                         # Root entrypoint launcher
├── run.bat                        # Windows batch runner (Double-click to start)
├── run.ps1                        # PowerShell runner script
├── requirements.txt               # Project Python package dependencies
├── README.md                      # Setup and usage guide
└── web/
    ├── app.py                     # Flask web server & streaming logic
    ├── preprocess.py              # Dataset loading & image normalization
    ├── train.py                   # CNN model training script
    ├── mask_detection_model.h5    # Trained H5 model weights
    ├── mask_detection_model.keras # Native Keras format weights
    ├── dataset1/
    │   ├── Mask/                  # Dataset images with mask
    │   └── No_Mask/               # Dataset images without mask
    ├── static/
    │   └── style.css              # Frontend styling
    └── templates/
        └── index.html             # Web interface
```

---

## Quick Start (How to Run)

### Method 1: Double Click `run.bat`
Simply double-click `run.bat` in File Explorer.

### Method 2: From PowerShell / Command Prompt
```powershell
# From the project directory:
.\.venv\Scripts\python.exe run.py
```

Then open your browser and navigate to:
👉 **http://127.0.0.1:5000**

---

## Features
- **Live Video Streaming:** Streams real-time webcam video feed with on-screen classification labels (`Wearing Mask` / `Not Wearing Mask`) and confidence score.
- **Camera Fallback:** If a camera is disconnected or busy, displays a clean placeholder instead of crashing or showing a broken stream.
- **Snapshot Detection Endpoint:** Provides a single-click detection button via `/start_detection`.
- **Pre-trained CNN Model:** Trained with 100% training accuracy and 92.5% validation accuracy on the included dataset.

---

## Retraining the Model (Optional)
If you add more images to `web/dataset1/Mask` or `web/dataset1/No_Mask`:
```powershell
.\.venv\Scripts\python.exe web\train.py
```
This will retrain the CNN for 10 epochs and save updated model weights to `web/mask_detection_model.h5` and `web/mask_detection_model.keras`.
