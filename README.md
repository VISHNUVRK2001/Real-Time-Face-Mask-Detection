# Real-Time Face Mask Detection System

A deep-learning powered web application that detects whether a person is wearing a face mask in real-time using a Convolutional Neural Network (CNN), OpenCV, and Flask.

---

## 🌟 Features

- **📷 Cloud-Ready Browser Webcam:** Directly accesses the user's camera in the browser using HTML5 `getUserMedia`. Works when deployed to cloud platforms (Render, AWS, etc.) without requiring server hardware cameras!
- **🖼️ Photo Upload Mode:** Drag and drop or upload any photo to test mask detection immediately on mobile or desktop.
- **🖥️ Local Server OpenCV Stream:** Includes OpenCV video streaming pipeline for local desktop execution with fallback placeholders.
- **🛡️ High Accuracy CNN Model:** Trained on mask and no-mask datasets with 99%+ prediction confidence.
- **🚀 1-Click Cloud Deployment:** Pre-configured with `Procfile` and `render.yaml` for instant deployment on [Render](https://render.com).

---

## 📂 Project Structure

```
Realtime_face_mask_detection/
├── .venv/                         # Python 3.11 virtual environment
├── run.py                         # Root entrypoint launcher & auto-trainer
├── run.bat                        # Windows batch runner (Double-click to start)
├── run.ps1                        # PowerShell runner script
├── Procfile                       # Gunicorn production start command for Render
├── render.yaml                    # Render blueprint specification
├── requirements.txt               # Production Python package dependencies
├── README.md                      # Setup and deployment guide
└── web/
    ├── app.py                     # Flask web server & prediction endpoints
    ├── preprocess.py              # Dataset loading & image normalization
    ├── train.py                   # CNN model training script
    ├── mask_detection_model.h5    # Trained model weights (auto-generated)
    ├── dataset1/
    │   ├── Mask/                  # Dataset images with mask
    │   └── No_Mask/               # Dataset images without mask
    ├── static/
    │   └── style.css              # Modern UI styling
    └── templates/
        └── index.html             # Multi-tab web interface
```

---

## 💻 Running Locally

### Option 1: Double-Click
Double-click `run.bat` in File Explorer.

### Option 2: Command Line
```powershell
.\.venv\Scripts\python.exe run.py
```
Then navigate to: **http://127.0.0.1:5000**

---

## ☁️ How to Deploy (Render vs. Vercel)

### 🥇 Recommended: Deploy to Render (Free Web Service)
Render is the ideal platform for this app because it supports persistent Python processes, TensorFlow, and Gunicorn.

1. Go to **[dashboard.render.com](https://dashboard.render.com/)** and sign in with GitHub.
2. Click **New +** > **Web Service**.
3. Select your repository: `VISHNUVRK2001/Real-Time-Face-Mask-Detection`.
4. Configure the settings:
   - **Environment:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn -w 1 -b 0.0.0.0:$PORT run:app`
   - **Instance Type:** `Free`
5. Click **Create Web Service**.
6. Render will build the environment and provide you with a live URL (e.g., `https://real-time-face-mask-detection.onrender.com`).

---

### ⚠️ Why Not Vercel for the Python Backend?
- **Vercel Serverless Function Limit:** Vercel serverless functions have a strict **50 MB** (max 250 MB uncompressed) package size limit.
- **TensorFlow Bundle Size:** TensorFlow alone exceeds 400 MB, causing Vercel deployments to fail with `FUNCTION_PAYLOAD_TOO_LARGE`.
- **How Vercel *Can* Be Used:** If you want to host on Vercel, the best architecture is to deploy the Flask/TensorFlow backend on **Render** (or Hugging Face Spaces) and connect the Vercel frontend to your Render API.
