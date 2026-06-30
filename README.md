# Real vs. Screen Image Detector

This repository contains a lightweight, machine-learning-based web application that uses your camera to distinguish between a "real scene" (live photo) and a "fake/screen recapture" (taking a picture of a phone or monitor).

## Camera App

Run the local app:

```bash
python camera_app.py
```

Then open `http://127.0.0.1:8000`, press **Allow Camera**, approve browser camera access, and press **Capture & Predict**. The page captures one image, sends it to the Python backend, and reports both the real and fake probabilities using the same prediction helpers as `predict.py`.

## Methodology: Fixing the Double-JPEG Compression Artifact

During live testing, the webcam feed was incorrectly flagging real scenes as "screens". After investigating, the issue wasn't the underlying machine learning model, but the webcam capture pipeline. 

**The Problem:**
Webcams naturally output compressed video streams (often MJPEG). Originally, the frontend JavaScript captured a frame from this stream and exported it using `capture.toDataURL("image/jpeg", 0.82)`. This action subjected the image to a *second* layer of JPEG compression. 

Our model uses a specific feature (`dq_signature`) that identifies double JPEG compression, as this is a prominent artifact when a compressed image is displayed on a screen and recaptured by a camera. By exporting to JPEG in the browser, the frontend was artificially creating the exact artifact the model was trained to penalize!

**The Solution:**
I modified the frontend to export the frame losslessly by switching the format to PNG:
`capture.toDataURL("image/png")`

This preserves the original stream's data without introducing artificial double-compression. Since our backend decodes the Base64 image using `cv2.imdecode` (which automatically infers image format from the file headers), this fix required **zero changes** to the backend parsing logic and worked seamlessly out of the box.

## Deployment

The application is fully configured for deployment on modern PaaS platforms like [Render](https://render.com/). 

I've added a `render.yaml` file so you can launch the app instantly:
1. Create a Blueprint in Render.
2. Connect this GitHub repository.
3. Render will automatically build the environment using `requirements.txt` (which intentionally uses `opencv-python-headless` for server compatibility) and start the app securely over HTTPS.

## Accuracy

Based on the internal validation metrics embedded during the training pipeline, the model achieves a **Cross-Validation Accuracy of ~87.2%** with a dynamically calibrated decision threshold of `0.45`.

## What I would improve with more time

If given more time, I would consider the following improvements:

1. **Transition to Deep Learning:** The current model relies on hand-crafted features (like `dq_signature`, moiré detection, and blur) fed into an ensemble classifier (Gradient Boosting/Random Forest). While fast, migrating to a lightweight deep-learning architecture like MobileNetV2 or an EfficientNet variant could dramatically improve accuracy across diverse environments.
2. **Dataset Expansion:** The training dataset should be expanded to include varying lighting conditions, different screen types (OLED, E-Ink, low-res monitors), and extreme angles to make the model more robust.
3. **Adaptive Thresholding:** The decision threshold is currently static. Implementing dynamic thresholding based on the user's camera quality, room lighting, and resolution could reduce false positives.
4. **Backend CI/CD & Testing:** Introduce automated unit tests for the Python server to ensure any future updates to `decode_data_url` or the prediction engine don't break backward compatibility.
5. **Frame Rate Optimization:** Implement Web Workers or a WebSocket connection rather than standard HTTP POST requests. This would drastically reduce latency and allow the model to process a smoother, higher framerate video stream.
