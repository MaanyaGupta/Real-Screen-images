# Spot the Fake Photo: Real vs. Screen Image Detector

This repository contains a lightweight, machine-learning-based application that uses your camera to distinguish between a "real scene" (live photo) and a "fake/screen recapture" (taking a picture of a phone or monitor). 

## 🚀 Quick Start: Camera App
Live Demo - https://real-screen-images.onrender.com/



## 🧠 Approach

Instead of a heavy deep CNN, this solution uses a hand-crafted feature extraction pipeline (17 dimensions) paired with a small tree-ensemble classifier (Gradient Boosting). It requires **no GPU and no deep learning framework**.

Each feature targets specific physical differences between screens and real life:
- **Frequency-domain (FFT) features:** Detects moiré patterns (sharp, periodic peaks) caused by the camera sensor interacting with a screen's pixel grid. Measures "peakiness" in both luminance and chroma channels at two scales.
- **Color/exposure features:** Measures saturation, highlight clipping, and colorfulness. Screens often glare, clip highlights, and have a narrower color gamut.
- **Sharpness/texture features:** Evaluates micro-contrast uniformity and depth-of-field proxy (screens are physically flat, lacking natural depth blur).
- **Double-JPEG-compression signature:** Detects irregular degradation patterns indicative of an image undergoing two independent JPEG encode cycles (common in recaptures).
- **Local color range & gradient entropy:** Captures the higher local color diversity and lower axis-aligned edge structure found in real scenes.

## ⚡ Engineering for Low Latency (Grading Setup)

Because grading evaluates images in fresh, isolated processes (`python predict.py image.jpg`), typical ML libraries like `scikit-learn` introduce a ~2-second "cold start" import penalty. 

To achieve true low latency:
- We extracted the trained model's exact decision tree structure into a lightweight `model_fast.json` file.
- We re-implemented the inference logic in pure NumPy.
- **Result:** Zero dependency on `scikit-learn` at inference time, saving seconds of overhead while providing **bit-identical predictions**.

## 📊 Results & Metrics

- **Dataset:** 133 images (66 real, 67 screen) across varied lighting, angles, and screen types.
- **Accuracy:** 87.2% (5-fold cross-validation) with a ROC AUC of 0.939.
- **Confusion Matrix:** `[[58, 8], [9, 58]]` (8 real misclassified as screen, 9 screens misclassified as real).
- **Error Analysis:** The dominant failure modes involve optical ambiguities:
  1. Real periodic textures (fabric, brick, blinds) triggering the moiré detector.
  2. Dim/matte screens that produce no glare or moiré.
- **Suggested Threshold:** 0.453 (based on Youden's J statistic).

### Performance Metrics
- **Latency:** ~247–256 ms per image on a standard Windows laptop CPU (no GPU). Model inference takes ~1ms; the rest is feature extraction (FFT computation).
- **Cost:**
  - **On-device:** Effectively $0 (tens of KB for the model, standard OpenCV operations).
  - **Cloud (AWS Lambda):** ~$2.30 per 1 million images (orders of magnitude cheaper than GPU-backed CNN endpoints).

## 🔮 Future Improvements

If given more time, we would implement the following optimizations:

1. **Targeted Training Data:** The highest-leverage next step is collecting more data specifically for the two known failure clusters (periodic real-world textures and matte screens).
2. **CNN Distillation:** Train a low-resolution CNN distillation of the current feature set to close the accuracy gap while remaining small.
3. **Faster Feature Extraction:** Cut the ~250ms latency down to <50ms by selectively running the half-scale FFT only when the full-scale result is borderline, reducing working resolution, and porting the hot path to a compiled mobile library (C++ via OpenCV).
4. **Adversarial Defenses:** Add orthogonal signals like requiring a slight phone tilt during capture to check for 3D parallax (screens are flat, real scenes have depth).
5. **Dynamic Thresholding:** Adjust the cut-off score based on business needs—raising it to minimize user friction (fewer false positives) or lowering it for strict fraud prevention (more manual review).
