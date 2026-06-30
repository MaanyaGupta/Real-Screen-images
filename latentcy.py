"""
profile_latency.py
-------------------
Run this on YOUR machine to see where predict.py's time actually goes.
Separates: (1) import overhead, (2) model loading, (3) feature extraction,
(4) inference -- since each has a different fix.

Usage:
    python profile_latency.py dataset/real/IMG_7647.jpg
"""
import sys
import time

t_start = time.time()
import cv2
import numpy as np
import joblib
t_imports = time.time()

from features import extract_from_path
t_local_import = time.time()


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/real/IMG_7647.jpg"

    t0 = time.time()
    bundle = joblib.load("model.joblib")
    t1 = time.time()

    x = extract_from_path(img_path)
    t2 = time.time()

    x_scaled = (x - bundle["scaler_mean"]) / bundle["scaler_std"]
    score = bundle["model"].predict_proba([x_scaled])[0][1]
    t3 = time.time()

    print(f"cv2/numpy/joblib import:     {(t_imports - t_start)*1000:6.1f} ms  (paid once per process)")
    print(f"features.py import:          {(t_local_import - t_imports)*1000:6.1f} ms  (paid once per process)")
    print(f"model.joblib load:           {(t1 - t0)*1000:6.1f} ms  (paid once per process)")
    print(f"feature extraction:          {(t2 - t1)*1000:6.1f} ms  <-- the real per-image cost")
    print(f"model inference (predict):   {(t3 - t2)*1000:6.1f} ms  <-- the real per-image cost")
    print(f"\nscore: {score:.4f}")
    print(f"\n'Cold start' total (what a single `python predict.py` call pays): "
          f"{(t3 - t_start)*1000:.1f} ms")
    print(f"'Warm' per-image cost (if model/imports are loaded once, many images processed): "
          f"{(t3 - t1)*1000:.1f} ms")


if __name__ == "__main__":
    main()