"""
ablate_features.py
-------------------
Compares CV accuracy using the ORIGINAL validated feature subset vs the FULL
feature set, on the same dataset, same model. Tells you whether the newer
features (power_law, rgb_correlation, gradient_entropy, texture_regularity,
brightness_uniformity, local_color_range) are actually helping or just
adding noise now that the dataset includes harder, more ambiguous examples.

Usage:
    python ablate_features.py --data_dir dataset
"""
import argparse
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from train import load_dataset
from features import extract_from_path, FEATURE_NAMES

ORIGINAL_FEATURES = [
    "fft_peak_score", "fft_high_freq_ratio",
    "lap_var_global", "lap_local_uniformity",
    "sat_mean", "sat_std", "highlight_ratio", "shadow_ratio", "clip_ratio", "colorfulness",
    "noise_std", "edge_density",
    "chroma_fft_peak", "focus_gradient_strength", "dq_signature",
]

NEW_FEATURES = [
    "brightness_uniformity", "local_color_range",
    "power_law_slope", "power_law_residual",
    "rgb_correlation", "gradient_entropy", "texture_regularity",
]


def evaluate(X, y, label):
    mean, std = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mean) / std
    n_folds = max(min(5, np.bincount(y).min()), 2)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    clf = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.1, random_state=42)
    y_pred = cross_val_predict(clf, Xs, y, cv=skf, method="predict")
    y_prob = cross_val_predict(clf, Xs, y, cv=skf, method="predict_proba")[:, 1]
    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, zero_division=0)
    auc = roc_auc_score(y, y_prob)
    print(f"[{label}] n_features={X.shape[1]:2d}  Acc={acc*100:.1f}%  F1={f1:.3f}  AUC={auc:.3f}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="dataset")
    args = ap.parse_args()

    paths, y = load_dataset(args.data_dir)
    print(f"{len(paths)} images, extracting full feature set once...")
    X_full = np.array([extract_from_path(p) for p in paths])
    name_to_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}

    orig_idx = [name_to_idx[n] for n in ORIGINAL_FEATURES if n in name_to_idx]
    new_idx = [name_to_idx[n] for n in NEW_FEATURES if n in name_to_idx]

    print()
    acc_orig = evaluate(X_full[:, orig_idx], y, "ORIGINAL features only")
    acc_full = evaluate(X_full, y, "FULL feature set (orig + new)")

    print(f"\nDelta: {(acc_full - acc_orig) * 100:+.1f} percentage points from adding the 7 new features")

    # Curated subset: original + only the two features that individually helped
    curated_idx = orig_idx + [name_to_idx["gradient_entropy"], name_to_idx["local_color_range"]]
    print()
    evaluate(X_full[:, curated_idx], y, "CURATED: original + gradient_entropy + local_color_range")

    # Also try each new feature added individually to original set, to see which help/hurt
    print("\n--- adding each new feature individually to the original set ---")
    for n in NEW_FEATURES:
        if n not in name_to_idx:
            continue
        idx = orig_idx + [name_to_idx[n]]
        evaluate(X_full[:, idx], y, f"original + {n}")


if __name__ == "__main__":
    main()