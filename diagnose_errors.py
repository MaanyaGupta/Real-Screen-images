"""
diagnose_errors.py
-------------------
For each misclassified image (from your error list), show which SPECIFIC
features are most responsible — i.e. which features for that image look
more like the *wrong* class than the right one. This replaces guessing
("it's probably lighting") with a direct answer ("it's colorfulness and
highlight_ratio, off by 2.1 and 1.8 std devs").

Usage:
    python diagnose_errors.py --data_dir dataset
"""
import argparse
import numpy as np
from train import load_dataset
from features import extract_from_path, FEATURE_NAMES
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="dataset")
    ap.add_argument("--model_family", default="random_forest",
                     choices=["logreg", "random_forest", "gboost", "linear_svm"],
                     help="must match whichever model train.py picked as best")
    args = ap.parse_args()

    paths, y = load_dataset(args.data_dir)
    print(f"Extracting features for {len(paths)} images...")
    X = np.array([extract_from_path(p) for p in paths])
    mean, std = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mean) / std

    # class-conditional means in standardized space
    real_mean = Xs[y == 0].mean(axis=0)
    screen_mean = Xs[y == 1].mean(axis=0)

    n_folds = max(min(5, np.bincount(y).min()), 2)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    if args.model_family == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif args.model_family == "random_forest":
        clf = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42)
    elif args.model_family == "gboost":
        clf = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.1)
    else:
        clf = CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000))

    probs = cross_val_predict(clf, Xs, y, cv=skf, method="predict_proba")[:, 1]
    preds = (probs > 0.5).astype(int)

    label_name = {0: "real", 1: "screen"}
    wrong_idx = [i for i in range(len(y)) if preds[i] != y[i]]
    # sort by confidence of the mistake (most confidently wrong first)
    wrong_idx.sort(key=lambda i: -abs(probs[i] - y[i]))

    print(f"\n{len(wrong_idx)} misclassified images — feature-level breakdown:\n")
    for i in wrong_idx:
        true_label = label_name[y[i]]
        pred_label = label_name[preds[i]]
        print(f"### {paths[i]}  |  true={true_label}  pred={pred_label}  score={probs[i]:.3f}")

        # for each feature, how far is this image from its TRUE class's mean,
        # vs how far is it from the OTHER class's mean? Large positive
        # "wrong_pull" means this feature is pulling the image toward the
        # wrong class.
        true_class_mean = real_mean if y[i] == 0 else screen_mean
        other_class_mean = screen_mean if y[i] == 0 else real_mean

        dist_to_true = np.abs(Xs[i] - true_class_mean)
        dist_to_other = np.abs(Xs[i] - other_class_mean)
        wrong_pull = dist_to_true - dist_to_other  # positive = closer to wrong class

        order = np.argsort(-wrong_pull)
        for j in order[:5]:
            name = FEATURE_NAMES[j]
            print(f"    {name:25s} value(z)={Xs[i, j]:+.2f}   "
                  f"true_class_mean(z)={true_class_mean[j]:+.2f}   "
                  f"other_class_mean(z)={other_class_mean[j]:+.2f}   "
                  f"wrong_pull={wrong_pull[j]:+.2f}")
        print()


if __name__ == "__main__":
    main()