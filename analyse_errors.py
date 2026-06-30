"""
analyse_errors.py
------------------
Runs cross-validated predictions on your dataset and prints the worst
misclassifications, sorted by confidence, so you can actually go look at
those specific images and see WHY they fail (lighting? screen type? angle?).

It also copies false positives and false negatives to analysis/ directory
for manual inspection.

Usage:
    python analyse_errors.py --data_dir dataset
"""
import argparse
import os
import shutil
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from train import load_dataset
from features import extract_from_path, FEATURE_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="dataset")
    ap.add_argument("--out_dir", default="analysis")
    args = ap.parse_args()

    paths, y = load_dataset(args.data_dir)
    print(f"Extracting features for {len(paths)} images...")
    X = np.array([extract_from_path(p) for p in paths])
    mean, std = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mean) / std

    n_folds = max(min(5, np.bincount(y).min()), 2)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    
    probs = np.zeros(len(y))
    folds = np.zeros(len(y), dtype=int)
    
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(Xs, y)):
        clf.fit(Xs[train_idx], y[train_idx])
        probs[test_idx] = clf.predict_proba(Xs[test_idx])[:, 1]
        folds[test_idx] = fold_idx + 1
        
    preds = (probs > 0.5).astype(int)

    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds, zero_division=0)
    rec = recall_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)
    
    fp_dir = Path(args.out_dir) / "false_positive"
    fn_dir = Path(args.out_dir) / "false_negative"
    
    # Clean up directories if they exist
    if fp_dir.exists():
        shutil.rmtree(fp_dir)
    if fn_dir.exists():
        shutil.rmtree(fn_dir)
        
    os.makedirs(fp_dir, exist_ok=True)
    os.makedirs(fn_dir, exist_ok=True)

    label_name = {0: "real", 1: "screen"}
    misclassified = []
    
    fp_count = 0
    fn_count = 0

    for i in range(len(y)):
        if y[i] != preds[i]:
            misclassified.append((paths[i], label_name[y[i]], label_name[preds[i]], probs[i], folds[i]))
            src = paths[i]
            filename = Path(src).name
            if preds[i] == 1:
                # False Positive (True: real, Pred: screen)
                shutil.copy(src, fp_dir / filename)
                fp_count += 1
            else:
                # False Negative (True: screen, Pred: real)
                shutil.copy(src, fn_dir / filename)
                fn_count += 1

    # Sort by how confident the model was in its error
    misclassified.sort(key=lambda x: -abs(x[3] - (1 if x[1] == "screen" else 0)))

    print("\n=== Model Metrics (Random Forest CV) ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"False Positives: {fp_count}")
    print(f"False Negatives: {fn_count}")
    print("============================================\n")

    print(f"{len(misclassified)} / {len(y)} misclassified\n")
    print(f"{'File':35s} | {'True':6s} | {'Pred':6s} | {'Prob':5s} | Fold")
    print("-" * 65)
    for p, t, pr, prob, fold in misclassified:
        print(f"{Path(p).name:35s} | {t:6s} | {pr:6s} | {prob:.3f} | {fold}")

    print(f"\nMisclassified images copied to {args.out_dir}/")

if __name__ == "__main__":
    main()