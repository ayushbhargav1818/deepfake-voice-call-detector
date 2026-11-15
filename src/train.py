"""Train and compare ML classifiers on real vs fake audio.

Expected data layout:
    data/raw/real/*.wav   (or .flac/.mp3)
    data/raw/fake/*.wav

Run:  python -m src.train
"""
import glob
import os
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import file_to_features

EXTS = ("wav", "flac", "mp3")


def collect(folder, label):
    X, y, groups = [], [], []
    files = [f for e in EXTS for f in glob.glob(os.path.join(folder, f"*.{e}"))]
    for i, f in enumerate(sorted(files)):
        feats = file_to_features(f)
        X.extend(feats)
        y.extend([label] * len(feats))
        groups.extend([f"{label}_{i}"] * len(feats))
    return X, y, groups


def eer(y_true, scores):
    """Equal Error Rate: point where false-accept rate == false-reject rate."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2


def main():
    Xr, yr, gr = collect("data/raw/real", 0)
    Xf, yf, gf = collect("data/raw/fake", 1)
    if not Xr or not Xf:
        raise SystemExit("Put audio files in data/raw/real and data/raw/fake first.")
    X, y, groups = np.array(Xr + Xf), np.array(yr + yf), np.array(gr + gf)

    # Split by FILE (not by segment) so segments of one recording never
    # appear in both train and test sets.
    files = np.unique(groups)
    file_label = np.array([int(f.split("_")[0]) for f in files])
    tr_files, te_files = train_test_split(files, test_size=0.2, stratify=file_label,
                                          random_state=42)
    tr = np.isin(groups, tr_files)
    X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[~tr], y[~tr]

    models = {
        "SVM": make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                               random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }

    best_name, best_model, best_eer = None, None, 1.0
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        e = eer(y_te, proba)
        print(f"\n=== {name} ===")
        print("Accuracy:", round(accuracy_score(y_te, pred), 4), "| EER:", round(e, 4))
        print(confusion_matrix(y_te, pred))
        print(classification_report(y_te, pred, target_names=["real", "fake"]))
        if e < best_eer:
            best_name, best_model, best_eer = name, m, e

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/voice_detector.joblib")
    print(f"\nSaved best model: {best_name} (EER {best_eer:.4f}) -> models/voice_detector.joblib")


if __name__ == "__main__":
    main()
