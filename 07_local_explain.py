"""
Script 07 — Local Explanation (SHAP Waterfall + Force Plot)
Phân tích 3 case điển hình: best, misclassified, uncertain.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import entropy
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from labels_vi import t, vi

plt.style.use("seaborn-v0_8-whitegrid")

DATA_CSV = Path("data/engineered_traits.csv")
from labels_vi import fig_dir as _fig_dir
FIG_DIR = _fig_dir()

FEATURES = ["length", "width", "volume", "inclination", "curvature", "aspect_ratio"]


def prepare_and_train(df: pd.DataFrame):
    target_col = "svi_group"
    le = LabelEncoder()
    df = df.dropna(subset=FEATURES + [target_col]).copy()
    y = le.fit_transform(df[target_col])
    X = df[FEATURES].reset_index(drop=True)
    counts = np.bincount(y)
    can_stratify = counts.min() >= 2
    if not can_stratify:
        print("Warning: class(es) with <2 samples — stratify disabled")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y if can_stratify else None, random_state=42
    )
    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    return rf, X_train, X_test, y_train, y_test, le


def find_cases(rf, X_test, y_test):
    proba = rf.predict_proba(X_test)
    predicted = rf.predict(X_test)
    y_arr = np.array(y_test)
    correct_mask = predicted == y_arr

    # Best: correct + highest confidence
    correct_idx = np.where(correct_mask)[0]
    best_local = proba[correct_idx].max(axis=1).argmax()
    best_idx = correct_idx[best_local]

    # Misclassified: first wrong
    wrong_arr = np.where(~correct_mask)[0]
    no_wrong = len(wrong_arr) == 0
    wrong_idx = best_idx if no_wrong else wrong_arr[0]

    # Uncertain: max entropy
    entropies = entropy(proba.T)
    uncertain_idx = entropies.argmax()

    print(f"Best case idx={best_idx}, confidence={proba[best_idx].max():.3f}")
    if no_wrong:
        print("No misclassified samples — skipping wrong case (reusing best_idx as placeholder)")
    else:
        print(f"Wrong case idx={wrong_idx}")
    print(f"Uncertain case idx={uncertain_idx}, entropy={entropies[uncertain_idx]:.3f}")

    return best_idx, wrong_idx, uncertain_idx, predicted


def main():
    df = pd.read_csv(DATA_CSV)
    rf, X_train, X_test, y_train, y_test, le = prepare_and_train(df)
    class_names = le.classes_.tolist()

    explainer = shap.TreeExplainer(rf)
    vi_features = [vi(f) for f in FEATURES]
    # Rename X_test columns to current language for SHAP display
    X_test_vi = X_test.rename(columns={f: vi(f) for f in FEATURES})
    shap_values = explainer(X_test_vi)

    best_idx, wrong_idx, uncertain_idx, predicted = find_cases(rf, X_test, y_test)

    cases = [
        (best_idx, "best", t("Bông dự đoán đúng (Độ tin cậy cao nhất)",
                              "Correct prediction (Highest confidence)")),
        (wrong_idx, "wrong", t("Bông dự đoán sai", "Misclassified spike")),
        (uncertain_idx, "uncertain", t("Bông không chắc chắn (Độ không chắc cao nhất)",
                                       "Uncertain prediction (Highest entropy)")),
    ]

    for idx, lbl, title in cases:
        pred_class = predicted[idx]
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(shap_values[idx, :, pred_class], show=False)
        plt.title(t(
            f"Giải thích Cục bộ (SHAP) — {title}\nDự đoán: {class_names[pred_class]}",
            f"Local Explanation (SHAP) — {title}\nPredicted: {class_names[pred_class]}"
        ), fontsize=12)
        plt.tight_layout()
        out = FIG_DIR / f"fig_13_waterfall_{lbl}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {out}")



if __name__ == "__main__":
    main()
