"""
Script 05 — SHAP Global Explanation
Random Forest + SHAP TreeExplainer. Global feature importance.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import numpy as np

from labels_vi import t, vi

plt.style.use("seaborn-v0_8-whitegrid")

DATA_CSV = Path("data/engineered_traits.csv")
from labels_vi import fig_dir as _fig_dir
FIG_DIR = _fig_dir()
REPORT_DIR = Path("outputs/reports")

FEATURES = ["length", "width", "volume", "inclination", "curvature", "aspect_ratio"]


def prepare_data(df: pd.DataFrame):
    target_col = "svi_group"
    df = df.dropna(subset=FEATURES + [target_col]).copy()

    le = LabelEncoder()
    y = le.fit_transform(df[target_col])
    X = df[FEATURES].reset_index(drop=True)
    class_names = le.classes_.tolist()
    return X, y, le, class_names


def main():
    df = pd.read_csv(DATA_CSV)
    X, y, le, class_names = prepare_data(df)
    n_classes = len(class_names)
    print(f"Dataset: {len(X)} samples | Classes: {class_names}")

    counts = np.bincount(y)
    can_stratify = counts.min() >= 2
    if not can_stratify:
        print("Warning: class(es) with <2 samples — stratify disabled")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y if can_stratify else None, random_state=42
    )

    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    print(f"RF train accuracy: {rf.score(X_train, y_train):.3f} | test: {rf.score(X_test, y_test):.3f}")

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer(X_test)
    # shap_values.values: (n_samples, n_features, n_classes)
    vi_features = [vi(f) for f in FEATURES]

    # --- 5.1 Beeswarm per class ---
    for i, name in enumerate(class_names):
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values[:, :, i], X_test,
                          feature_names=vi_features, show=False)
        plt.title(t(f"Mức độ ảnh hưởng của Đặc trưng (SHAP) — {name}",
                    f"SHAP Feature Impact — {name}"), fontsize=13)
        plt.tight_layout()
        out = FIG_DIR / f"fig_08_shap_summary_{name}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {out}")

    # --- 5.2 Bar plot: mean |SHAP| across all classes ---
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type="bar",
                      feature_names=vi_features, class_names=class_names, show=False)
    plt.title(t("Tầm quan trọng Đặc trưng — Trung bình |SHAP| trên tất cả Giống",
                "Feature Importance — Mean |SHAP| Across All Varieties"), fontsize=13)
    plt.tight_layout()
    out_bar = FIG_DIR / "fig_09_shap_feature_importance.png"
    plt.savefig(out_bar, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_bar}")

    # --- 5.3 Heatmap (class 0) ---
    fig, ax = plt.subplots(figsize=(12, 7))
    shap.plots.heatmap(shap_values[:, :, 0], show=False)
    plt.title(f"SHAP Heatmap — {class_names[0]}", fontsize=13)
    plt.tight_layout()
    out_heat = FIG_DIR / "fig_10_shap_heatmap.png"
    plt.savefig(out_heat, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_heat}")

    # --- Lưu SHAP values CSV (class 0 = "high", LabelEncoder alphabetical order) ---
    shap_df = pd.DataFrame(shap_values.values[:, :, 0], columns=FEATURES)
    shap_df["svi_group_encoded"] = y_test
    out_csv = REPORT_DIR / "shap_values.csv"
    shap_df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    main()
