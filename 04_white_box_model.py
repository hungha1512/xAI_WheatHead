"""
Script 04 — White-Box Model (Decision Tree)
Phân loại svi_group (high vs low) từ traits hình thái 3D. Intrinsically interpretable.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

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
    class_names = sorted(df[target_col].unique().tolist())

    le = LabelEncoder()
    y = le.fit_transform(df[target_col])
    X = df[FEATURES]
    return X, y, le, class_names, target_col


def main():
    df = pd.read_csv(DATA_CSV)
    X, y, le, class_names, target_col = prepare_data(df)
    print(f"Dataset: {len(X)} samples | Features: {FEATURES} | Classes: {class_names}")

    counts = np.bincount(y)
    can_stratify = counts.min() >= 2
    if not can_stratify:
        print(f"Warning: class(es) with <2 samples — stratify disabled")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y if can_stratify else None, random_state=42
    )

    dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42)
    dt.fit(X_train, y_train)

    # --- Figure: Decision Tree ---
    vi_features = [vi(f) for f in FEATURES]
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(dt, feature_names=vi_features, class_names=class_names,
              filled=True, rounded=True, ax=ax, fontsize=9)
    ax.set_title(t(
        f"Cây Quyết định — Phân loại theo {vi(target_col)} (độ sâu tối đa = 4)",
        f"Decision Tree — Classification by {vi(target_col)} (max depth = 4)"
    ), fontsize=14)
    out_tree = FIG_DIR / "fig_06_decision_tree.png"
    fig.savefig(out_tree, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_tree}")

    # --- Decision rules text ---
    rules = export_text(dt, feature_names=FEATURES)
    rules_path = REPORT_DIR / "decision_rules.txt"
    rules_path.write_text(rules, encoding="utf-8")
    print(f"Saved {rules_path}")

    # --- Classification report ---
    y_pred = dt.predict(X_test)
    # Only use labels present in test set (single-sample classes may not appear)
    present_labels = sorted(set(y_test) | set(y_pred))
    present_names = [class_names[i] for i in present_labels]
    report = classification_report(y_test, y_pred, labels=present_labels,
                                   target_names=present_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_path = REPORT_DIR / "dt_classification_report.csv"
    report_df.to_csv(report_path)
    print(f"Saved {report_path}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=present_labels, target_names=present_names))

    # --- Confusion matrix figure ---
    cm = confusion_matrix(y_test, y_pred, labels=present_labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=present_names, yticklabels=present_names)
    ax.set_xlabel(t("Dự đoán", "Predicted"))
    ax.set_ylabel(t("Thực tế", "Actual"))
    ax.set_title(t("Ma trận Nhầm lẫn — Decision Tree", "Confusion Matrix — Decision Tree"))
    fig.tight_layout()
    out_cm = FIG_DIR / "fig_07_confusion_matrix.png"
    fig.savefig(out_cm, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_cm}")

    # --- Cross-validation ---
    cv_scores = cross_val_score(dt, X, y, cv=5, scoring="accuracy")
    print(f"\nCross-validation (5-fold): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"Scores: {cv_scores}")


if __name__ == "__main__":
    main()
