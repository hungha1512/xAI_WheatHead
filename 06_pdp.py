"""
Script 06 — Partial Dependence Plots (PDP)
1-way và 2-way PDP cho từng class. Model-agnostic global explanation.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from labels_vi import t, vi

plt.style.use("seaborn-v0_8-whitegrid")

DATA_CSV = Path("data/engineered_traits.csv")
from labels_vi import fig_dir as _fig_dir
FIG_DIR = _fig_dir()

FEATURES = ["length", "width", "volume", "inclination", "curvature", "aspect_ratio"]
PDP_FEATURES = ["length", "width", "inclination", "curvature", "aspect_ratio"]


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
    return rf, X_train, le


def main():
    df = pd.read_csv(DATA_CSV)
    rf, X_train, le = prepare_and_train(df)
    class_names = le.classes_.tolist()
    print(f"Classes: {class_names}")

    vi_features = [vi(f) for f in FEATURES]
    pdp_indices = [FEATURES.index(f) for f in PDP_FEATURES]
    length_idx = FEATURES.index("length")
    incl_idx = FEATURES.index("inclination")

    n_pdp = len(PDP_FEATURES)  # 5
    ncols = 3
    nrows = (n_pdp + ncols - 1) // ncols  # ceil(5/3) = 2

    # --- 6.1 1-way PDP per class ---
    for i, name in enumerate(class_names):
        fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows))
        axes_flat = axes.flatten()

        PartialDependenceDisplay.from_estimator(
            rf, X_train,
            features=pdp_indices,
            target=i,
            feature_names=vi_features,
            ax=axes_flat[:n_pdp],
            grid_resolution=50,
        )

        # Tắt ô thừa
        for j in range(n_pdp, len(axes_flat)):
            axes_flat[j].set_visible(False)

        fig.suptitle(t(
            f"Đồ thị Phụ thuộc Bộ phận (PDP) — Nhóm {name}",
            f"Partial Dependence Plot (PDP) — Group {name}"
        ), fontsize=14)
        fig.tight_layout()
        out = FIG_DIR / f"fig_11_pdp_{name}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out}")

    # --- 6.2 2-way PDP: length × inclination (class 0 = high) ---
    fig, ax = plt.subplots(figsize=(8, 6))
    PartialDependenceDisplay.from_estimator(
        rf, X_train,
        features=[(length_idx, incl_idx)],
        target=0,
        feature_names=vi_features,
        ax=[ax],
        grid_resolution=30,
    )
    fig.suptitle(t(
        f"PDP Hai chiều: Chiều dài × Góc nghiêng — {class_names[0]}",
        f"2-way PDP: Spike Length × Inclination — {class_names[0]}"
    ), fontsize=13)
    fig.tight_layout()
    out_2way = FIG_DIR / "fig_12_pdp_2way_length_inclination.png"
    fig.savefig(out_2way, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_2way}")


if __name__ == "__main__":
    main()